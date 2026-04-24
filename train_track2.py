"""Train the track2 gait-subtype head on top of a track1-pretrained backbone.

Loads :class:`PoseActionTransformer` from an existing track1 checkpoint
(``checkpoints/item{NN}/{view}_{side}.pt``), replaces the head with 5 classes,
then by default **only trains ``head.*``**. Use ``--unfreeze-last-temporal`` /
``--unfreeze-temporal-proj`` plus ``--backbone-lr`` to fine-tune the last
temporal blocks (and optional ``spatial`` / ``temporal_proj``) with a smaller
LR than ``--lr`` for the head.

Only the ``left`` / ``right`` camera views are trained, with the standard
mirror convention: ``--view right  --label-side left`` and ``--view left
--label-side right`` (the right camera sees the patient's left body side).
You can of course override ``--label-side`` if you want both sides on the
same camera.

Usage::

    # right camera predicts Left_gait_subtype
    python train_track2.py --view right --label-side left \
        --pretrained checkpoints/item03/right_left.pt

    # left camera predicts Right_gait_subtype
    python train_track2.py --view left  --label-side right \
        --pretrained checkpoints/item03/left_right.pt

Outputs ``checkpoints/track2/{view}_{side}.pt`` with the trained head
weights plus the hyperparameters and pretrained-ckpt path needed to
rebuild the full model in :mod:`inference_track2`.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

from labels import (
    GAIT_CLASSES,
    GAIT_TO_IDX,
    IDX_TO_GAIT,
    LABEL_SIDES,
    NUM_GAIT_CLASSES,
    LabeledPoseDataset,
    load_gait_labels_csv,
    load_gait_labels_json,
)
from model import PoseActionTransformer
from pose_dataset import PoseDataset

TRACK2_VIEWS: tuple[str, ...] = ("left", "right")


class MulticlassFocalLoss(nn.Module):
    """Softmax focal loss (Lin et al.) for small / imbalanced multi-class."""

    def __init__(
        self,
        alpha: torch.Tensor,
        gamma: float = 2.0,
        class_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma must be >= 0")
        self.register_buffer("alpha", alpha.float())
        self.gamma = float(gamma)
        if class_weight is not None:
            self.register_buffer("class_weight", class_weight.float())
        else:
            self.class_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        pt = p.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-7, max=1.0 - 1e-7)
        ce = F.nll_loss(
            log_p, targets, weight=self.class_weight, reduction="none"
        )
        mod = (1.0 - pt).pow(self.gamma)
        at = self.alpha[targets].to(logits.dtype)
        return (at * mod * ce).mean()


def init_head_bias_log_prior(model: nn.Module, cls_counts: np.ndarray, eps: float = 1.0) -> None:
    """Set the final linear layer bias to log class priors (patient counts).

    Reduces the tendency for a randomly initialised head to collapse onto a
    single arbitrary class (often index 0 = WNL) when combined with
    aggressive class-balanced sampling.
    """
    head = getattr(model, "head", None)
    if head is None or not isinstance(head, nn.Sequential):
        return
    last = head[-1]
    if not isinstance(last, nn.Linear):
        return
    counts = cls_counts.astype(np.float64) + eps
    counts[~np.isfinite(counts)] = eps
    priors = counts / counts.sum()
    bias = np.log(np.clip(priors, 1e-8, 1.0))
    with torch.no_grad():
        last.bias.copy_(torch.tensor(bias, dtype=last.bias.dtype, device=last.bias.device))
    print(
        "[track2] init head bias from train class log-priors: "
        + ", ".join(f"{IDX_TO_GAIT[i]}={bias[i]:.3f}" for i in range(len(bias)))
    )


WNL_CLASS_IDX: int = GAIT_TO_IDX["WNL"]
TYPE2_CLASS_IDX: int = GAIT_TO_IDX["type2"]
TYPE3_CLASS_IDX: int = GAIT_TO_IDX["type3"]
TYPE4_CLASS_IDX: int = GAIT_TO_IDX["type4"]


def apply_class_loss_scales_then_renorm_np(
    vec: np.ndarray,
    present_mask: np.ndarray,
    scales: dict[int, float],
) -> np.ndarray:
    """Multiply selected classes by ``scales[idx]``, then mean-renormalise
    over present classes (mean 1). Applies all tweaks in one pass."""
    out = vec.astype(np.float64, copy=True)
    changed = False
    for idx, sc in scales.items():
        if abs(float(sc) - 1.0) < 1e-8:
            continue
        i = int(idx)
        if not bool(present_mask[i]):
            continue
        out[i] *= float(sc)
        changed = True
    if not changed:
        return out
    pm = present_mask.astype(bool)
    m = float(out[pm].mean())
    if m > 0:
        out[pm] /= m
    return out


def apply_class_loss_scales_then_renorm_tensor(
    t: torch.Tensor,
    present_mask: np.ndarray,
    scales: dict[int, float],
) -> torch.Tensor:
    out = t.clone()
    changed = False
    for idx, sc in scales.items():
        if abs(float(sc) - 1.0) < 1e-8:
            continue
        i = int(idx)
        if not bool(present_mask[i]):
            continue
        out[i] *= float(sc)
        changed = True
    if not changed:
        return out
    pm = torch.tensor(present_mask, device=t.device, dtype=torch.bool)
    m = out[pm].mean()
    if float(m) > 0:
        out[pm] /= m
    return out


def focal_alpha_tensor(
    cls_counts: np.ndarray, mode: str, device: str
) -> torch.Tensor:
    """Per-class focal ``alpha`` (mean ~1 on present classes)."""
    c = int(cls_counts.shape[0])
    if mode == "uniform":
        a = np.ones(c, dtype=np.float64)
    else:
        present = cls_counts > 0
        a = np.ones(c, dtype=np.float64)
        a[present] = 1.0 / np.sqrt(np.maximum(cls_counts[present], 1.0))
        if present.any():
            a[present] /= np.mean(a[present])
            a = np.clip(a, 0.25, 4.0)
            a[present] /= np.mean(a[present])
    return torch.tensor(a, dtype=torch.float32, device=device)


def macro_f1_masked(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
    """Macro-F1 over classes that appear at least once in ``labels``."""
    f1s: list[float] = []
    for c in range(num_classes):
        support = int((labels == c).sum())
        if support == 0:
            continue
        tp = int(((preds == c) & (labels == c)).sum())
        fp = int(((preds == c) & (labels != c)).sum())
        fn = int(((preds != c) & (labels == c)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-8)
        f1s.append(f1)
    return float(np.mean(f1s)) if f1s else 0.0


class Track2AugmentDataset(Dataset):
    """On-the-fly augmentations for track2 head training (train split only).

    Applied in order: horizontal flip -> scale -> rotation (around the
    centroid of valid keypoints) -> per-keypoint dropout -> Gaussian
    noise -> temporal frame masking.
    """

    def __init__(
        self,
        base: Dataset,
        image_wh: tuple[float, float],
        kp_noise_std: float = 0.0,
        time_mask_prob: float = 0.0,
        flip_prob: float = 0.0,
        rotate_deg_max: float = 0.0,
        scale_min: float = 1.0,
        scale_max: float = 1.0,
        kp_dropout_prob: float = 0.0,
    ) -> None:
        super().__init__()
        if kp_noise_std < 0:
            raise ValueError("kp_noise_std must be >= 0")
        if not 0.0 <= time_mask_prob < 1.0:
            raise ValueError("time_mask_prob must be in [0, 1)")
        if not 0.0 <= flip_prob <= 1.0:
            raise ValueError("flip_prob must be in [0, 1]")
        if rotate_deg_max < 0:
            raise ValueError("rotate_deg_max must be >= 0")
        if scale_min <= 0 or scale_max <= 0 or scale_min > scale_max:
            raise ValueError("need 0 < scale_min <= scale_max")
        if not 0.0 <= kp_dropout_prob < 1.0:
            raise ValueError("kp_dropout_prob must be in [0, 1)")
        self.base = base
        self.image_w = float(image_wh[0])
        self.image_h = float(image_wh[1])
        self.kp_noise_std = float(kp_noise_std)
        self.time_mask_prob = float(time_mask_prob)
        self.flip_prob = float(flip_prob)
        self.rotate_deg_max = float(rotate_deg_max)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.kp_dropout_prob = float(kp_dropout_prob)

    def __len__(self) -> int:
        return len(self.base)

    def _centroid(self, kp: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """``kp`` (T, K, 2), ``valid`` (T,) bool -> (2,) centroid."""
        if valid.dim() != 1:
            raise ValueError("expected valid of shape (T,)")
        if valid.any():
            return kp[valid].reshape(-1, 2).mean(dim=0)
        return torch.tensor(
            [0.5 * self.image_w, 0.5 * self.image_h],
            device=kp.device, dtype=kp.dtype,
        )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.base[idx]
        kp = sample["keypoints"].clone()
        valid = sample["valid"].clone()
        t, k, _ = kp.shape
        c = self._centroid(kp, valid)

        if self.flip_prob > 0.0 and torch.rand(()) < self.flip_prob:
            kp[..., 0] = self.image_w - kp[..., 0]

        if self.scale_max > 1.0 + 1e-6 or self.scale_min < 1.0 - 1e-6:
            s = float(
                torch.empty(1).uniform_(self.scale_min, self.scale_max).item()
            )
            kp = c + s * (kp - c)

        if self.rotate_deg_max > 0.0:
            deg = float(
                torch.empty(1).uniform_(
                    -self.rotate_deg_max, self.rotate_deg_max
                ).item()
            )
            rad = deg * math.pi / 180.0
            cos_t = math.cos(rad)
            sin_t = math.sin(rad)
            rel = kp - c
            x = rel[..., 0] * cos_t - rel[..., 1] * sin_t
            y = rel[..., 0] * sin_t + rel[..., 1] * cos_t
            kp = torch.stack([x, y], dim=-1) + c

        if self.kp_dropout_prob > 0.0:
            for ti in range(t):
                if not bool(valid[ti].item()):
                    continue
                drop = torch.rand(k, device=kp.device) < self.kp_dropout_prob
                if drop.any():
                    ctr = kp[ti].mean(dim=0)
                    kp[ti, drop] = ctr

        if self.kp_noise_std > 0.0:
            noise = torch.randn_like(kp) * self.kp_noise_std
            if valid.dim() == 1:
                noise = noise * valid.unsqueeze(-1).unsqueeze(-1).to(noise.dtype)
            else:
                noise = noise * valid.unsqueeze(-1).to(noise.dtype)
            kp = kp + noise

        if self.time_mask_prob > 0.0:
            keep = torch.rand(t, device=valid.device) >= self.time_mask_prob
            new_valid = valid.clone()
            if new_valid.dim() == 1:
                new_valid[~keep] = False
            else:
                new_valid[~keep, :] = 0
            if not new_valid.any():
                idx0 = int(torch.randint(0, t, (1,), device=valid.device).item())
                if new_valid.dim() == 2:
                    new_valid[idx0, :] = valid[idx0, :]
                else:
                    new_valid[idx0] = valid[idx0]
            valid = new_valid

        sample["keypoints"] = kp
        sample["valid"] = valid
        return sample


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="dataset_by_view", type=Path)
    p.add_argument(
        "--view",
        required=True,
        choices=list(TRACK2_VIEWS),
        help="Camera view to train (only 'left' and 'right' are supported).",
    )
    p.add_argument(
        "--label-side",
        required=True,
        choices=list(LABEL_SIDES),
        help="Which body-side gait label to train against. Mirror "
             "convention: view=right -> side=left, view=left -> side=right.",
    )
    p.add_argument(
        "--pretrained",
        required=True,
        type=Path,
        help="Path to a track1 checkpoint (e.g. "
             "checkpoints/item03/right_left.pt) whose backbone weights "
             "will be loaded and then FROZEN. Only head weights are "
             "trained from scratch here.",
    )

    p.add_argument("--labels-json", default="track2_train.json", type=Path,
                   help="track2_train.json (22 patients). Used for train "
                        "split unless overridden by --val-csv.")
    p.add_argument("--ckpt-dir", default="checkpoints", type=Path)

    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)

    p.add_argument("--val-frac", type=float, default=0.15,
                   help="Patient-disjoint val fraction held out of the "
                        "track2-train patients. Ignored if --val-patients "
                        "or --val-csv is given.")
    p.add_argument("--val-patients", type=str, default=None,
                   help="Comma-separated patient_ids to use as val.")
    p.add_argument("--val-csv", type=Path, default=None,
                   help="Optional eval CSV to use as val (rows with "
                        "recognisable gait_subtype strings in the "
                        "Left_/Right_gait_subtype column).")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3,
                   help="Peak LR for the **classification head** (after warmup, "
                        "same cosine schedule as --backbone-lr). When only "
                        "the head trains, 1e-3 is typical; with partial backbone "
                        "unfreezing, keep head LR >= --backbone-lr.")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=0)
    p.add_argument(
        "--label-smoothing", type=float, default=0.0,
        help="Only used with --loss ce. Large values (e.g. 0.08) on 5 classes "
             "plus class-balanced sampling can encourage collapse onto one "
             "label (often WNL = class 0). Prefer 0.0 - 0.03 for track2.",
    )
    p.add_argument(
        "--loss",
        choices=["ce", "focal"],
        default="ce",
        help="ce = CrossEntropyLoss (+ optional label smoothing). "
             "focal = multiclass softmax focal loss (no label smoothing).",
    )
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument(
        "--focal-alpha-mode",
        choices=["uniform", "inv_sqrt_clip"],
        default="inv_sqrt_clip",
        help="Per-class focal alpha. inv_sqrt_clip = 1/sqrt(patient count), "
             "clipped to [0.25, 4] then renormalised (mean 1 on present classes).",
    )
    p.add_argument(
        "--type2-loss-scale",
        type=float,
        default=1.0,
        help="Multiply type2's CE weight / focal alpha by this factor, then "
             "mean-renormalise with other class scales. Use **> 1** (e.g. 1.1–1.25) "
             "if type2 is under-predicted or confused with type3.",
    )
    p.add_argument(
        "--type3-loss-scale",
        type=float,
        default=1.0,
        help="Multiply type3's CE weight / focal alpha by this factor, then "
             "mean-renormalise with other class scales. Use **1.0** for no "
             "change; values < 1 downweight type3 (can suppress type3 preds).",
    )
    p.add_argument(
        "--type4-loss-scale",
        type=float,
        default=1.0,
        help="Multiply type4's CE weight / focal alpha by this factor, then "
             "mean-renormalise. Use **> 1** (e.g. 1.2-1.35) to upweight the "
             "very rare type4 class so the model is more willing to predict it.",
    )
    p.add_argument(
        "--wnl-loss-scale",
        type=float,
        default=1.0,
        help="Multiply WNL's CE weight / focal alpha by this factor (< 1 "
             "reduces focal upweighting on the rare WNL class from "
             "inv_sqrt_clip), then mean-renormalise with any other class scales.",
    )
    p.add_argument(
        "--best-metric",
        choices=["val_acc", "val_macro_f1"],
        default="val_macro_f1",
        help="Checkpoint selection metric. val_macro_f1 penalises predicting "
             "one class for everyone on the small val set.",
    )
    p.add_argument(
        "--no-init-head-bias-prior",
        action="store_true",
        help="Do not initialise the final linear bias from log train-class priors.",
    )

    p.add_argument(
        "--class-weight",
        choices=["none", "inverse", "sqrt_inverse"],
        default="none",
        help="CE per-class weighting policy.\n"
             "  'none' (default): uniform weights. Recommended for the "
             "track2 setup because rare classes (WNL, type4) have only 1 "
             "sample and inverse-frequency weighting over-amplifies their "
             "noisy gradients and tends to collapse predictions onto them.\n"
             "  'inverse'     : 1 / class_count, normalised.\n"
             "  'sqrt_inverse': 1 / sqrt(class_count), normalised "
             "(milder than 'inverse'). Prefer --balance-sampler over "
             "inverse weighting when you want class balancing.",
    )
    p.add_argument(
        "--balance-sampler", action="store_true",
        help="Use WeightedRandomSampler so each batch sees roughly equal "
             "numbers of each present class. Safer than --class-weight "
             "inverse for tiny classes.",
    )
    p.add_argument(
        "--aug-kp-noise", type=float, default=0.0,
        help="Gaussian noise std (in pixels) added to valid keypoints "
             "during training. Typical: 1.0 - 3.0. Off by default.",
    )
    p.add_argument(
        "--aug-time-mask-prob", type=float, default=0.0,
        help="Per-frame probability of masking a frame (valid[t] := 0). "
             "Typical: 0.05 - 0.15. Off by default.",
    )
    p.add_argument(
        "--aug-flip-prob", type=float, default=0.0,
        help="Probability of horizontal flip of x coordinates "
             "(x' = W - x). Uses --aug-image-size W for W.",
    )
    p.add_argument(
        "--aug-rotate-deg", type=float, default=0.0,
        help="Max absolute rotation in degrees around the valid-keypoint "
             "centroid (uniform in [-deg, +deg]). 0 disables.",
    )
    p.add_argument(
        "--aug-scale-min", type=float, default=1.0,
        help="Uniform scale jitter lower bound (1.0 = off if max is 1.0).",
    )
    p.add_argument(
        "--aug-scale-max", type=float, default=1.0,
        help="Uniform scale jitter upper bound; must be >= aug-scale-min.",
    )
    p.add_argument(
        "--aug-kp-dropout", type=float, default=0.0,
        help="Per-keypoint Bernoulli dropout on valid frames: dropped joints "
             "are replaced by that frame's mean keypoint. Typical: 0.05-0.12.",
    )
    p.add_argument(
        "--aug-image-size",
        type=int,
        nargs=2,
        default=(1920, 1080),
        metavar=("W", "H"),
        help="Image WxH used for horizontal flip (x' = W - x) and default "
             "centroid when all frames are invalid.",
    )

    p.add_argument(
        "--grad-clip", type=float, default=1.0,
        help="Max grad norm over all trainable params (0 disables clipping).",
    )
    p.add_argument(
        "--unfreeze-last-temporal",
        type=int,
        default=0,
        help="Unfreeze this many **last** temporal TransformerEncoder layers "
             "(0 = leave temporal frozen; try 1-2 for finer type2/type3 "
             "separation).",
    )
    p.add_argument(
        "--unfreeze-last-spatial",
        type=int,
        default=0,
        help="Unfreeze this many **last** spatial TransformerEncoder layers.",
    )
    p.add_argument(
        "--unfreeze-temporal-proj",
        action="store_true",
        help="Unfreeze temporal_proj (the MLP from flattened spatial tokens to "
             "d_temporal). Often useful together with --unfreeze-last-temporal.",
    )
    p.add_argument(
        "--backbone-lr",
        type=float,
        default=3e-5,
        help="Peak (post-warmup) LR for unfrozen backbone params. Head always "
             "uses --lr. Ignored when only the head is trainable.",
    )

    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--log-every", type=int, default=5)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_patient_list(spec: str) -> set[str]:
    out: set[str] = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.add(f"{int(tok):04d}")
    return out


def split_by_subject(
    subject_ids: list[str],
    val_frac: float,
    seed: int,
    val_subjects: set[str] | None = None,
) -> tuple[list[int], list[int]]:
    unique = sorted(set(subject_ids))
    if val_subjects is None:
        rng = random.Random(seed)
        shuffled = list(unique)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * val_frac)))
        val_subjects = set(shuffled[:n_val])
    train_idx = [i for i, s in enumerate(subject_ids) if s not in val_subjects]
    val_idx = [i for i, s in enumerate(subject_ids) if s in val_subjects]
    return train_idx, val_idx


def _unfreeze_last_encoder_layers(
    encoder: nn.TransformerEncoder, k: int
) -> int:
    """Unfreeze the last ``k`` layers of a ``TransformerEncoder``. Returns k
    clamped to the number of layers actually unfrozen.
    """
    if k <= 0:
        return 0
    layers = encoder.layers
    n = len(layers)
    k_eff = min(k, n)
    start = n - k_eff
    for i in range(start, n):
        for p in layers[i].parameters():
            p.requires_grad = True
    return k_eff


def apply_track2_trainability(
    model: PoseActionTransformer, args: argparse.Namespace
) -> None:
    """Freeze whole model, then enable ``head.*`` and optional backbone blocks."""
    for p in model.parameters():
        p.requires_grad = False
    for name, p in model.named_parameters():
        if name.startswith("head."):
            p.requires_grad = True

    if args.unfreeze_last_temporal > 0:
        k = _unfreeze_last_encoder_layers(
            model.temporal_encoder, int(args.unfreeze_last_temporal)
        )
        print(f"[track2] unfroze last {k} temporal TransformerEncoder layer(s)")
    if args.unfreeze_last_spatial > 0:
        k = _unfreeze_last_encoder_layers(
            model.spatial_encoder, int(args.unfreeze_last_spatial)
        )
        print(f"[track2] unfroze last {k} spatial TransformerEncoder layer(s)")
    if args.unfreeze_temporal_proj:
        for p in model.temporal_proj.parameters():
            p.requires_grad = True
        print("[track2] unfroze temporal_proj")

    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters())
    print(
        f"[track2] trainable params: {n_tr/1e6:.3f}M / {n_tot/1e6:.3f}M total "
        f"({100.0 * n_tr / max(1, n_tot):.2f}%)"
    )


def collate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    out["keypoints"] = torch.stack([s["keypoints"] for s in samples])
    out["valid"] = torch.stack([s["valid"] for s in samples])
    out["label"] = torch.stack([s["label"] for s in samples]).view(-1).long()
    out["subject_id"] = [s["subject_id"] for s in samples]
    out["clip_name"] = [s["clip_name"] for s in samples]
    return out


def build_model_from_pretrained(
    pretrained_path: Path,
    device: str,
) -> tuple[PoseActionTransformer, dict[str, Any]]:
    """Load a track1 ckpt, build a 5-class model, copy backbone weights.

    The ``head.*`` keys from the track1 state dict are discarded (they are
    the 1-way binary head); all other parameters are copied. The returned
    model has backbone + new 5-way head weights loaded; **all parameters
    start frozen** — call :func:`apply_track2_trainability` to unfreeze
    ``head`` and optionally the last temporal/spatial blocks.
    """
    if not pretrained_path.is_file():
        raise FileNotFoundError(f"pretrained ckpt not found: {pretrained_path}")

    ckpt = torch.load(pretrained_path, map_location=device, weights_only=False)
    if "model_kwargs" not in ckpt or "model_state" not in ckpt:
        raise ValueError(
            f"{pretrained_path} is not a PoseActionTransformer ckpt "
            "(expected keys 'model_kwargs' and 'model_state')."
        )

    kwargs = dict(ckpt["model_kwargs"])
    kwargs["num_classes"] = NUM_GAIT_CLASSES
    model = PoseActionTransformer(**kwargs).to(device)

    src_state = {
        k: v for k, v in ckpt["model_state"].items()
        if not k.startswith("head.")
    }
    missing, unexpected = model.load_state_dict(src_state, strict=False)
    head_missing = [k for k in missing if k.startswith("head.")]
    non_head_missing = [k for k in missing if not k.startswith("head.")]
    if non_head_missing:
        print(
            f"[track2] WARNING: non-head keys missing from pretrained "
            f"state: {non_head_missing}"
        )
    if unexpected:
        print(f"[track2] WARNING: unexpected keys in pretrained state: {unexpected}")
    print(
        f"[track2] loaded backbone from {pretrained_path.name}  "
        f"(kept {len(src_state)} tensors; head keys re-initialised: "
        f"{head_missing})"
    )

    for p in model.parameters():
        p.requires_grad = False

    n_total = sum(p.numel() for p in model.parameters())
    print(f"[track2] model params: total={n_total/1e6:.2f}M (all frozen until trainability config)")

    return model, {
        "pretrained_path": str(pretrained_path),
        "pretrained_item": ckpt.get("item"),
        "pretrained_view": ckpt.get("view"),
        "pretrained_label_side": ckpt.get("label_side"),
        "model_kwargs": kwargs,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    image_size: torch.Tensor,
) -> dict[str, float]:
    """Patient-level 5-class gait metrics.

    For each subject, per-clip softmax probabilities are averaged, then the
    argmax gives a single predicted class. Accuracy is the fraction of
    subjects whose aggregated argmax matches the ground-truth label.
    """
    model.eval()
    total_loss = 0.0
    total_n = 0
    prob_sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    label_by_sid: dict[str, int] = {}
    for batch in loader:
        kp = batch["keypoints"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        logits = model(kp, valid=valid, image_size=image_size)
        loss = criterion(logits, labels)
        total_loss += loss.item() * kp.size(0)
        total_n += kp.size(0)
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()
        for i, sid in enumerate(batch["subject_id"]):
            if sid in prob_sums:
                prob_sums[sid] = prob_sums[sid] + probs[i]
                counts[sid] += 1
            else:
                prob_sums[sid] = probs[i].copy()
                counts[sid] = 1
            label_by_sid[sid] = int(labels_np[i])

    if not prob_sums:
        return {"val_loss": float("nan"), "val_acc": float("nan"),
                "val_n_patients": 0, "val_n_clips": 0}

    sids = sorted(prob_sums.keys())
    patient_probs = np.stack([prob_sums[s] / counts[s] for s in sids], axis=0)
    patient_preds = patient_probs.argmax(axis=1)
    patient_labels = np.array([label_by_sid[s] for s in sids], dtype=np.int64)
    acc = float((patient_preds == patient_labels).mean())
    mf1 = macro_f1_masked(patient_preds, patient_labels, NUM_GAIT_CLASSES)
    pred_hist = np.bincount(patient_preds, minlength=NUM_GAIT_CLASSES)
    gt_hist = np.bincount(patient_labels, minlength=NUM_GAIT_CLASSES)

    return {
        "val_loss": total_loss / max(1, total_n),
        "val_acc": acc,
        "val_macro_f1": mf1,
        "val_n_patients": len(sids),
        "val_n_clips": total_n,
        "val_pred_hist": pred_hist.tolist(),
        "val_gt_hist": gt_hist.tolist(),
    }


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * base_lr * (1.0 + np.cos(np.pi * progress))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = args.device

    view_root = args.root / args.view
    if not view_root.is_dir():
        raise FileNotFoundError(view_root)

    print(
        f"[track2] view={args.view}  label-side={args.label_side}  "
        f"device={device}  gait-classes={GAIT_CLASSES}"
    )

    base = PoseDataset(root_dir=view_root, sequence_length=32)
    train_labels_map = load_gait_labels_json(args.labels_json, side=args.label_side)
    print(
        f"[track2] base clips={len(base)}  "
        f"json-labelled patients (side={args.label_side})"
        f"={len(train_labels_map)}"
    )
    cls_counts_json = np.bincount(
        [int(v[0]) for v in train_labels_map.values()],
        minlength=NUM_GAIT_CLASSES,
    )
    print(
        f"[track2] json class counts: "
        + ", ".join(f"{IDX_TO_GAIT[i]}={int(c)}" for i, c in enumerate(cls_counts_json))
    )

    if args.val_csv is not None:
        val_labels_full = load_gait_labels_csv(args.val_csv, side=args.label_side)
        if not val_labels_full:
            raise RuntimeError(f"No usable track2 rows parsed from {args.val_csv}")
        if args.val_patients:
            wanted = parse_patient_list(args.val_patients)
            val_labels_map = {k: v for k, v in val_labels_full.items() if k in wanted}
            if not val_labels_map:
                raise RuntimeError("None of --val-patients are in --val-csv.")
        else:
            val_labels_map = val_labels_full

        overlap = set(train_labels_map) & set(val_labels_map)
        if overlap:
            print(
                f"[track2] WARNING: {len(overlap)} patient(s) in both json "
                f"and val-csv, dropping from train: {sorted(overlap)}"
            )
            train_labels_map = {
                k: v for k, v in train_labels_map.items() if k not in overlap
            }
        train_ds = LabeledPoseDataset(base, train_labels_map)
        val_ds = LabeledPoseDataset(base, val_labels_map)
        train_patients = sorted(set(train_ds.subject_ids))
        val_patients = sorted(set(val_ds.subject_ids))
        split_kind = f"--val-csv={args.val_csv.name}"
    else:
        ds = LabeledPoseDataset(base, train_labels_map)
        print(f"[track2] usable clips after label filter={len(ds)}")
        explicit_val = parse_patient_list(args.val_patients) if args.val_patients else None
        if explicit_val is not None:
            present = set(ds.subject_ids)
            missing = sorted(explicit_val - present)
            if missing:
                print(f"[track2] WARNING: val patients not in data: {missing}")
            explicit_val = explicit_val & present
            if not explicit_val:
                raise RuntimeError("None of --val-patients exist in the dataset.")
        train_idx, val_idx = split_by_subject(
            ds.subject_ids, args.val_frac, args.seed, val_subjects=explicit_val
        )
        train_ds = Subset(ds, train_idx)
        val_ds = Subset(ds, val_idx)
        train_patients = sorted({ds.subject_ids[i] for i in train_idx})
        val_patients = sorted({ds.subject_ids[i] for i in val_idx})
        split_kind = (
            "explicit" if explicit_val is not None
            else f"random val_frac={args.val_frac}"
        )

    overlap = set(train_patients) & set(val_patients)
    assert not overlap, f"Patient leakage between train/val: {sorted(overlap)}"
    print(
        f"[track2] split ({split_kind})  "
        f"train_patients={len(train_patients)}  val_patients={len(val_patients)}  "
        f"train_clips={len(train_ds)}  val_clips={len(val_ds)}"
    )
    print(f"[track2] val patient IDs: {', '.join(val_patients)}")

    train_ds_for_loader: Dataset = train_ds
    aug_geom = (
        args.aug_flip_prob > 0.0
        or args.aug_rotate_deg > 0.0
        or abs(args.aug_scale_min - 1.0) > 1e-6
        or abs(args.aug_scale_max - 1.0) > 1e-6
        or args.aug_kp_dropout > 0.0
    )
    aug_pixel_time = args.aug_kp_noise > 0.0 or args.aug_time_mask_prob > 0.0
    if aug_geom or aug_pixel_time:
        wh = (float(args.aug_image_size[0]), float(args.aug_image_size[1]))
        train_ds_for_loader = Track2AugmentDataset(
            train_ds,
            image_wh=wh,
            kp_noise_std=args.aug_kp_noise,
            time_mask_prob=args.aug_time_mask_prob,
            flip_prob=args.aug_flip_prob,
            rotate_deg_max=args.aug_rotate_deg,
            scale_min=args.aug_scale_min,
            scale_max=args.aug_scale_max,
            kp_dropout_prob=args.aug_kp_dropout,
        )
        print(
            f"[track2] augmentation: flip_p={args.aug_flip_prob:g}  "
            f"rotate_deg_max={args.aug_rotate_deg:g}  "
            f"scale=U({args.aug_scale_min:g},{args.aug_scale_max:g})  "
            f"kp_dropout={args.aug_kp_dropout:g}  "
            f"kp_noise_std={args.aug_kp_noise:g}px  "
            f"time_mask_prob={args.aug_time_mask_prob:g}  "
            f"aug_image_size={tuple(args.aug_image_size)}"
        )

    train_cls_arr = np.array(
        [int(train_labels_map[s][0]) for s in train_patients],
        dtype=np.int64,
    )
    cls_counts = np.bincount(train_cls_arr, minlength=NUM_GAIT_CLASSES).astype(np.float64)
    present_mask = cls_counts > 0
    print(
        f"[track2] train patient-level class counts: "
        + ", ".join(f"{IDX_TO_GAIT[i]}={int(c)}" for i, c in enumerate(cls_counts))
    )

    sampler: WeightedRandomSampler | None = None
    if args.balance_sampler:
        train_clip_subjects = (
            list(train_ds.subject_ids) if hasattr(train_ds, "subject_ids")
            else [train_ds.dataset.subject_ids[i] for i in train_ds.indices]
        )
        clip_cls = np.array(
            [int(train_labels_map[s][0]) for s in train_clip_subjects],
            dtype=np.int64,
        )
        clip_cls_counts = np.bincount(clip_cls, minlength=NUM_GAIT_CLASSES).astype(np.float64)
        safe_counts = np.where(clip_cls_counts > 0, clip_cls_counts, 1.0)
        clip_weights = 1.0 / safe_counts[clip_cls]
        sampler = WeightedRandomSampler(
            torch.as_tensor(clip_weights, dtype=torch.double),
            num_samples=len(clip_weights),
            replacement=True,
        )
        print(
            f"[track2] balance-sampler ON  clip class counts: "
            + ", ".join(
                f"{IDX_TO_GAIT[i]}={int(c)}" for i, c in enumerate(clip_cls_counts)
            )
        )

    pin = device.startswith("cuda")
    train_loader = DataLoader(
        train_ds_for_loader,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=pin,
        collate_fn=collate,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
        collate_fn=collate,
    )

    model, pre_meta = build_model_from_pretrained(args.pretrained, device)
    model_kwargs = pre_meta["model_kwargs"]
    apply_track2_trainability(model, args)

    if not args.no_init_head_bias_prior:
        init_head_bias_log_prior(model, cls_counts)

    if args.balance_sampler and args.class_weight != "none":
        print(
            f"[track2] balance-sampler ON -> forcing --class-weight=none "
            f"(was {args.class_weight}) to avoid double re-weighting."
        )
        args.class_weight = "none"

    if args.class_weight == "none":
        weights = np.ones(NUM_GAIT_CLASSES, dtype=np.float64)
        weights[~present_mask] = 0.0
    else:
        raw = np.zeros(NUM_GAIT_CLASSES, dtype=np.float64)
        if args.class_weight == "inverse":
            raw[present_mask] = 1.0 / cls_counts[present_mask]
        else:
            raw[present_mask] = 1.0 / np.sqrt(cls_counts[present_mask])
        weights = raw.copy()
        if present_mask.any():
            weights[present_mask] = weights[present_mask] / weights[present_mask].mean()
    _loss_scales: dict[int, float] = {}
    if abs(args.type2_loss_scale - 1.0) >= 1e-8:
        _loss_scales[TYPE2_CLASS_IDX] = float(args.type2_loss_scale)
    if abs(args.type3_loss_scale - 1.0) >= 1e-8:
        _loss_scales[TYPE3_CLASS_IDX] = float(args.type3_loss_scale)
    if abs(args.type4_loss_scale - 1.0) >= 1e-8:
        _loss_scales[TYPE4_CLASS_IDX] = float(args.type4_loss_scale)
    if abs(args.wnl_loss_scale - 1.0) >= 1e-8:
        _loss_scales[WNL_CLASS_IDX] = float(args.wnl_loss_scale)
    weights = apply_class_loss_scales_then_renorm_np(
        weights, present_mask, _loss_scales
    )
    weights_t = torch.tensor(weights, dtype=torch.float32, device=device)
    _scale_note = ""
    if _loss_scales:
        _scale_note = " [" + ", ".join(
            f"{IDX_TO_GAIT[i]}×{s:g}" for i, s in sorted(_loss_scales.items())
        ) + " → renorm]"
    print(
        f"[track2] CE class weights ({args.class_weight}){_scale_note}: "
        + ", ".join(f"{IDX_TO_GAIT[i]}={weights[i]:.3f}" for i in range(len(weights)))
    )

    if args.loss == "focal":
        if args.label_smoothing > 0.0:
            print(
                "[track2] note: --loss focal does not apply label_smoothing "
                f"(you passed {args.label_smoothing:g}, ignored)."
            )
        fa = focal_alpha_tensor(cls_counts, args.focal_alpha_mode, device)
        fa = apply_class_loss_scales_then_renorm_tensor(
            fa, present_mask, _loss_scales
        )
        print(
            "[track2] focal alpha: "
            + ", ".join(f"{IDX_TO_GAIT[i]}={fa[i].item():.3f}" for i in range(len(fa)))
            + (_scale_note if _loss_scales else "")
        )
        criterion = MulticlassFocalLoss(
            fa, gamma=float(args.focal_gamma), class_weight=None
        )
    else:
        criterion = nn.CrossEntropyLoss(
            weight=weights_t,
            label_smoothing=float(args.label_smoothing),
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    head_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and n.startswith("head.")
    ]
    backbone_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("head.")
    ]
    if backbone_params:
        optim = torch.optim.AdamW(
            [
                {
                    "params": backbone_params,
                    "lr": float(args.backbone_lr),
                    "weight_decay": float(args.weight_decay),
                },
                {
                    "params": head_params,
                    "lr": float(args.lr),
                    "weight_decay": float(args.weight_decay),
                },
            ],
        )
        print(
            f"[track2] AdamW param groups: backbone "
            f"(n={sum(p.numel() for p in backbone_params)}) "
            f"lr={args.backbone_lr:g} ; head (n={sum(p.numel() for p in head_params)}) "
            f"lr={args.lr:g}"
        )
    else:
        optim = torch.optim.AdamW(
            head_params,
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
        )
        print(f"[track2] AdamW single group (head only) lr={args.lr:g}")

    image_size_t = torch.tensor(
        model_kwargs.get("image_size", (1920, 1080)),
        dtype=torch.float32, device=device,
    )
    out_dir = args.ckpt_dir / "track2"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{args.view}_{args.label_side}.pt"

    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs

    best_score = -float("inf")
    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        epoch_loss_sum = 0.0
        epoch_correct = 0
        epoch_samples = 0
        running_loss = 0.0
        running_correct = 0
        running_samples = 0
        for it, batch in enumerate(train_loader):
            lr_head = cosine_lr(global_step, total_steps, warmup_steps, args.lr)
            if len(optim.param_groups) == 1:
                optim.param_groups[0]["lr"] = lr_head
                lr_bb_disp = lr_head
            else:
                lr_bb = cosine_lr(
                    global_step, total_steps, warmup_steps, float(args.backbone_lr)
                )
                optim.param_groups[0]["lr"] = lr_bb
                optim.param_groups[1]["lr"] = lr_head
                lr_bb_disp = lr_bb

            kp = batch["keypoints"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            logits = model(kp, valid=valid, image_size=image_size_t)
            loss = criterion(logits, labels)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    trainable_params, float(args.grad_clip)
                )
            optim.step()

            with torch.no_grad():
                batch_correct = int((logits.argmax(dim=-1) == labels).sum().item())
            bs = kp.size(0)
            running_loss += loss.item() * bs
            running_correct += batch_correct
            running_samples += bs
            epoch_loss_sum += loss.item() * bs
            epoch_correct += batch_correct
            epoch_samples += bs

            global_step += 1
            if (it + 1) % args.log_every == 0:
                wl = running_loss / max(1, running_samples)
                wa = running_correct / max(1, running_samples)
                running_loss = 0.0
                running_correct = 0
                running_samples = 0
                lr_msg = (
                    f"lr_h={lr_head:.2e}"
                    if len(optim.param_groups) == 1
                    else f"lr_bb={lr_bb_disp:.2e}  lr_h={lr_head:.2e}"
                )
                print(
                    f"  ep{epoch:03d} it{it+1:04d}/{steps_per_epoch}  "
                    f"train_loss={wl:.4f}  train_acc={wa:.4f}  {lr_msg}"
                )

        train_loss_epoch = epoch_loss_sum / max(1, epoch_samples)
        train_acc_epoch = epoch_correct / max(1, epoch_samples)

        metrics = evaluate(model, val_loader, criterion, device, image_size_t)
        pred_hist = metrics.pop("val_pred_hist", None)
        gt_hist = metrics.pop("val_gt_hist", None)
        dt = time.time() - t0
        summary = {
            "train_loss": train_loss_epoch,
            "train_acc": train_acc_epoch,
            **metrics,
        }
        print(
            f"[epoch {epoch:03d}]  "
            + "  ".join(f"{k}={v:.4f}" for k, v in summary.items())
            + f"  ({dt:.1f}s)"
        )
        if pred_hist is not None and gt_hist is not None:
            print(
                "         val_pred_patients: "
                + ", ".join(f"{IDX_TO_GAIT[i]}={pred_hist[i]}" for i in range(NUM_GAIT_CLASSES))
            )
            print(
                "         val_gt_patients:   "
                + ", ".join(f"{IDX_TO_GAIT[i]}={gt_hist[i]}" for i in range(NUM_GAIT_CLASSES))
            )

        pick = float(metrics[args.best_metric])
        if pick > best_score:
            best_score = pick
            val_metrics_save = dict(metrics)
            if pred_hist is not None and gt_hist is not None:
                val_metrics_save["val_pred_hist"] = pred_hist
                val_metrics_save["val_gt_hist"] = gt_hist
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_kwargs": model_kwargs,
                    "view": args.view,
                    "label_side": args.label_side,
                    "gait_classes": list(GAIT_CLASSES),
                    "epoch": epoch,
                    "val_metrics": val_metrics_save,
                    "train_loss": train_loss_epoch,
                    "train_acc": train_acc_epoch,
                    "ce_class_weights": weights.tolist(),
                    "class_weight_mode": args.class_weight,
                    "balance_sampler": bool(args.balance_sampler),
                    "aug": {
                        "kp_noise_std": float(args.aug_kp_noise),
                        "time_mask_prob": float(args.aug_time_mask_prob),
                        "flip_prob": float(args.aug_flip_prob),
                        "rotate_deg_max": float(args.aug_rotate_deg),
                        "scale_min": float(args.aug_scale_min),
                        "scale_max": float(args.aug_scale_max),
                        "kp_dropout_prob": float(args.aug_kp_dropout),
                        "aug_image_size": list(args.aug_image_size),
                    },
                    "grad_clip": float(args.grad_clip),
                    "label_smoothing": float(args.label_smoothing),
                    "loss": args.loss,
                    "focal_gamma": float(args.focal_gamma),
                    "focal_alpha_mode": args.focal_alpha_mode,
                    "best_metric": args.best_metric,
                    "trainability": {
                        "unfreeze_last_temporal": int(args.unfreeze_last_temporal),
                        "unfreeze_last_spatial": int(args.unfreeze_last_spatial),
                        "unfreeze_temporal_proj": bool(args.unfreeze_temporal_proj),
                        "backbone_lr": float(args.backbone_lr),
                        "head_lr": float(args.lr),
                    },
                    "pretrained_meta": {
                        k: pre_meta[k]
                        for k in ("pretrained_path", "pretrained_item",
                                  "pretrained_view", "pretrained_label_side")
                    },
                    "args": vars(args) | {
                        "root": str(args.root),
                        "labels_json": str(args.labels_json),
                        "ckpt_dir": str(args.ckpt_dir),
                        "pretrained": str(args.pretrained),
                    },
                },
                ckpt_path,
            )
            print(
                f"  -> saved best to {ckpt_path}  "
                f"({args.best_metric}={best_score:.4f})"
            )

    print(
        f"[done] view={args.view} side={args.label_side}  "
        f"best {args.best_metric}={best_score:.4f}  ckpt={ckpt_path}"
    )


if __name__ == "__main__":
    main()
