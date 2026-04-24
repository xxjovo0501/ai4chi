"""Train the PoseActionTransformer for one (item, camera-view) combination.

Pick which item (1..17) to predict with --item, then run once per view::

    python train.py --view left     --item 3
    python train.py --view right    --item 3
    python train.py --view forward  --item 3
    python train.py --view backward --item 3

Each run produces ``checkpoints/item{N:02d}/{view}.pt`` containing model
weights plus the hyperparameters needed to rebuild the model in
:mod:`inference`.

Data split notes:
    The 16 held-out test patients (4, 5, 18, 26, 28, 40, 42, 43, 47, 48, 53,
    54, 72, 78, 83, 85) are NOT present in ``track1_train.json`` -- their
    ground truth lives in the separate eval CSV. So training only ever sees
    the 94 labelled patients in the JSON. By default a small ``--val-frac``
    is held out from those 94 (patient-disjoint) just to pick the best
    checkpoint; the real test evaluation happens at inference time via
    ``inference.py --labels-csv ...``.
"""

from __future__ import annotations

import argparse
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
    ITEM_INDICES,
    LABEL_SIDES,
    LabeledPoseDataset,
    load_csv_left_labels,
    load_left_labels,
    preferred_views_for_item,
)
from model import PoseActionTransformer
from pose_dataset import VIEWS, PoseDataset


class AugmentTrainDataset(Dataset):
    """Wrap a labelled pose dataset with on-the-fly augmentations.

    Designed to be applied **only to the train split** (the val/test loader
    should keep using the raw dataset so metrics stay clean).

    Two augmentations, both off by default:

    * ``kp_noise_std``: Gaussian noise added to (x, y) of *valid* keypoints
      in pixel units. Typical values: 1.0 - 3.0 px.
    * ``time_mask_prob``: per-frame probability of masking the entire frame
      (i.e. ``valid[t] := 0``), simulating frame dropout. The keypoints
      themselves are kept; only the validity mask is changed so the
      transformer learns to be robust to missing frames. Typical: 0.05-0.15.
    """

    def __init__(
        self,
        base: Dataset,
        kp_noise_std: float = 0.0,
        time_mask_prob: float = 0.0,
    ) -> None:
        super().__init__()
        if kp_noise_std < 0:
            raise ValueError("kp_noise_std must be >= 0")
        if not 0.0 <= time_mask_prob < 1.0:
            raise ValueError("time_mask_prob must be in [0, 1)")
        self.base = base
        self.kp_noise_std = float(kp_noise_std)
        self.time_mask_prob = float(time_mask_prob)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.base[idx]
        kp = sample["keypoints"]
        valid = sample["valid"]

        if self.kp_noise_std > 0.0:
            noise = torch.randn_like(kp) * self.kp_noise_std
            if valid.dim() == 2:
                noise = noise * valid.unsqueeze(-1).to(noise.dtype)
            elif valid.dim() == 1:
                noise = noise * valid.view(-1, 1, 1).to(noise.dtype)
            sample["keypoints"] = kp + noise

        if self.time_mask_prob > 0.0:
            keep = (torch.rand(valid.shape[0]) >= self.time_mask_prob)
            if valid.dim() == 2:
                new_valid = valid.clone()
                new_valid[~keep, :] = 0
            else:
                new_valid = valid.clone()
                new_valid[~keep] = 0
            if not new_valid.any():
                idx0 = int(torch.randint(0, valid.shape[0], (1,)).item())
                if new_valid.dim() == 2:
                    new_valid[idx0, :] = valid[idx0, :]
                else:
                    new_valid[idx0] = valid[idx0]
            sample["valid"] = new_valid

        return sample


class BinaryFocalLossWithLogits(nn.Module):
    """Binary focal loss with logits, numerically stable.

    L = -alpha_t * (1 - p_t)^gamma * log(p_t)

    where ``p_t = p`` for positives and ``1 - p`` for negatives, and
    ``alpha_t = alpha`` for positives, ``1 - alpha`` for negatives.
    Implemented via ``binary_cross_entropy_with_logits`` so it stays stable
    for very confident predictions (no explicit ``log(sigmoid(x))``).

    Args:
        alpha: weight for the positive class in ``[0, 1]``. Set ``alpha`` >
            0.5 to upweight positives (rare class). Pass ``None`` to disable
            alpha balancing entirely.
        gamma: focusing parameter; higher ``gamma`` more aggressively
            down-weights easy examples.
        reduction: ``"mean" | "sum" | "none"``.
    """

    def __init__(
        self,
        alpha: float | None = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if alpha is not None and not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0,1] or None, got {alpha}")
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"unknown reduction: {reduction}")
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        targets = targets.to(dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        p_t = torch.exp(-bce).clamp(min=1e-7, max=1.0 - 1e-7)
        focal = (1.0 - p_t).pow(self.gamma) * bce
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
            focal = alpha_t * focal
        if self.reduction == "mean":
            return focal.mean()
        if self.reduction == "sum":
            return focal.sum()
        return focal


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="dataset_by_view", type=Path)
    p.add_argument("--view", required=True, choices=list(VIEWS))
    p.add_argument(
        "--item",
        type=int,
        required=True,
        choices=list(ITEM_INDICES),
        metavar="N",
        help="Which left-side item (1..17) to predict.",
    )
    p.add_argument("--labels-json", default="track1_train.json", type=Path)
    p.add_argument(
        "--label-side",
        choices=list(LABEL_SIDES),
        default="left",
        help="Which body-side score to train against: 'left' reads the "
             "'left' key in track1_train.json (and L1..L17 in the eval CSV), "
             "'right' reads the 'right' key (and R1..R17). Typical usage: "
             "--view left  --label-side left ; --view right --label-side right.",
    )
    p.add_argument(
        "--skip-if-not-preferred",
        action="store_true",
        help="Exit early (no training) if --view is not among the preferred "
             "camera views for --item (see labels.preferred_views_for_item). "
             "Useful for scripts that call train.py for every view.",
    )
    p.add_argument("--ckpt-dir", default="checkpoints", type=Path)

    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--val-frac", type=float, default=0.1,
                   help="Patient-disjoint val fraction held out of the 94 "
                        "train patients to pick best ckpt. "
                        "Used only when --val-patients/--val-csv not given.")
    p.add_argument(
        "--val-patients",
        type=str,
        default=None,
        help="Comma-separated patient_ids (e.g. '4,5,18,26') to use as val. "
             "Overrides --val-frac. When --val-csv is also given, this "
             "further restricts which CSV patients become val (otherwise "
             "all patients in the CSV are used as val).",
    )
    p.add_argument(
        "--val-csv",
        type=Path,
        default=None,
        help="Use the held-out test CSV (combined_track_eval_kaggle.csv) as "
             "the validation set: train uses ALL patients in --labels-json, "
             "val patients come from CSV track1-* rows. Val labels are "
             "loaded from the CSV, so they can be patients not present in "
             "--labels-json. Combine with --val-patients to restrict to a "
             "subset of CSV patients.",
    )
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=0)

    p.add_argument("--aug-kp-noise", type=float, default=0.0,
                   help="Add Gaussian noise (std in pixel units) to valid "
                        "keypoints during training. Off by default (0). "
                        "Try 1.0 - 3.0 for moderate augmentation.")
    p.add_argument("--aug-time-mask-prob", type=float, default=0.0,
                   help="Per-frame probability of masking out the frame "
                        "(valid[t] := 0). Off by default. Try 0.05 - 0.15.")
    p.add_argument("--balance-sampler", action="store_true",
                   help="Use WeightedRandomSampler so each batch is "
                        "approximately class-balanced (1:1 for binary). "
                        "When enabled, BCE pos_weight is forced to 1.0 and "
                        "focal alpha auto-mode is forced to 0.5 to avoid "
                        "double class re-weighting.")

    p.add_argument("--loss", choices=["bce", "focal"], default="bce",
                   help="bce = BCEWithLogits + pos_weight (class re-weighting). "
                        "focal = sigmoid focal loss (no pos_weight; "
                        "alpha handles imbalance).")
    p.add_argument("--focal-gamma", type=float, default=2.0,
                   help="Focusing parameter for focal loss.")
    p.add_argument("--focal-alpha", type=float, default=-1.0,
                   help="Positive-class weight for focal loss in [0,1]. "
                        "-1 (default) = auto = (1 - train pos_rate), which "
                        "upweights the rare class.")

    p.add_argument("--d-spatial", type=int, default=64)
    p.add_argument("--n-heads-s", type=int, default=4)
    p.add_argument("--n-layers-s", type=int, default=2)
    p.add_argument("--d-temporal", type=int, default=256)
    p.add_argument("--n-heads-t", type=int, default=4)
    p.add_argument("--n-layers-t", type=int, default=4)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--dropout", type=float, default=0)

    p.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=(1920, 1080),
        metavar=("W", "H"),
        help="Frame WxH used to normalise xy for sin/cos PE.",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_patient_list(spec: str) -> set[str]:
    """'4,5, 18,26' -> {'0004', '0005', '0018', '0026'}."""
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
    """Patient-disjoint split: subjects in val never appear in train.

    If ``val_subjects`` is provided, use it as the explicit val set (the rest
    of the subjects become train); otherwise sample ``val_frac`` of patients
    deterministically from ``seed``.
    """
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


def collate(samples: list[dict[str, Any]]) -> dict[str, torch.Tensor | list[Any]]:
    out: dict[str, Any] = {}
    out["keypoints"] = torch.stack([s["keypoints"] for s in samples])
    out["scores"] = torch.stack([s["scores"] for s in samples])
    out["bbox"] = torch.stack([s["bbox"] for s in samples])
    out["valid"] = torch.stack([s["valid"] for s in samples])
    out["view"] = torch.stack([s["view"] for s in samples])
    out["frame_indices"] = torch.stack([s["frame_indices"] for s in samples])
    out["label"] = torch.stack([s["label"] for s in samples])
    out["subject_id"] = [s["subject_id"] for s in samples]
    out["clip_name"] = [s["clip_name"] for s in samples]
    out["view_name"] = [s["view_name"] for s in samples]
    return out


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * base_lr * (1.0 + np.cos(np.pi * progress))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    image_size: torch.Tensor,
) -> dict[str, float]:
    """Patient-level single-view single-item binary metrics.

    Computed by soft-averaging per-clip ``sigmoid(logit)`` for each
    ``subject_id`` and binarising once at 0.5. This matches the per-view
    column of :mod:`inference`'s accuracy table, so the val numbers reported
    here are directly comparable to the per-view ``acc/f1`` printed at test
    time.

    ``val_loss`` is still the mean per-clip BCE/focal loss (same as before)
    -- it's only used to monitor optimization, not to pick the best ckpt.
    """
    model.eval()
    total_loss = 0.0
    total_n = 0
    prob_sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    label_by_sid: dict[str, int] = {}
    for batch in loader:
        kp = batch["keypoints"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        labels_t = batch["label"].to(device, non_blocking=True)
        logits = model(kp, valid=valid, image_size=image_size)
        loss = criterion(logits, labels_t)
        total_loss += loss.item() * kp.size(0)
        total_n += kp.size(0)
        probs = torch.sigmoid(logits).view(-1).detach().cpu().numpy()
        labels_np = labels_t.view(-1).detach().cpu().numpy()
        for i, sid in enumerate(batch["subject_id"]):
            prob_sums[sid] = prob_sums.get(sid, 0.0) + float(probs[i])
            counts[sid] = counts.get(sid, 0) + 1
            label_by_sid[sid] = int(labels_np[i])

    if not prob_sums:
        return {
            "val_loss": float("nan"), "val_acc": float("nan"),
            "val_precision": float("nan"), "val_recall": float("nan"),
            "val_f1": float("nan"), "val_pos_rate": float("nan"),
            "val_n_patients": 0, "val_n_clips": 0,
        }

    sids = sorted(prob_sums.keys())
    patient_probs = np.array([prob_sums[s] / counts[s] for s in sids])
    patient_labels = np.array([label_by_sid[s] for s in sids], dtype=np.int32)
    patient_preds = (patient_probs > 0.5).astype(np.int32)

    tp = int(((patient_preds == 1) & (patient_labels == 1)).sum())
    fp = int(((patient_preds == 1) & (patient_labels == 0)).sum())
    fn = int(((patient_preds == 0) & (patient_labels == 1)).sum())
    acc = float((patient_preds == patient_labels).mean())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    pos_rate = float(patient_labels.mean())

    return {
        "val_loss": total_loss / max(1, total_n),
        "val_acc": acc,
        "val_precision": precision,
        "val_recall": recall,
        "val_f1": f1,
        "val_pos_rate": pos_rate,
        "val_n_patients": len(sids),
        "val_n_clips": total_n,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = args.device

    view_root = args.root / args.view
    if not view_root.is_dir():
        raise FileNotFoundError(view_root)

    pref_views = preferred_views_for_item(args.item)
    is_preferred = args.view in pref_views
    print(
        f"[train] view={args.view}  item={args.item}  "
        f"label-side={args.label_side}  device={device}"
    )
    print(
        f"[train] preferred views for item {args.item}: {sorted(pref_views)} "
        f"({'OK' if is_preferred else 'NOT preferred'})"
    )
    if not is_preferred and args.skip_if_not_preferred:
        print(
            f"[train] --skip-if-not-preferred set and view={args.view} "
            f"is not in {sorted(pref_views)}, exiting without training."
        )
        return

    base = PoseDataset(root_dir=view_root, sequence_length=args.seq_len)
    train_labels_map = load_left_labels(
        args.labels_json, item=args.item, side=args.label_side
    )
    print(
        f"[train] base clips={len(base)}  "
        f"json-labelled patients (train pool, side={args.label_side})"
        f"={len(train_labels_map)}"
    )

    if args.val_csv is not None:
        val_labels_full = load_csv_left_labels(
            args.val_csv, item=args.item, side=args.label_side
        )
        if not val_labels_full:
            raise RuntimeError(f"No track1-* rows parsed from {args.val_csv}")
        if args.val_patients:
            wanted = parse_patient_list(args.val_patients)
            missing = sorted(wanted - set(val_labels_full))
            if missing:
                print(
                    f"[train] WARNING: --val-patients not in CSV: {missing}"
                )
            val_labels_map = {
                k: v for k, v in val_labels_full.items() if k in wanted
            }
            if not val_labels_map:
                raise RuntimeError(
                    "None of --val-patients are present in --val-csv."
                )
        else:
            val_labels_map = val_labels_full

        train_overlap = set(train_labels_map) & set(val_labels_map)
        if train_overlap:
            print(
                f"[train] WARNING: {len(train_overlap)} patient(s) appear in "
                f"BOTH --labels-json and --val-csv -> dropped from train pool: "
                f"{sorted(train_overlap)}"
            )
            train_labels_map = {
                k: v for k, v in train_labels_map.items() if k not in train_overlap
            }

        train_ds = LabeledPoseDataset(base, train_labels_map)
        val_ds = LabeledPoseDataset(base, val_labels_map)
        train_patients = sorted(set(train_ds.subject_ids))
        val_patients = sorted(set(val_ds.subject_ids))
        split_kind = (
            f"--val-csv={args.val_csv.name}"
            + (f", --val-patients" if args.val_patients else "")
        )
    else:
        ds = LabeledPoseDataset(base, train_labels_map)
        print(f"[train] usable clips after label filter={len(ds)}")

        explicit_val = (
            parse_patient_list(args.val_patients) if args.val_patients else None
        )
        if explicit_val is not None:
            present = set(ds.subject_ids)
            missing = sorted(explicit_val - present)
            if missing:
                print(
                    f"[train] WARNING: requested val patients not in dataset/labels: {missing}"
                )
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
        f"[train] split ({split_kind})  "
        f"train_patients={len(train_patients)}  val_patients={len(val_patients)}  "
        f"(train_clips={len(train_ds)}  val_clips={len(val_ds)})"
    )
    print(f"[train] val patient IDs: {', '.join(val_patients)}")

    train_ds_for_loader: Dataset = train_ds
    if args.aug_kp_noise > 0 or args.aug_time_mask_prob > 0:
        train_ds_for_loader = AugmentTrainDataset(
            train_ds,
            kp_noise_std=args.aug_kp_noise,
            time_mask_prob=args.aug_time_mask_prob,
        )
        print(
            f"[train] augmentation enabled: kp_noise_std={args.aug_kp_noise:g}px, "
            f"time_mask_prob={args.aug_time_mask_prob:g}"
        )

    sampler: WeightedRandomSampler | None = None
    if args.balance_sampler:
        train_clip_subjects = (
            list(train_ds.subject_ids) if hasattr(train_ds, "subject_ids")
            else [train_ds.dataset.subject_ids[i] for i in train_ds.indices]
        )
        clip_labels = np.array(
            [int(train_labels_map[s][0]) for s in train_clip_subjects],
            dtype=np.int64,
        )
        class_freq = np.bincount(clip_labels, minlength=2).astype(np.float64)
        class_freq[class_freq == 0] = 1.0
        clip_weights = 1.0 / class_freq[clip_labels]
        sampler = WeightedRandomSampler(
            torch.as_tensor(clip_weights, dtype=torch.double),
            num_samples=len(clip_weights),
            replacement=True,
        )
        print(
            f"[train] balance-sampler ON  "
            f"clip class freq=(neg={int(class_freq[0])}, pos={int(class_freq[1])})  "
            f"weights=(neg={1.0/class_freq[0]:.4f}, pos={1.0/class_freq[1]:.4f})"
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

    model_kwargs = dict(
        num_keypoints=133,
        in_dim=2,
        num_classes=1,
        seq_len=args.seq_len,
        d_spatial=args.d_spatial,
        n_heads_s=args.n_heads_s,
        n_layers_s=args.n_layers_s,
        d_temporal=args.d_temporal,
        n_heads_t=args.n_heads_t,
        n_layers_t=args.n_layers_t,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        image_size=tuple(args.image_size),
    )
    model = PoseActionTransformer(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] model params={n_params/1e6:.2f}M")

    train_label_arr = np.stack(
        [train_labels_map[s] for s in train_patients], axis=0
    )
    pos = float(train_label_arr.sum())
    neg = float(train_label_arr.shape[0] - pos)
    pos_w = torch.tensor(
        min(neg / max(pos, 1.0), 20.0), dtype=torch.float32
    )
    pos_rate_train = pos / max(train_label_arr.shape[0], 1)
    print(
        f"[train] item={args.item}  train pos_rate={pos_rate_train:.3f}  "
        f"pos_weight (clipped at 20)={pos_w.item():.3f}"
    )

    loss_meta: dict[str, Any] = {
        "type": args.loss,
        "balance_sampler": bool(args.balance_sampler),
    }
    if args.loss == "bce":
        if args.balance_sampler:
            pos_w_eff = torch.tensor(1.0, dtype=torch.float32)
            print(
                "[train] balance-sampler ON -> "
                f"BCE pos_weight forced 1.0 (was {pos_w.item():.3f})"
            )
        else:
            pos_w_eff = pos_w
        criterion: nn.Module = nn.BCEWithLogitsLoss(
            pos_weight=pos_w_eff.to(device)
        )
        loss_meta["pos_weight"] = float(pos_w_eff.item())
        print(
            f"[train] loss = BCEWithLogitsLoss(pos_weight={pos_w_eff.item():.3f})"
        )
    else:
        if args.balance_sampler and args.focal_alpha < 0:
            focal_alpha = 0.5
            alpha_src = "balance-sampler ON -> 0.5"
        elif args.focal_alpha < 0:
            focal_alpha = float(np.clip(1.0 - pos_rate_train, 0.05, 0.95))
            alpha_src = "auto = 1 - pos_rate"
        else:
            focal_alpha = float(args.focal_alpha)
            alpha_src = "explicit"
        criterion = BinaryFocalLossWithLogits(
            alpha=focal_alpha, gamma=args.focal_gamma, reduction="mean"
        )
        loss_meta.update({"alpha": focal_alpha, "gamma": float(args.focal_gamma)})
        print(
            f"[train] loss = BinaryFocalLossWithLogits"
            f"(alpha={focal_alpha:.3f} [{alpha_src}], gamma={args.focal_gamma:g})"
        )

    optim = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    image_size_t = torch.tensor(args.image_size, dtype=torch.float32, device=device)
    item_dir = args.ckpt_dir / f"item{args.item:02d}"
    item_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = item_dir / f"{args.view}_{args.label_side}.pt"

    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs

    best_metric = -float("inf")
    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        running_correct = 0
        running_samples = 0
        epoch_loss_sum = 0.0
        epoch_correct = 0
        epoch_samples = 0
        for it, batch in enumerate(train_loader):
            lr = cosine_lr(global_step, total_steps, warmup_steps, args.lr)
            for pg in optim.param_groups:
                pg["lr"] = lr

            kp = batch["keypoints"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            logits = model(kp, valid=valid, image_size=image_size_t)
            loss = criterion(logits, labels)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

            with torch.no_grad():
                preds = (torch.sigmoid(logits) > 0.5).float()
                batch_correct = int((preds == labels).float().sum().item())

            bs = kp.size(0)
            running_loss += loss.item() * bs
            running_correct += batch_correct
            running_samples += bs
            epoch_loss_sum += loss.item() * bs
            epoch_correct += batch_correct
            epoch_samples += bs

            global_step += 1
            if (it + 1) % args.log_every == 0:
                window_loss = running_loss / max(1, running_samples)
                window_acc = running_correct / max(1, running_samples)
                running_loss = 0.0
                running_correct = 0
                running_samples = 0
                print(
                    f"  ep{epoch:03d} it{it+1:04d}/{steps_per_epoch}  "
                    f"train_loss={window_loss:.4f}  train_acc={window_acc:.4f}  "
                    f"lr={lr:.2e}"
                )

        train_loss_epoch = epoch_loss_sum / max(1, epoch_samples)
        train_acc_epoch = epoch_correct / max(1, epoch_samples)

        metrics = evaluate(model, val_loader, criterion, device, image_size_t)
        dt = time.time() - t0
        epoch_summary = {
            "train_loss": train_loss_epoch,
            "train_acc": train_acc_epoch,
            **metrics,
        }
        print(
            f"[epoch {epoch:03d}]  "
            + "  ".join(f"{k}={v:.4f}" for k, v in epoch_summary.items())
            + f"  ({dt:.1f}s)"
        )

        score = metrics["val_acc"]
        if score > best_metric:
            best_metric = score
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_kwargs": model_kwargs,
                    "view": args.view,
                    "item": args.item,
                    "label_side": args.label_side,
                    "epoch": epoch,
                    "val_metrics": metrics,
                    "train_loss": train_loss_epoch,
                    "train_acc": train_acc_epoch,
                    "loss_meta": loss_meta,
                    "aug_meta": {
                        "kp_noise_std": float(args.aug_kp_noise),
                        "time_mask_prob": float(args.aug_time_mask_prob),
                        "balance_sampler": bool(args.balance_sampler),
                    },
                    "args": vars(args) | {"root": str(args.root),
                                          "labels_json": str(args.labels_json),
                                          "ckpt_dir": str(args.ckpt_dir)},
                },
                ckpt_path,
            )
            print(f"  -> saved best to {ckpt_path}  (val_acc={best_metric:.4f})")

    print(f"[done] item={args.item} view={args.view}  best val_acc={best_metric:.4f}  ckpt={ckpt_path}")


if __name__ == "__main__":
    main()
