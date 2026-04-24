"""Track2 gait-subtype inference using the frozen-backbone + 5-class head.

Reads one or both of ``checkpoints/track2/{left|right}_{side}.pt`` and
outputs per-patient gait_subtype predictions (``WNL/type1/type2/type3/
type4``) for the requested ``--label-side``.

Only the camera view matching the mirror convention is normally trained
for a given body-side label (``view=right -> side=left``, ``view=left ->
side=right``), so by default this script loads both possible ckpts and
whichever one exists contributes its predictions. If both exist, their
per-clip softmax probabilities are averaged patient-wise before the final
argmax.

Usage::

    # Left_gait_subtype predictions for the 9 track2 test patients
    python inference_track2.py --label-side left  --out track2_left.json \
        --patients 4,6,7,13,26,35,39,42,50

    # Right_gait_subtype predictions
    python inference_track2.py --label-side right --out track2_right.json \
        --patients 4,6,7,13,26,35,39,42,50

If ``--labels-json`` or ``--labels-csv`` is given, per-patient accuracy
against those gait labels is also printed.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from labels import (
    GAIT_CLASSES,
    IDX_TO_GAIT,
    LABEL_SIDES,
    NUM_GAIT_CLASSES,
    load_gait_labels_csv,
    load_gait_labels_json,
)
from model import PoseActionTransformer
from pose_dataset import PoseDataset

TRACK2_VIEWS: tuple[str, ...] = ("left", "right")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="dataset_by_view", type=Path)
    p.add_argument("--ckpt-dir", default="checkpoints", type=Path)
    p.add_argument("--out", default="predictions_track2.json", type=Path)
    p.add_argument(
        "--label-side",
        required=True,
        choices=list(LABEL_SIDES),
        help="Which body-side gait to predict (Left_gait_subtype vs "
             "Right_gait_subtype).",
    )
    p.add_argument(
        "--views",
        nargs="+",
        default=list(TRACK2_VIEWS),
        choices=list(TRACK2_VIEWS),
        help="Which camera views to combine. Default: both (left,right). "
             "Missing ckpts are silently skipped.",
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--labels-json",
        default=None,
        type=Path,
        help="Ground truth from track2_train.json (22 train patients).",
    )
    src.add_argument(
        "--labels-csv",
        default=None,
        type=Path,
        help="Ground truth from combined_track_eval_kaggle CSV "
             "(track2-* rows, Left_/Right_gait_subtype column).",
    )
    p.add_argument(
        "--patients",
        type=str,
        default=None,
        help="Comma-separated patient_ids to restrict predictions to "
             "(e.g. '4,6,7,13,26,35,39,42,50').",
    )
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def _parse_patient_list(spec: str) -> set[str]:
    out: set[str] = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.add(f"{int(tok):04d}")
    return out


def collate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "keypoints": torch.stack([s["keypoints"] for s in samples]),
        "valid": torch.stack([s["valid"] for s in samples]),
        "subject_id": [s["subject_id"] for s in samples],
        "clip_name": [s["clip_name"] for s in samples],
    }


@torch.no_grad()
def run_view(
    view: str,
    ckpt_path: Path,
    root: Path,
    args: argparse.Namespace,
) -> dict[str, np.ndarray]:
    """Return ``subject_id -> mean softmax prob vector (len=5)`` for one view."""
    if not ckpt_path.is_file():
        print(f"[track2] {view}: ckpt missing ({ckpt_path}), skipping")
        return {}

    ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
    kwargs = dict(ckpt["model_kwargs"])
    if kwargs.get("num_classes") != NUM_GAIT_CLASSES:
        print(
            f"[track2] WARNING: ckpt {ckpt_path} has num_classes="
            f"{kwargs.get('num_classes')}, forcing {NUM_GAIT_CLASSES}"
        )
        kwargs["num_classes"] = NUM_GAIT_CLASSES
    ckpt_side = ckpt.get("label_side")
    if ckpt_side is not None and ckpt_side != args.label_side:
        print(
            f"[track2] {view}: ckpt trained for side={ckpt_side} but we "
            f"want side={args.label_side}, skipping"
        )
        return {}
    ckpt_classes = ckpt.get("gait_classes")
    if ckpt_classes is not None and tuple(ckpt_classes) != GAIT_CLASSES:
        print(
            f"[track2] WARNING: ckpt gait_classes={ckpt_classes} differs "
            f"from current {GAIT_CLASSES}"
        )

    model = PoseActionTransformer(**kwargs).to(args.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    view_root = root / view
    if not view_root.is_dir():
        print(f"[track2] {view}: data folder missing, skipping")
        return {}
    ds = PoseDataset(root_dir=view_root, sequence_length=kwargs["seq_len"])
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        collate_fn=collate,
    )
    image_size_t = torch.tensor(
        kwargs.get("image_size", (1920, 1080)),
        dtype=torch.float32, device=args.device,
    )

    prob_sums: dict[str, np.ndarray] = defaultdict(
        lambda: np.zeros(NUM_GAIT_CLASSES, dtype=np.float64)
    )
    counts: dict[str, int] = defaultdict(int)
    for batch in loader:
        kp = batch["keypoints"].to(args.device, non_blocking=True)
        valid = batch["valid"].to(args.device, non_blocking=True)
        logits = model(kp, valid=valid, image_size=image_size_t)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        for i, sid in enumerate(batch["subject_id"]):
            prob_sums[sid] += probs[i]
            counts[sid] += 1

    return {sid: prob_sums[sid] / counts[sid] for sid in prob_sums}


def main() -> None:
    args = parse_args()
    track2_dir = args.ckpt_dir / "track2"
    print(
        f"[track2] device={args.device}  label-side={args.label_side}  "
        f"ckpt-dir={track2_dir}"
    )

    per_view_preds: dict[str, dict[str, np.ndarray]] = {}
    for view in args.views:
        ckpt_path = track2_dir / f"{view}_{args.label_side}.pt"
        per_view_preds[view] = run_view(view, ckpt_path, args.root, args)
        print(
            f"[track2] {view}: got probs for {len(per_view_preds[view])} patients"
        )

    all_subjects: set[str] = set()
    for d in per_view_preds.values():
        all_subjects.update(d)

    if args.patients:
        wanted = _parse_patient_list(args.patients)
        missing = sorted(wanted - all_subjects)
        if missing:
            print(f"[track2] WARNING: requested patients with no preds: {missing}")
        all_subjects = all_subjects & wanted
        if not all_subjects:
            raise RuntimeError("None of the requested --patients have predictions.")
        print(f"[track2] filtering to {len(all_subjects)} requested patient(s)")

    if args.labels_csv is not None:
        gt_full = load_gait_labels_csv(args.labels_csv, side=args.label_side)
        gt_source = f"csv:{args.labels_csv.name}[side={args.label_side}]"
    elif args.labels_json is not None:
        gt_full = load_gait_labels_json(args.labels_json, side=args.label_side)
        gt_source = f"json:{args.labels_json.name}[side={args.label_side}]"
    else:
        gt_full = {}
        gt_source = "none"
    gt: dict[str, int] = {sid: int(v[0]) for sid, v in gt_full.items()}
    if gt:
        print(f"[track2] ground truth source = {gt_source}  ({len(gt)} patients)")

    results: list[dict[str, Any]] = []
    final_by_subject: dict[str, int] = {}
    per_view_pred_by_subject: dict[str, dict[str, int]] = {}
    for sid in sorted(all_subjects):
        probs_stack: list[np.ndarray] = []
        per_view_rec: dict[str, dict[str, float]] = {}
        per_view_pred: dict[str, int] = {}
        for view in args.views:
            if sid in per_view_preds[view]:
                p = per_view_preds[view][sid]
                probs_stack.append(p)
                per_view_rec[view] = {
                    IDX_TO_GAIT[i]: round(float(p[i]), 4)
                    for i in range(NUM_GAIT_CLASSES)
                }
                per_view_pred[view] = int(np.argmax(p))
        if not probs_stack:
            continue
        mean_probs = np.mean(np.stack(probs_stack, axis=0), axis=0)
        final_idx = int(np.argmax(mean_probs))
        final_cls = IDX_TO_GAIT[final_idx]
        final_by_subject[sid] = final_idx
        per_view_pred_by_subject[sid] = per_view_pred

        results.append(
            {
                "patient_id": int(sid),
                "label_side": args.label_side,
                "pred_idx": final_idx,
                "pred_class": final_cls,
                "final_probs": {
                    IDX_TO_GAIT[i]: round(float(mean_probs[i]), 4)
                    for i in range(NUM_GAIT_CLASSES)
                },
                "per_view_probs": per_view_rec,
                "per_view_pred": {
                    v: IDX_TO_GAIT[p] for v, p in per_view_pred.items()
                },
                "n_views": len(probs_stack),
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[track2] wrote {len(results)} predictions -> {args.out}")

    cls_w = 7
    header_views = list(args.views)
    header = (
        f"\n{'pid':>5}  "
        + "  ".join(f"{v[:4]:^{cls_w}}" for v in header_views)
        + f"  {'FINAL':^{cls_w}}"
        + (f"  {'GT':^{cls_w}}" if gt else "")
    )
    print(header)
    print("-" * len(header))
    for sid in sorted(all_subjects):
        if sid not in final_by_subject:
            continue
        cells = []
        for view in header_views:
            pv = per_view_pred_by_subject[sid].get(view)
            cells.append(IDX_TO_GAIT[pv] if pv is not None else "-")
        line = (
            f"{sid:>5}  "
            + "  ".join(f"{c:^{cls_w}}" for c in cells)
            + f"  {IDX_TO_GAIT[final_by_subject[sid]]:^{cls_w}}"
        )
        if gt:
            line += f"  {IDX_TO_GAIT[gt[sid]] if sid in gt else '?':^{cls_w}}"
        print(line)

    if not gt:
        return
    common = sorted(set(final_by_subject) & set(gt))
    if not common:
        print("\n[track2] no overlap with ground truth, skipping eval")
        return

    print(
        f"\n[track2] per-view + ensemble accuracy on "
        f"{len(common)} labelled patient(s):"
    )
    print(f"  {'source':<10}  {'n':>4}  {'acc':>7}")
    for view in args.views:
        common_v = sorted(set(per_view_pred_by_subject) & set(gt))
        common_v = [s for s in common_v if view in per_view_pred_by_subject[s]]
        if not common_v:
            print(f"  {view:<10}  (no overlap)")
            continue
        preds = np.array(
            [per_view_pred_by_subject[s][view] for s in common_v], dtype=np.int64
        )
        labs = np.array([gt[s] for s in common_v], dtype=np.int64)
        acc = float((preds == labs).mean())
        print(f"  {view:<10}  {len(common_v):>4}  {acc:>7.4f}")
    preds = np.array([final_by_subject[s] for s in common], dtype=np.int64)
    labs = np.array([gt[s] for s in common], dtype=np.int64)
    acc = float((preds == labs).mean())
    mean_tag = "MEAN(" + "+".join(v[:1].upper() for v in args.views) + ")"
    print(f"  {mean_tag:<10}  {len(common):>4}  {acc:>7.4f}")

    print("\n[track2] confusion matrix (rows=gt, cols=pred):")
    cm = np.zeros((NUM_GAIT_CLASSES, NUM_GAIT_CLASSES), dtype=np.int64)
    for s in common:
        cm[gt[s], final_by_subject[s]] += 1
    header = "       " + "  ".join(f"{c[:5]:>5}" for c in GAIT_CLASSES)
    print(header)
    for i, c in enumerate(GAIT_CLASSES):
        row = f"{c[:5]:>5}  " + "  ".join(f"{int(cm[i, j]):>5}" for j in range(NUM_GAIT_CLASSES))
        print(row)


if __name__ == "__main__":
    main()
