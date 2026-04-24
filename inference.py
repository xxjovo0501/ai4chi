"""4-view weighted soft-probability inference for a single item.

Loads ``checkpoints/item{N:02d}/{left,right,forward,backward}.pt``, runs each
view's model on its corresponding clips, then aggregates per patient with two
levels of soft averaging:

1. **Clip -> view** (inside ``run_view``): for each (subject, view), average
   the per-clip ``sigmoid(logit)`` -> a single ``view_prob`` in ``[0, 1]``.
   No per-clip binarisation, so confidence is preserved.

2. **View -> patient** (in ``main``): weighted soft mean across views::

       final_prob = sum(w_v * view_prob_v) / sum(w_v)        # only over views with w_v > 0
       pred       = int(final_prob > vote_fraction)

   Weights:

   * For "side" items {1,2,3,6,7,9,10,11,12,13,15,16}, the ``left`` and
     ``right`` views are primary (``--primary-weight``, default 1.0).
   * For "fb" items {4,5,8,14,17}, ``forward`` and ``backward`` are primary.
   * Non-primary ("secondary") views default to weight ``0.0``
     (``--secondary-weight``), i.e. **the final prediction only listens to
     the views considered good for this item**. Pass e.g.
     ``--secondary-weight 1.0`` to bring them back as a tie-breaker.
   * Secondary views are still loaded and reported in the per-view table /
     per-view accuracy summary for diagnostics; they just don't contribute
     to the final prediction when their weight is 0.

``--threshold`` is purely a *display* threshold (turns a per-view probability
into a 0/1 in the per-view-binary table and the per-view accuracy report);
the final prediction is computed entirely on probabilities and only
binarised once at the very end.

Usage::

    # raw predictions only
    python inference.py --item 3 --root dataset_by_view --ckpt-dir checkpoints

    # with ground truth: pick exactly ONE source
    #   train labels (94 patients) -- mostly for sanity check
    python inference.py --item 3 --labels-json track1_train.json

    #   eval CSV (16 held-out test patients, the real test set)
    python inference.py --item 3 --labels-csv "...combined_track_eval_kaggle.csv"

Output: a JSON file (default ``predictions.json``) of the form::

    [{"patient_id": 1,
      "item": 3,
      "pred": 1,
      "final_prob": 0.7321,
      "per_view_prob": {"left": 0.83, "right": 0.78, "forward": 0.55, "backward": 0.62},
      "per_view_bin":  {"left":   1,  "right":   1,  "forward":   1,  "backward":   1},
      "total_weight": 6.0, "n_views": 4}, ...]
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
    ITEM_INDICES,
    LABEL_SIDES,
    load_csv_left_labels,
    load_left_labels,
    preferred_views_for_item,
)
from model import PoseActionTransformer
from pose_dataset import VIEWS, PoseDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="dataset_by_view", type=Path)
    p.add_argument("--ckpt-dir", default="checkpoints", type=Path)
    p.add_argument("--out", default="predictions.json", type=Path)
    p.add_argument(
        "--item",
        type=int,
        required=True,
        choices=list(ITEM_INDICES),
        metavar="N",
        help="Which left-side item (1..17) to predict (must match training).",
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--labels-json",
        default=None,
        type=Path,
        help="Ground truth from track1_train.json (94 train patients).",
    )
    src.add_argument(
        "--labels-csv",
        default=None,
        type=Path,
        help="Ground truth from combined_track_eval_kaggle CSV "
             "(16 held-out test patients). Uses L*/R* columns based on "
             "--label-side.",
    )
    p.add_argument(
        "--label-side",
        choices=list(LABEL_SIDES),
        default="left",
        help="Which body-side score to compare against: 'left' reads the "
             "'left' JSON key / L1..L17 CSV columns; 'right' reads 'right' / "
             "R1..R17. Should match what each ckpt was trained on.",
    )
    p.add_argument("--seq-len", type=int, default=None,
                   help="Override seq_len; default = use each ckpt's training seq_len.")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Display-only threshold: turns each view's mean "
                        "sigmoid probability into a 0/1 for the per-view "
                        "table and per-view accuracy report. Does NOT "
                        "affect the final prediction (which uses the "
                        "weighted soft mean of probabilities binarised once "
                        "via --vote-fraction).")
    p.add_argument("--primary-weight", type=float, default=1.0,
                   help="Vote weight for views considered primary for this "
                        "item (left,right for side items; "
                        "forward,backward for fb items). Default 1.0.")
    p.add_argument("--secondary-weight", type=float, default=0.0,
                   help="Vote weight for the remaining (non-primary) views. "
                        "Default 0.0: the final prediction only uses the "
                        "primary views. Set e.g. 1.0 to also include "
                        "secondary views (still down-weighted vs primary "
                        "if --primary-weight is larger).")
    p.add_argument("--vote-fraction", type=float, default=0.5,
                   help="Final prediction is positive iff the weighted soft "
                        "mean of per-view probabilities exceeds this. "
                        "Default 0.5.")
    p.add_argument(
        "--patients",
        type=str,
        default=None,
        help="Comma-separated patient_ids to restrict the per-patient table "
             "and accuracy report to (e.g. '4,5,18,26'). "
             "If omitted, every patient with predictions is shown.",
    )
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
    out: dict[str, Any] = {
        "keypoints": torch.stack([s["keypoints"] for s in samples]),
        "valid": torch.stack([s["valid"] for s in samples]),
        "subject_id": [s["subject_id"] for s in samples],
        "clip_name": [s["clip_name"] for s in samples],
        "view_name": [s["view_name"] for s in samples],
    }
    return out


@torch.no_grad()
def run_view(
    view: str,
    ckpt_path: Path,
    root: Path,
    args: argparse.Namespace,
) -> dict[str, float]:
    """Return ``subject_id -> mean sigmoid probability`` for one camera view.

    If a subject has multiple clips for this view, the per-clip sigmoid
    probabilities are *soft-averaged* (no per-clip binarisation) so that
    confidence information is preserved for the cross-view aggregation.
    """
    if not ckpt_path.is_file():
        print(f"[infer] {view}: ckpt missing ({ckpt_path}), skipping this view")
        return {}

    ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
    kwargs = dict(ckpt["model_kwargs"])
    if args.seq_len is not None:
        kwargs["seq_len"] = args.seq_len
    seq_len = kwargs["seq_len"]
    image_size = kwargs.get("image_size", (1920, 1080))

    ckpt_item = ckpt.get("item")
    if ckpt_item is not None and ckpt_item != args.item:
        print(
            f"[infer] WARNING: ckpt {ckpt_path} was trained for item {ckpt_item} "
            f"but you asked for item {args.item}"
        )
    ckpt_side = ckpt.get("label_side")
    if ckpt_side is not None and ckpt_side != args.label_side:
        print(
            f"[infer] {view}: ckpt trained with label-side={ckpt_side} "
            f"(requested {args.label_side}) -> skipping this view "
            f"(it predicts a different target)."
        )
        return {}

    model = PoseActionTransformer(**kwargs).to(args.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    view_root = root / view
    if not view_root.is_dir():
        print(f"[infer] {view}: data folder missing ({view_root}), skipping")
        return {}

    ds = PoseDataset(root_dir=view_root, sequence_length=seq_len)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        collate_fn=collate,
    )

    image_size_t = torch.tensor(image_size, dtype=torch.float32, device=args.device)

    prob_sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for batch in loader:
        kp = batch["keypoints"].to(args.device, non_blocking=True)
        valid = batch["valid"].to(args.device, non_blocking=True)
        logits = model(kp, valid=valid, image_size=image_size_t)
        prob = torch.sigmoid(logits).view(-1).cpu().numpy()
        for i, sid in enumerate(batch["subject_id"]):
            prob_sums[sid] += float(prob[i])
            counts[sid] += 1

    return {sid: prob_sums[sid] / counts[sid] for sid in prob_sums}


def _eval(preds: np.ndarray, labs: np.ndarray) -> dict[str, float]:
    """Single-class binary metrics."""
    acc = float((preds == labs).mean())
    tp = int(((preds == 1) & (labs == 1)).sum())
    fp = int(((preds == 1) & (labs == 0)).sum())
    fn = int(((preds == 0) & (labs == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n": int(len(preds)),
        "pos_rate": float(labs.mean()),
    }


def main() -> None:
    args = parse_args()
    item_dir = args.ckpt_dir / f"item{args.item:02d}"
    primary_views = preferred_views_for_item(args.item)
    view_weight: dict[str, float] = {
        v: args.primary_weight if v in primary_views else args.secondary_weight
        for v in VIEWS
    }
    voting_views = [v for v in VIEWS if view_weight[v] > 0]
    print(f"[infer] device={args.device}  item={args.item}  ckpt-dir={item_dir}")
    print(
        f"[infer] view weights (primary={sorted(primary_views)}): "
        + ", ".join(f"{v}={view_weight[v]:g}" for v in VIEWS)
    )
    print(f"[infer] views actually used for the final vote: {voting_views}")

    per_view_preds: dict[str, dict[str, float]] = {}
    for view in VIEWS:
        ckpt_path = item_dir / f"{view}_{args.label_side}.pt"
        per_view_preds[view] = run_view(view, ckpt_path, args.root, args)
        print(f"[infer] {view}: produced predictions for {len(per_view_preds[view])} patients")

    all_subjects: set[str] = set()
    for d in per_view_preds.values():
        all_subjects.update(d)

    if args.patients:
        wanted = _parse_patient_list(args.patients)
        missing = sorted(wanted - all_subjects)
        if missing:
            print(f"[infer] WARNING: requested patients with no predictions: {missing}")
        all_subjects = all_subjects & wanted
        if not all_subjects:
            raise RuntimeError("None of the requested --patients have predictions.")
        print(f"[infer] filtering to {len(all_subjects)} requested patient(s)")

    per_view_bin: dict[str, dict[str, int]] = {
        v: {sid: int(val > args.threshold) for sid, val in per_view_preds[v].items()}
        for v in VIEWS
    }

    results: list[dict[str, Any]] = []
    final_by_subject: dict[str, int] = {}
    final_prob_by_subject: dict[str, float] = {}
    per_patient_table: list[
        tuple[str, dict[str, float | None], float, int, int]
    ] = []
    for sid in sorted(all_subjects):
        per_view_record: dict[str, float] = {}
        per_view_for_print: dict[str, float | None] = {}
        weighted_prob_sum = 0.0
        total_weight = 0.0
        n_views = 0
        for view in VIEWS:
            if sid in per_view_preds[view]:
                p = per_view_preds[view][sid]
                w = view_weight[view]
                per_view_record[view] = p
                per_view_for_print[view] = p
                if w > 0:
                    weighted_prob_sum += w * p
                    total_weight += w
                    n_views += 1
            else:
                per_view_for_print[view] = None
        if n_views == 0 or total_weight <= 0:
            continue
        final_prob = weighted_prob_sum / total_weight
        final = int(final_prob > args.vote_fraction)
        final_by_subject[sid] = final
        final_prob_by_subject[sid] = final_prob

        results.append(
            {
                "patient_id": int(sid),
                "item": args.item,
                "pred": final,
                "final_prob": round(final_prob, 4),
                "per_view_prob": {v: round(p, 4) for v, p in per_view_record.items()},
                "per_view_bin": {
                    v: int(p > args.threshold) for v, p in per_view_record.items()
                },
                "total_weight": round(total_weight, 4),
                "n_views": n_views,
            }
        )
        per_patient_table.append(
            (sid, per_view_for_print, final_prob, final, n_views)
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[infer] wrote {len(results)} predictions -> {args.out}")

    if args.labels_csv is not None:
        gt_full = load_csv_left_labels(
            args.labels_csv, item=args.item, side=args.label_side
        )
        gt_source = f"csv:{args.labels_csv.name}[side={args.label_side}]"
    elif args.labels_json is not None:
        gt_full = load_left_labels(
            args.labels_json, item=args.item, side=args.label_side
        )
        gt_source = f"json:{args.labels_json.name}[side={args.label_side}]"
    else:
        gt_full = {}
        gt_source = "none"
    gt: dict[str, int] = {sid: int(vec[0]) for sid, vec in gt_full.items()}
    if gt:
        print(f"[infer] ground truth source = {gt_source}  ({len(gt)} patients)")

    col_w = 6

    def _col_name(v: str) -> str:
        tag = v[:4]
        return f"{tag}*" if v in primary_views else tag

    header = (
        f"\n{'pid':>5}  "
        + "  ".join(f"{_col_name(v):^{col_w}}" for v in VIEWS)
        + f"  {'PROB':^{col_w}}  {'PRED':^4}"
        + (f"  {'GT':^3}" if gt else "")
    )
    print(header)
    print("-" * len(header))
    for sid, pv, final_prob, final, _ in per_patient_table:
        cells = []
        for view in VIEWS:
            cells.append(f"{pv[view]:.3f}" if pv[view] is not None else "-")
        line = f"{sid:>5}  " + "  ".join(f"{c:^{col_w}}" for c in cells)
        line += f"  {final_prob:^{col_w}.3f}  {final:^4}"
        if gt:
            if sid in gt:
                line += f"  {gt[sid]:^3}"
            else:
                line += f"  {'?':^3}"
        print(line)

    if not gt:
        return

    common = sorted(set(final_by_subject) & set(gt))
    if not common:
        print("\n[infer] no overlap with ground truth, skipping eval")
        return

    print(
        f"\n[infer] item={args.item}  per-view + ensemble accuracy "
        f"on labelled patients:"
    )
    print(
        f"  {'source':<10}  {'n':>4}  {'acc':>7}  {'precision':>9}  "
        f"{'recall':>7}  {'f1':>7}  {'pos_rate':>8}"
    )
    for view in VIEWS:
        tag = f"{view}*" if view in primary_views else view
        common_v = sorted(set(per_view_bin[view]) & set(gt))
        if not common_v:
            print(f"  {tag:<10}  (no overlap)")
            continue
        preds = np.array([per_view_bin[view][s] for s in common_v], dtype=np.int32)
        labs = np.array([gt[s] for s in common_v], dtype=np.int32)
        m = _eval(preds, labs)
        print(
            f"  {tag:<10}  {m['n']:>4}  {m['acc']:>7.4f}  "
            f"{m['precision']:>9.4f}  {m['recall']:>7.4f}  "
            f"{m['f1']:>7.4f}  {m['pos_rate']:>8.4f}"
        )

    preds = np.array([final_by_subject[s] for s in common], dtype=np.int32)
    labs = np.array([gt[s] for s in common], dtype=np.int32)
    m = _eval(preds, labs)
    vote_tag = "VOTE(" + "+".join(v[:1].upper() for v in voting_views) + ")"
    print(
        f"  {vote_tag:<10}  {m['n']:>4}  {m['acc']:>7.4f}  "
        f"{m['precision']:>9.4f}  {m['recall']:>7.4f}  "
        f"{m['f1']:>7.4f}  {m['pos_rate']:>8.4f}"
    )


if __name__ == "__main__":
    main()
