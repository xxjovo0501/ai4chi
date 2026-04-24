"""Score Track1 Left (L1..L17) predictions against the reference Kaggle GT.

Usage:
    python score_left.py \
        --gt   "C:/Users/xxjov/OneDrive/Documents/xwechat_files/wxid_oyz7cce9qdxr12_c52c/msg/file/2026-04/combined_track_eval_kaggle (1).csv" \
        --pred "C:/kaggle/ai4chi/submission.csv"
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

L_COLS = [f"L{i}" for i in range(1, 18)]


def load_left(csv_path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = row["ID"].strip()
            if not rid.startswith("track1"):
                continue
            try:
                vec = np.array([int(row[c]) for c in L_COLS], dtype=np.int32)
            except (KeyError, ValueError):
                continue
            if (vec < 0).any():
                continue
            out[rid] = vec
    return out


def fmt_vec(v: np.ndarray) -> str:
    return " ".join(str(int(x)) for x in v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--pred", required=True, type=Path)
    args = ap.parse_args()

    gt = load_left(args.gt)
    pred = load_left(args.pred)

    common = sorted(set(gt) & set(pred), key=lambda s: int(s.split("-")[1]))
    if not common:
        raise SystemExit("No overlapping track1 IDs between GT and submission.")

    Y = np.stack([gt[i] for i in common], axis=0)
    P = np.stack([pred[i] for i in common], axis=0)

    n_pat, n_items = Y.shape
    n_cells = n_pat * n_items

    cell_acc = (P == Y).mean()

    tp = ((P == 1) & (Y == 1)).sum(axis=0)
    fp = ((P == 1) & (Y == 0)).sum(axis=0)
    fn = ((P == 0) & (Y == 1)).sum(axis=0)
    tn = ((P == 0) & (Y == 0)).sum(axis=0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    f1_per_item = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    macro_f1 = f1_per_item.mean()

    micro_p = tp.sum() / max(tp.sum() + fp.sum(), 1)
    micro_r = tp.sum() / max(tp.sum() + fn.sum(), 1)
    micro_f1 = 2 * micro_p * micro_r / max(micro_p + micro_r, 1e-12)

    pred_total = P.sum(axis=1)
    gt_total = Y.sum(axis=1)
    total_mae = np.abs(pred_total - gt_total).mean()
    total_rmse = np.sqrt(((pred_total - gt_total) ** 2).mean())

    exact_match = (P == Y).all(axis=1).mean()
    hamming_loss = (P != Y).mean()

    denom = np.maximum((P == 1) | (Y == 1), 1).sum(axis=1)
    inter = ((P == 1) & (Y == 1)).sum(axis=1)
    union = ((P == 1) | (Y == 1)).sum(axis=1)
    sample_iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0).mean()

    print(f"Patients evaluated      : {n_pat}")
    print(f"Total cells (17 x N)    : {n_cells}")
    print()
    print("=== Item-level (binary) ===")
    print(f"Cell accuracy           : {cell_acc:.4f}  ({(P == Y).sum()}/{n_cells})")
    print(f"Hamming loss            : {hamming_loss:.4f}")
    print(f"Macro-F1 (avg over 17)  : {macro_f1:.4f}")
    print(f"Micro-F1                : {micro_f1:.4f}")
    print(f"Mean per-item precision : {precision.mean():.4f}")
    print(f"Mean per-item recall    : {recall.mean():.4f}")
    print()
    print("=== Patient-level ===")
    print(f"Exact-match (17/17)     : {exact_match:.4f}  ({int(exact_match * n_pat)}/{n_pat})")
    print(f"Sample-mean IoU         : {sample_iou:.4f}")
    print(f"Total-score MAE         : {total_mae:.3f}")
    print(f"Total-score RMSE        : {total_rmse:.3f}")
    print()
    print("=== Per-item breakdown (L1..L17) ===")
    print(f"{'item':>4} {'acc':>6} {'P':>6} {'R':>6} {'F1':>6} {'TP':>3} {'FP':>3} {'FN':>3} {'TN':>3} {'#pos_gt':>7}")
    for i in range(n_items):
        item_acc = (P[:, i] == Y[:, i]).mean()
        print(
            f"L{i + 1:<3d} {item_acc:6.3f} {precision[i]:6.3f} "
            f"{recall[i]:6.3f} {f1_per_item[i]:6.3f} "
            f"{int(tp[i]):3d} {int(fp[i]):3d} {int(fn[i]):3d} {int(tn[i]):3d} "
            f"{int(Y[:, i].sum()):7d}"
        )

    print()
    print("=== Per-patient breakdown ===")
    print(f"{'ID':>10} {'GT_sum':>6} {'PR_sum':>6} {'|diff|':>6} {'#match/17':>10}  GT -> PRED")
    for i, sid in enumerate(common):
        match = int((P[i] == Y[i]).sum())
        diff = int(abs(int(pred_total[i]) - int(gt_total[i])))
        print(
            f"{sid:>10} {int(gt_total[i]):6d} {int(pred_total[i]):6d} "
            f"{diff:6d} {match:>5d}/17    "
            f"{fmt_vec(Y[i])}  ->  {fmt_vec(P[i])}"
        )


if __name__ == "__main__":
    main()
