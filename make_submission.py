"""Combine per-item-per-side track1 JSONs and an optional track2 gait
prediction JSON into a Kaggle submission CSV.

Reads:

* ``predictions_item{N}_{left|right}.json`` for N in 1..17 -> pivoted
  into the ``L1..L17, R1..R17`` format expected by the competition, with
  ``Total = sum(L*+R*)``. Missing (item, side, patient) cells are filled
  with 0.
* ``--track2-pred`` (e.g. ``predictions_track2.json``, produced by
  :mod:`inference_track2`): a single gait prediction per patient whose
  ``pred_class`` string is written to BOTH ``Left_gait_subtype`` and
  ``Right_gait_subtype``. If omitted, the two columns are:

  - filled from ``--ref`` (copied verbatim from the reference submission)
    if provided, or
  - filled with ``-1`` for track1 rows and omitted for track2 rows.

* ``--ref``: optional reference submission whose ``track2-*`` rows are
  appended verbatim (unless their gait columns are overwritten by
  ``--track2-pred``).

Usage::

    python make_submission.py \
        --pred-dir . \
        --out submission.csv \
        --ref "C:/kaggle/ai4chi/submission.csv" \
        --track2-pred predictions_track2.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ITEMS = list(range(1, 18))
SIDES = ("left", "right")
TEST_PATIENTS = [
    4, 5, 18, 26, 28, 40, 42, 43, 47, 48, 53, 54, 72, 78, 83, 85,
]
COLUMNS = (
    ["ID"]
    + [f"L{i}" for i in ITEMS]
    + [f"R{i}" for i in ITEMS]
    + ["Total", "Left_gait_subtype", "Right_gait_subtype"]
)


def load_preds(pred_dir: Path, item: int, side: str) -> dict[int, int]:
    """Return ``patient_id -> 0/1 pred`` for one (item, side)."""
    path = pred_dir / f"predictions_item{item}_{side}.json"
    if not path.is_file():
        print(f"[warn] missing {path.name} -- will default to 0")
        return {}
    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    out: dict[int, int] = {}
    for rec in records:
        pid = int(rec["patient_id"])
        out[pid] = int(rec["pred"])
    return out


def load_track2_preds(path: Path) -> dict[int, str]:
    """Return ``patient_id -> gait_subtype class string`` from a single
    track2 prediction JSON (output of :mod:`inference_track2`).
    """
    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    out: dict[int, str] = {}
    for rec in records:
        pid = int(rec["patient_id"])
        cls = rec.get("pred_class")
        if not isinstance(cls, str):
            raise ValueError(
                f"{path.name} record for pid {pid} missing 'pred_class'"
            )
        out[pid] = cls
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", type=Path, default=Path("."),
                    help="Directory containing predictions_item*.json files.")
    ap.add_argument("--out", type=Path, default=Path("submission.csv"))
    ap.add_argument("--ref", type=Path, default=None,
                    help="Reference submission CSV to copy track2-* rows from. "
                         "If omitted, only track1 rows are written.")
    ap.add_argument(
        "--track2-pred",
        type=Path,
        default=None,
        help="Optional track2 predictions JSON (from inference_track2.py). "
             "When given, its 'pred_class' overwrites BOTH "
             "Left_gait_subtype and Right_gait_subtype for every matching "
             "patient in the track2-* rows (and, if the patient also "
             "appears among track1 test patients, in the track1 row too).",
    )
    args = ap.parse_args()

    preds: dict[tuple[int, str], dict[int, int]] = {}
    for item in ITEMS:
        for side in SIDES:
            preds[(item, side)] = load_preds(args.pred_dir, item, side)

    track2_gait: dict[int, str] = {}
    if args.track2_pred is not None:
        if not args.track2_pred.is_file():
            raise FileNotFoundError(args.track2_pred)
        track2_gait = load_track2_preds(args.track2_pred)
        print(
            f"[submission] loaded {len(track2_gait)} track2 gait pred(s) "
            f"from {args.track2_pred.name}  (both columns get the same class)"
        )

    track1_rows: list[list] = []
    missing_cells = 0
    for pid in TEST_PATIENTS:
        row = [f"track1-{pid}"]
        ls: list[int] = []
        rs: list[int] = []
        for item in ITEMS:
            v = preds[(item, "left")].get(pid)
            if v is None:
                missing_cells += 1
                v = 0
            ls.append(int(v))
        for item in ITEMS:
            v = preds[(item, "right")].get(pid)
            if v is None:
                missing_cells += 1
                v = 0
            rs.append(int(v))
        row.extend(ls)
        row.extend(rs)
        total = sum(ls) + sum(rs)
        if pid in track2_gait:
            row.extend([total, track2_gait[pid], track2_gait[pid]])
        else:
            row.extend([total, -1, -1])
        track1_rows.append(row)

    track2_rows: list[list[str]] = []
    if args.ref is not None:
        if not args.ref.is_file():
            raise FileNotFoundError(args.ref)
        with args.ref.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            if header != COLUMNS:
                print(
                    f"[warn] --ref header differs from expected layout.\n"
                    f"       expected: {COLUMNS[:5]}...\n"
                    f"       got     : {header[:5]}..."
                )
            for row in reader:
                if not row or not row[0].startswith("track2-"):
                    continue
                if track2_gait:
                    try:
                        pid = int(row[0].split("-", 1)[1])
                    except (IndexError, ValueError):
                        pid = -1
                    if pid in track2_gait:
                        row = list(row)
                        row[-2] = track2_gait[pid]
                        row[-1] = track2_gait[pid]
                track2_rows.append(row)
        src = f"copied {len(track2_rows)} track2 row(s) from {args.ref.name}"
        if track2_gait:
            src += " (gait_subtype cells overwritten from --track2-pred)"
        print(f"[submission] {src}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(track1_rows)
        writer.writerows(track2_rows)

    print(f"[submission] wrote {len(track1_rows)} track1 + {len(track2_rows)} track2 = "
          f"{len(track1_rows) + len(track2_rows)} rows -> {args.out}")
    if missing_cells:
        print(
            f"[submission] WARNING: filled {missing_cells} missing (item,side,pid) "
            f"cell(s) with 0. Check prediction-dir completeness."
        )


if __name__ == "__main__":
    main()
