"""Patient-level 17-dim binary labels for the Ai4child track1 task.

Two ground-truth sources are supported:

1. ``track1_train.json`` (94 train patients, used for training)::

       [
         {"patient_id": 1,
          "left":  {"1": 0, "2": 1, ..., "17": 0, "Total": 8},
          "right": {"1": 0, ..., "Total": 6}},
         ...
       ]

   Loaded by :func:`load_left_labels`.

2. ``combined_track_eval_kaggle.csv`` (held-out test set with 16 ``track1-N``
   rows giving L1..L17 / R1..R17 / Total / gait_subtype)::

       ID,L1,L2,...,L17,R1,...,R17,Total,Left_gait_subtype,Right_gait_subtype,Usage
       track1-4,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,...,30,-1,-1,Public

   Loaded by :func:`load_csv_left_labels`.

Both loaders accept a ``side="left"|"right"`` argument so a given camera view's
model can be trained against the corresponding body-side score (e.g. the
``right`` camera view against ``right[3]`` rather than ``left[3]``).
``patient_id`` (or the int suffix in ``track1-N``) is mapped to
``PoseDataset``'s ``subject_id`` via zero-padded 4-digit format
(e.g. ``1 -> "0001"``).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

NUM_CLASSES: int = 17
ITEM_INDICES: tuple[int, ...] = tuple(range(1, NUM_CLASSES + 1))

LABEL_SIDES: tuple[str, ...] = ("left", "right")

GAIT_CLASSES: tuple[str, ...] = ("WNL", "type1", "type2", "type3", "type4")
NUM_GAIT_CLASSES: int = len(GAIT_CLASSES)
GAIT_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(GAIT_CLASSES)}
IDX_TO_GAIT: dict[int, str] = {i: c for i, c in enumerate(GAIT_CLASSES)}

SIDE_VIEWS: frozenset[str] = frozenset({"left", "right"})
FB_VIEWS: frozenset[str] = frozenset({"forward", "backward"})

ITEM_TO_PREF_VIEWS: dict[int, frozenset[str]] = {
    **{i: SIDE_VIEWS for i in (1, 2, 3, 6, 7, 9, 10, 11, 12, 13, 15, 16)},
    4: frozenset({"backward"}),
    5: frozenset({"forward"}),
    8: frozenset({"forward"}),
    14: frozenset({"forward"}),
    17: frozenset({"forward"}),
}
assert set(ITEM_TO_PREF_VIEWS) == set(ITEM_INDICES), \
    "ITEM_TO_PREF_VIEWS must cover all 17 items"

SIDE_PREF_ITEMS: frozenset[int] = frozenset(
    i for i, vs in ITEM_TO_PREF_VIEWS.items() if vs == SIDE_VIEWS
)
FB_PREF_ITEMS: frozenset[int] = frozenset(
    i for i, vs in ITEM_TO_PREF_VIEWS.items() if vs <= FB_VIEWS
)


def preferred_views_for_item(item: int) -> frozenset[str]:
    """Return the preferred camera views for this item.

    Mapping:

    * side items (1,2,3,6,7,9,10,11,12,13,15,16) -> {left, right}
    * item 4 -> {backward}
    * items 5, 8, 14, 17 -> {forward}
    """
    if item not in ITEM_TO_PREF_VIEWS:
        raise ValueError(f"item {item} not in 1..{NUM_CLASSES}")
    return ITEM_TO_PREF_VIEWS[item]


def load_left_labels(
    json_path: str | Path,
    item: int | None = None,
    side: str = "left",
) -> dict[str, np.ndarray]:
    """Load patient -> label vector from track1 JSON.

    Args:
        json_path: path to ``track1_train.json``.
        item: if ``None``, return the full 17-dim vector per patient.
            If an int in ``1..17``, return only that item as a length-1 vector
            (so downstream code can stay shape-agnostic).
        side: which top-level body-side key to read from each record,
            ``"left"`` (default, legacy behaviour) or ``"right"``.

    Returns:
        Mapping ``subject_id (str, 4-digit zero-padded) -> np.ndarray``,
        shape ``(17,)`` when ``item is None`` or ``(1,)`` otherwise.
        Entries missing the requested side or any of keys ``"1".."17"`` are
        skipped with a printed warning rather than raising.
    """
    if item is not None and item not in ITEM_INDICES:
        raise ValueError(
            f"item must be in {ITEM_INDICES} or None, got {item}"
        )
    if side not in LABEL_SIDES:
        raise ValueError(f"side must be one of {LABEL_SIDES}, got {side!r}")

    json_path = Path(json_path)
    with json_path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError(
            f"{json_path} must contain a JSON list, got {type(records).__name__}"
        )

    out: dict[str, np.ndarray] = {}
    for rec in records:
        pid = rec.get("patient_id")
        side_rec = rec.get(side)
        if pid is None or not isinstance(side_rec, dict):
            continue
        try:
            if item is None:
                vec = np.array(
                    [float(side_rec[str(i)]) for i in ITEM_INDICES],
                    dtype=np.float32,
                )
            else:
                vec = np.array([float(side_rec[str(item)])], dtype=np.float32)
        except KeyError as e:
            print(f"[labels] patient_id={pid} side={side} missing key {e}, skipping")
            continue
        out[f"{int(pid):04d}"] = vec
    return out


def load_csv_left_labels(
    csv_path: str | Path,
    item: int | None = None,
    side: str = "left",
) -> dict[str, np.ndarray]:
    """Load patient -> label vector from the combined eval CSV (track1 only).

    Only rows whose ``ID`` starts with ``track1-`` are kept; the int suffix
    becomes a 4-digit zero-padded subject_id (``track1-4`` -> ``"0004"``).
    Reads ``L1..L17`` when ``side="left"`` (default, legacy behaviour) or
    ``R1..R17`` when ``side="right"``. Rows containing the ``-1``
    placeholder (e.g. track2 rows that share the same CSV) are silently
    skipped.

    Args:
        csv_path: path to ``combined_track_eval_kaggle.csv`` (or similar).
        item: if ``None``, return the full 17-dim vector per patient.
            If an int in ``1..17``, return only that item as a length-1
            vector (matches :func:`load_left_labels` behaviour).
        side: which column family to read, ``"left"`` -> ``L1..L17`` or
            ``"right"`` -> ``R1..R17``.

    Returns:
        Mapping ``subject_id -> np.ndarray`` of shape ``(17,)`` or ``(1,)``.
    """
    if item is not None and item not in ITEM_INDICES:
        raise ValueError(
            f"item must be in {ITEM_INDICES} or None, got {item}"
        )
    if side not in LABEL_SIDES:
        raise ValueError(f"side must be one of {LABEL_SIDES}, got {side!r}")

    prefix = "L" if side == "left" else "R"

    csv_path = Path(csv_path)
    out: dict[str, np.ndarray] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV {csv_path} appears empty / has no header")
        required = ["ID"] + [f"{prefix}{i}" for i in ITEM_INDICES]
        missing = [c for c in required if c not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"CSV {csv_path} missing required columns: {missing}"
            )

        for row in reader:
            row_id = (row.get("ID") or "").strip()
            if not row_id.startswith("track1-"):
                continue
            try:
                pid = int(row_id.split("-", 1)[1])
            except (IndexError, ValueError):
                print(f"[labels] cannot parse patient id from '{row_id}', skipping")
                continue

            try:
                vals = [int(row[f"{prefix}{i}"]) for i in ITEM_INDICES]
            except (KeyError, ValueError) as e:
                print(
                    f"[labels] {row_id} bad/missing {prefix}* column ({e}), "
                    "skipping"
                )
                continue

            if any(v < 0 for v in vals):
                continue

            if item is None:
                vec = np.array(vals, dtype=np.float32)
            else:
                vec = np.array([float(vals[item - 1])], dtype=np.float32)
            out[f"{pid:04d}"] = vec
    return out


def load_gait_labels_json(
    json_path: str | Path,
    side: str = "left",
) -> dict[str, np.ndarray]:
    """Load patient -> gait-subtype class index (0..4) from track2 JSON.

    Expected JSON layout (``track2_train.json``)::

        [
          {"patient_id": 1,
           "left":  {"gait_subtype": "type3"},
           "right": {"gait_subtype": "type3"}},
          ...
        ]

    Args:
        json_path: path to ``track2_train.json``.
        side: which body-side key to read (``"left"`` or ``"right"``).

    Returns:
        ``{subject_id (4-digit str): np.array([class_idx], dtype=int64)}``.
        Records whose ``gait_subtype`` is missing or not in
        :data:`GAIT_CLASSES` are skipped with a printed warning.
    """
    if side not in LABEL_SIDES:
        raise ValueError(f"side must be one of {LABEL_SIDES}, got {side!r}")

    json_path = Path(json_path)
    with json_path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError(
            f"{json_path} must contain a JSON list, got {type(records).__name__}"
        )

    out: dict[str, np.ndarray] = {}
    for rec in records:
        pid = rec.get("patient_id")
        side_rec = rec.get(side)
        if pid is None or not isinstance(side_rec, dict):
            continue
        cls = side_rec.get("gait_subtype")
        if cls not in GAIT_TO_IDX:
            print(
                f"[labels-gait] patient_id={pid} side={side} has unknown "
                f"gait_subtype={cls!r}, skipping"
            )
            continue
        out[f"{int(pid):04d}"] = np.array([GAIT_TO_IDX[cls]], dtype=np.int64)
    return out


def load_gait_labels_csv(
    csv_path: str | Path,
    side: str = "left",
    track_prefix: str = "track2-",
) -> dict[str, np.ndarray]:
    """Load patient -> gait-subtype class index from a combined-eval CSV.

    Expects columns ``ID``, ``Left_gait_subtype``, ``Right_gait_subtype``.
    Only rows starting with ``track_prefix`` are kept. Rows whose gait cell
    is the ``-1`` placeholder (or any string not in :data:`GAIT_CLASSES`)
    are silently skipped.

    Args:
        csv_path: path to the eval CSV.
        side: ``"left"`` reads ``Left_gait_subtype``; ``"right"`` reads
            ``Right_gait_subtype``.
        track_prefix: row ID prefix to keep (``"track2-"`` for the track2
            eval rows, ``"track1-"`` for debugging against the track1 rows,
            which normally have ``-1``).

    Returns:
        ``{subject_id (4-digit str): np.array([class_idx], dtype=int64)}``.
    """
    if side not in LABEL_SIDES:
        raise ValueError(f"side must be one of {LABEL_SIDES}, got {side!r}")

    col = "Left_gait_subtype" if side == "left" else "Right_gait_subtype"
    csv_path = Path(csv_path)
    out: dict[str, np.ndarray] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV {csv_path} appears empty / has no header")
        if col not in reader.fieldnames:
            raise ValueError(
                f"CSV {csv_path} missing required column {col!r}"
            )

        for row in reader:
            row_id = (row.get("ID") or "").strip()
            if not row_id.startswith(track_prefix):
                continue
            try:
                pid = int(row_id.split("-", 1)[1])
            except (IndexError, ValueError):
                continue
            cls = (row.get(col) or "").strip()
            if cls not in GAIT_TO_IDX:
                continue
            out[f"{pid:04d}"] = np.array([GAIT_TO_IDX[cls]], dtype=np.int64)
    return out


class LabeledPoseDataset(Dataset):
    """Wrap a :class:`PoseDataset` with per-sample 17-dim labels.

    Samples whose ``subject_id`` is not present in ``labels_map`` are filtered
    out at construction time, so iterating this dataset only yields labeled
    examples. The base dataset's ``__getitem__`` output is forwarded as-is and
    augmented with ``sample["label"]`` (a ``torch.float32`` tensor of shape
    ``(17,)``).

    Args:
        base: a constructed ``PoseDataset`` (or compatible). It must expose
            a ``samples`` list of dicts containing ``subject_id``.
        labels_map: output of :func:`load_left_labels`.
    """

    def __init__(self, base: Dataset, labels_map: dict[str, np.ndarray]) -> None:
        super().__init__()
        if not hasattr(base, "samples"):
            raise TypeError(
                "base dataset must expose a `.samples` list (PoseDataset does)"
            )
        self.base = base
        self.labels_map = labels_map

        kept: list[int] = []
        skipped_subjects: set[str] = set()
        for i, meta in enumerate(base.samples):
            sid = meta.get("subject_id")
            if sid in labels_map:
                kept.append(i)
            else:
                skipped_subjects.add(str(sid))
        if not kept:
            raise RuntimeError(
                "No overlap between dataset subject_ids and labels_map keys. "
                f"First few labelled subjects: {list(labels_map)[:5]}; "
                f"first few dataset subjects: "
                f"{[m.get('subject_id') for m in base.samples[:5]]}"
            )
        if skipped_subjects:
            print(
                f"[LabeledPoseDataset] dropped {len(base.samples) - len(kept)} "
                f"unlabeled clips across {len(skipped_subjects)} subject(s) "
                f"(e.g. {sorted(skipped_subjects)[:5]})"
            )
        self.indices: list[int] = kept

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        base_idx = self.indices[index]
        sample = self.base[base_idx]
        sid = sample["subject_id"]
        sample["label"] = torch.from_numpy(self.labels_map[sid].copy())
        return sample

    @property
    def subject_ids(self) -> list[str]:
        """Subject id (string) per kept sample, in the same order as indices."""
        return [self.base.samples[i]["subject_id"] for i in self.indices]


__all__ = [
    "NUM_CLASSES",
    "ITEM_INDICES",
    "LABEL_SIDES",
    "GAIT_CLASSES",
    "NUM_GAIT_CLASSES",
    "GAIT_TO_IDX",
    "IDX_TO_GAIT",
    "ITEM_TO_PREF_VIEWS",
    "SIDE_PREF_ITEMS",
    "FB_PREF_ITEMS",
    "SIDE_VIEWS",
    "FB_VIEWS",
    "preferred_views_for_item",
    "load_left_labels",
    "load_csv_left_labels",
    "load_gait_labels_json",
    "load_gait_labels_csv",
    "LabeledPoseDataset",
]
