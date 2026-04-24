"""PyTorch Dataset for the Ai4child multi-view pose annotations.

Expected directory layout (produced by ``reorganize_dataset.py``):

    dataset_by_view/
        left/
            {subject}/
                {subject}-{clip}_left_{start}-{end}_filtered_pose/
                    frame_00000000.json
                    ...
        right/   ...
        forward/ ...
        backward/...

Each frame JSON has the schema:
    {
        "instance_info": [
            {
                "keypoints":        [[x, y], ...]    # length = num_keypoints (133 for COCO-WholeBody)
                "keypoint_scores":  [s, ...]
                "obj_id":           int,
                "gt_bbox_xywh_px":  [x, y, w, h]
            },
            ...
        ],
        "video_info": {"video_name", "width", "height", "fps", "total_frames"},
        "frame_index": int
    }
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

VIEWS: tuple[str, ...] = ("left", "right", "forward", "backward")
VIEW_TO_LABEL: dict[str, int] = {v: i for i, v in enumerate(VIEWS)}
LABEL_TO_VIEW: dict[int, str] = {i: v for v, i in VIEW_TO_LABEL.items()}

CLIP_PATTERN = re.compile(
    r"^(?P<subject>\d{4})-(?P<clip>\d{4})_(?P<view>left|right|forward|backward)"
    r"_(?P<start>\d+)-(?P<end>\d+)_filtered_pose$"
)


def _parse_clip_name(name: str) -> dict[str, str] | None:
    m = CLIP_PATTERN.match(name)
    return m.groupdict() if m else None


def _list_frame_files(clip_dir: Path) -> list[Path]:
    """Return the sorted list of ``frame_*.json`` files inside a clip directory."""
    return sorted(clip_dir.glob("frame_*.json"))


def _sample_indices(num_frames: int, sequence_length: int | None) -> list[int]:
    """Pick frame indices for a clip.

    - ``sequence_length is None``  -> use all frames in order
    - ``num_frames >= sequence_length`` -> evenly spaced indices
    - ``num_frames <  sequence_length`` -> evenly spaced with repetition (pad by reuse)
    """
    if sequence_length is None or num_frames == sequence_length:
        return list(range(num_frames))
    if num_frames == 0:
        return []
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive or None")
    return np.linspace(0, num_frames - 1, sequence_length).round().astype(int).tolist()


def _load_frame(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class PoseDataset(Dataset):
    """Loads pose-annotation clips as fixed-length tensor sequences.

    Args:
        root_dir: Either ``dataset_by_view`` (multi-view) or ``dataset_by_view/<view>``
            (single-view). The class auto-detects which case it is.
        views: Optional list of views to keep (e.g. ``["left", "right"]``). When
            ``root_dir`` points at a single view, this argument is ignored.
        sequence_length: Number of frames per sample. ``None`` keeps every frame
            (note: ``__getitem__`` then returns variable-length tensors and is no
            longer compatible with the default ``DataLoader`` collate function).
        instance_index: Which person inside ``instance_info`` to return. Defaults
            to 0 (the first / typically only person in the clip).
        bbox_fallback: How to fill ``bbox`` when a frame has no ``gt_bbox_xywh_px``
            field. ``"zeros"`` (default) returns a zero box; ``"keypoints"``
            derives a tight xywh box from valid keypoints (those with score > 0).
        transform: Optional callable applied to the sample dict before returning.

    Returns from ``__getitem__``:
        Dict with keys:
            ``keypoints``  Tensor (T, K, 2) float32 -- pixel coordinates
            ``scores``     Tensor (T, K)    float32 -- keypoint confidences
            ``bbox``       Tensor (T, 4)    float32 -- ground-truth xywh bbox per frame
            ``valid``      Tensor (T,)      bool    -- True where the chosen instance exists
            ``view``       Tensor ()        long    -- view label in [0, 4)
            ``view_name``  str
            ``subject_id`` str
            ``clip_name``  str
            ``frame_indices`` Tensor (T,)   long    -- indices of sampled frames inside the clip
    """

    def __init__(
        self,
        root_dir: str | Path,
        views: Sequence[str] | None = None,
        sequence_length: int | None = 32,
        instance_index: int = 0,
        bbox_fallback: str = "zeros",
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        if bbox_fallback not in {"zeros", "keypoints"}:
            raise ValueError("bbox_fallback must be 'zeros' or 'keypoints'")
        self.root_dir = Path(root_dir)
        self.sequence_length = sequence_length
        self.instance_index = instance_index
        self.bbox_fallback = bbox_fallback
        self.transform = transform

        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"root_dir not found: {self.root_dir}")

        view_roots = self._resolve_view_roots(views)
        self.samples: list[dict[str, Any]] = []
        for view, view_root in view_roots:
            for clip_dir in self._iter_view_clips(view_root):
                info = _parse_clip_name(clip_dir.name)
                if info is None:
                    continue
                frame_files = _list_frame_files(clip_dir)
                if not frame_files:
                    continue
                self.samples.append(
                    {
                        "clip_dir": clip_dir,
                        "frame_files": frame_files,
                        "view": view,
                        "subject_id": info["subject"],
                        "clip_name": clip_dir.name,
                    }
                )

        if not self.samples:
            raise RuntimeError(
                f"No clip folders found under {self.root_dir}. "
                "Did you run reorganize_dataset.py?"
            )

    def _resolve_view_roots(
        self, views: Sequence[str] | None
    ) -> list[tuple[str, Path]]:
        """Figure out whether root_dir points at one view or the multi-view root."""
        single_view = self.root_dir.name in VIEWS and not any(
            (self.root_dir / v).is_dir() for v in VIEWS
        )
        if single_view:
            return [(self.root_dir.name, self.root_dir)]

        wanted = list(views) if views else list(VIEWS)
        unknown = [v for v in wanted if v not in VIEWS]
        if unknown:
            raise ValueError(f"Unknown views requested: {unknown}. Allowed: {VIEWS}")

        roots: list[tuple[str, Path]] = []
        for v in wanted:
            view_root = self.root_dir / v
            if view_root.is_dir():
                roots.append((v, view_root))
        if not roots:
            raise FileNotFoundError(
                f"None of the requested views {wanted} exist under {self.root_dir}"
            )
        return roots

    @staticmethod
    def _iter_view_clips(view_root: Path):
        """Yield clip directories under ``{view_root}/{subject}/{clip}``."""
        for subject_dir in sorted(p for p in view_root.iterdir() if p.is_dir()):
            for clip_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
                yield clip_dir

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        meta = self.samples[index]
        frame_files: list[Path] = meta["frame_files"]
        chosen = _sample_indices(len(frame_files), self.sequence_length)

        keypoints_list: list[np.ndarray] = []
        scores_list: list[np.ndarray] = []
        bbox_list: list[np.ndarray] = []
        valid_list: list[bool] = []
        num_keypoints: int | None = None

        for frame_idx in chosen:
            data = _load_frame(frame_files[frame_idx])
            instances = data.get("instance_info", [])
            instance = instances[self.instance_index] if self.instance_index < len(instances) else None

            if instance is None:
                if num_keypoints is None:
                    num_keypoints = self._infer_num_keypoints(frame_files)
                keypoints_list.append(np.zeros((num_keypoints, 2), dtype=np.float32))
                scores_list.append(np.zeros((num_keypoints,), dtype=np.float32))
                bbox_list.append(np.zeros((4,), dtype=np.float32))
                valid_list.append(False)
                continue

            kp = np.asarray(instance["keypoints"], dtype=np.float32)
            sc = np.asarray(instance["keypoint_scores"], dtype=np.float32)
            raw_bb = instance.get("gt_bbox_xywh_px")
            if raw_bb is None:
                bb = self._fallback_bbox(kp, sc)
            else:
                bb = np.asarray(raw_bb, dtype=np.float32)

            if num_keypoints is None:
                num_keypoints = kp.shape[0]

            keypoints_list.append(kp)
            scores_list.append(sc)
            bbox_list.append(bb)
            valid_list.append(True)

        keypoints = torch.from_numpy(np.stack(keypoints_list, axis=0))
        scores = torch.from_numpy(np.stack(scores_list, axis=0))
        bbox = torch.from_numpy(np.stack(bbox_list, axis=0))
        valid = torch.tensor(valid_list, dtype=torch.bool)
        frame_indices = torch.tensor(chosen, dtype=torch.long)

        sample = {
            "keypoints": keypoints,
            "scores": scores,
            "bbox": bbox,
            "valid": valid,
            "view": torch.tensor(VIEW_TO_LABEL[meta["view"]], dtype=torch.long),
            "view_name": meta["view"],
            "subject_id": meta["subject_id"],
            "clip_name": meta["clip_name"],
            "frame_indices": frame_indices,
        }

        if self.transform is not None:
            sample = self.transform(sample)
        return sample

    def _fallback_bbox(self, kp: np.ndarray, sc: np.ndarray) -> np.ndarray:
        """Compute a substitute bbox when ``gt_bbox_xywh_px`` is missing."""
        if self.bbox_fallback == "keypoints" and kp.size > 0:
            mask = sc > 0
            valid_kp = kp[mask] if mask.any() else kp
            x_min, y_min = valid_kp.min(axis=0)
            x_max, y_max = valid_kp.max(axis=0)
            return np.array(
                [x_min, y_min, x_max - x_min, y_max - y_min], dtype=np.float32
            )
        return np.zeros((4,), dtype=np.float32)

    @staticmethod
    def _infer_num_keypoints(frame_files: list[Path]) -> int:
        """Peek a frame in this clip to find the keypoint count for zero-padding."""
        for fp in frame_files:
            data = _load_frame(fp)
            for inst in data.get("instance_info", []):
                kps = inst.get("keypoints")
                if kps:
                    return len(kps)
        return 133


if __name__ == "__main__":
    import argparse

    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser(description="Smoke-test PoseDataset")
    parser.add_argument("--root", default="dataset_by_view")
    parser.add_argument("--view", default=None, help="Optional single view to load")
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    root = Path(args.root)
    if args.view:
        root = root / args.view

    ds = PoseDataset(root_dir=root, sequence_length=args.seq_len)
    print(f"Loaded {len(ds)} clips from {root}")

    sample = ds[0]
    print("Sample keys:", list(sample.keys()))
    print(f"  keypoints: {tuple(sample['keypoints'].shape)} dtype={sample['keypoints'].dtype}")
    print(f"  scores   : {tuple(sample['scores'].shape)}")
    print(f"  bbox     : {tuple(sample['bbox'].shape)}")
    print(f"  view     : {sample['view'].item()} ({sample['view_name']})")
    print(f"  subject  : {sample['subject_id']}, clip: {sample['clip_name']}")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    batch = next(iter(loader))
    print("Batched keypoints shape:", tuple(batch["keypoints"].shape))
