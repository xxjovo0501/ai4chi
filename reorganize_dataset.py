"""Reorganize the pose dataset by camera view.

Moves every clip folder under ``dataset/{subject}/`` into
``dataset_by_view/{view}/{subject}/`` so that the four viewpoints
(left / right / forward / backward) live in their own top-level folders.

Usage:
    python reorganize_dataset.py
    python reorganize_dataset.py --src dataset --dst dataset_by_view
    python reorganize_dataset.py --copy           # copy instead of move
    python reorganize_dataset.py --dry-run        # only print actions
"""

from __future__ import annotations

import argparse
import re
import shutil
from collections import Counter
from pathlib import Path

VIEWS = ("left", "right", "forward", "backward")

CLIP_PATTERN = re.compile(
    r"^(?P<subject>\d{4})-(?P<clip>\d{4})_(?P<view>left|right|forward|backward)"
    r"_(?P<start>\d+)-(?P<end>\d+)_filtered_pose$"
)


def parse_clip_name(name: str) -> dict | None:
    """Return parsed components of a clip-folder name, or ``None`` if it does not match."""
    m = CLIP_PATTERN.match(name)
    return m.groupdict() if m else None


def iter_clip_dirs(src: Path):
    """Yield every clip directory under ``src`` (``src/{subject}/{clip}``)."""
    for subject_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        for clip_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
            yield clip_dir


def reorganize(src: Path, dst: Path, copy: bool = False, dry_run: bool = False) -> Counter:
    """Reorganize clips from ``src`` into ``dst`` grouped by view, then by subject."""
    if not src.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src}")

    counts: Counter = Counter()
    skipped: list[Path] = []

    for clip_dir in iter_clip_dirs(src):
        info = parse_clip_name(clip_dir.name)
        if info is None:
            skipped.append(clip_dir)
            continue

        view = info["view"]
        subject = info["subject"]
        target_parent = dst / view / subject
        target = target_parent / clip_dir.name

        if target.exists():
            print(f"[skip] target already exists: {target}")
            counts[f"{view}_skipped"] += 1
            continue

        action = "copy" if copy else "move"
        print(f"[{action}] {clip_dir} -> {target}")

        if not dry_run:
            target_parent.mkdir(parents=True, exist_ok=True)
            if copy:
                shutil.copytree(clip_dir, target)
            else:
                shutil.move(str(clip_dir), str(target))

        counts[view] += 1

    print("\n=== Summary ===")
    for view in VIEWS:
        print(f"  {view:<9}: {counts[view]} clips")
    total = sum(counts[v] for v in VIEWS)
    print(f"  total    : {total} clips")
    if skipped:
        print(f"  unparsed : {len(skipped)} folders (names did not match expected pattern)")
        for p in skipped[:10]:
            print(f"    - {p}")

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="dataset", help="Source dataset root (default: dataset)")
    parser.add_argument(
        "--dst",
        default="dataset_by_view",
        help="Destination root (default: dataset_by_view)",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy clips instead of moving them (slower, uses more disk space)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned actions without modifying the filesystem",
    )
    args = parser.parse_args()

    reorganize(
        src=Path(args.src),
        dst=Path(args.dst),
        copy=args.copy,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
