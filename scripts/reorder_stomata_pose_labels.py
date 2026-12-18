"""Normalize YOLOv8-pose 4-keypoint stomata labels into a canonical order.

Usage:
    python scripts/reorder_stomata_pose_labels.py /path/to/roboflow_yolov8_dataset

For each annotation line (`cls cx cy w h x1 y1 [v1] ... x4 y4 [v4]`):
1. Pair (P1, P2) as Axis A and (P3, P4) as Axis B.
2. Put the LONGER axis first (slots 0, 1) and SHORTER axis second (slots 2, 3).
3. Canonicalize direction inside each axis so the pose head never sees flipped targets:
   - Long axis (slots 0, 1): smaller x first (if |dx| < 1e-4, smaller y first).
   - Short axis (slots 2, 3): smaller y first (if |dy| < 1e-4, smaller x first).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List, Sequence, Tuple


def _dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def _canonical_long_pair(
    a: Tuple[float, float, float], b: Tuple[float, float, float]
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    if abs(a[0] - b[0]) > 1e-4:
        return (a, b) if a[0] <= b[0] else (b, a)
    return (a, b) if a[1] <= b[1] else (b, a)


def _canonical_short_pair(
    a: Tuple[float, float, float], b: Tuple[float, float, float]
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    if abs(a[1] - b[1]) > 1e-4:
        return (a, b) if a[1] <= b[1] else (b, a)
    return (a, b) if a[0] <= b[0] else (b, a)


def reorder_pose_line(line: str) -> str:
    """Reorder one YOLOv8-pose label line into canonical (Long L1,L2; Short W1,W2) order."""
    parts = line.strip().split()
    if not parts:
        return ""
    if len(parts) not in (13, 17):
        raise ValueError(
            f"Expected 13 tokens (2D kpts) or 17 tokens (visible kpts), got {len(parts)}: {line!r}"
        )

    has_vis = len(parts) == 17
    step = 3 if has_vis else 2
    prefix = parts[:5]
    kpt_tokens = parts[5:]

    kpts: List[Tuple[float, float, float]] = []
    for i in range(4):
        base = i * step
        x = float(kpt_tokens[base])
        y = float(kpt_tokens[base + 1])
        v = float(kpt_tokens[base + 2]) if has_vis else 2.0
        kpts.append((x, y, v))

    pair_a = (kpts[0], kpts[1])
    pair_b = (kpts[2], kpts[3])
    len_a = _dist((pair_a[0][0], pair_a[0][1]), (pair_a[1][0], pair_a[1][1]))
    len_b = _dist((pair_b[0][0], pair_b[0][1]), (pair_b[1][0], pair_b[1][1]))

    if len_a >= len_b:
        long_pair, short_pair = pair_a, pair_b
    else:
        long_pair, short_pair = pair_b, pair_a

    l1, l2 = _canonical_long_pair(*long_pair)
    w1, w2 = _canonical_short_pair(*short_pair)

    out_kpts: List[str] = []
    for x, y, v in (l1, l2, w1, w2):
        out_kpts.append(f"{x:.6f}")
        out_kpts.append(f"{y:.6f}")
        if has_vis:
            v_str = str(int(v)) if float(v).is_integer() else f"{v:g}"
            out_kpts.append(v_str)

    return " ".join(prefix + out_kpts)


def process_dataset_dir(dataset_dir: Path) -> Tuple[int, int]:
    """Recursively normalize all YOLO `.txt` label files under `dataset_dir`."""
    label_files = [
        p
        for p in sorted(dataset_dir.rglob("*.txt"))
        if p.parent.name == "labels" and p.name != "classes.txt"
    ]
    if not label_files:
        label_files = [
            p
            for p in sorted(dataset_dir.rglob("*.txt"))
            if p.name not in ("classes.txt", "README.dataset.txt", "README.roboflow.txt")
        ]

    files_updated = 0
    lines_updated = 0
    for lf in label_files:
        raw_lines = [ln for ln in lf.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not raw_lines:
            continue
        new_lines = [reorder_pose_line(ln) for ln in raw_lines]
        lf.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        files_updated += 1
        lines_updated += len(new_lines)

    return files_updated, lines_updated


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Canonicalize 4-keypoint stomata YOLOv8-pose labels.")
    parser.add_argument("dataset_dir", type=Path, help="Path to unzipped Roboflow YOLOv8 dataset folder")
    args = parser.parse_args(argv)
    if not args.dataset_dir.exists():
        raise FileNotFoundError(f"找不到資料夾：{args.dataset_dir}")
    n_files, n_lines = process_dataset_dir(args.dataset_dir)
    print(f"已完成點序正規化：共處理 {n_files} 個標註檔、{n_lines} 顆氣孔。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
