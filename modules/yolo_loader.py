"""Cached Ultralytics YOLO model loader for PlantPatho-Vision."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional


@lru_cache(maxsize=8)
def load_yolo_model(weight_path: str):
    """Load and cache an Ultralytics YOLO model from disk."""
    path = Path(weight_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到模型權重檔：{path}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("尚未安裝 ultralytics，請執行 `pip install -r requirements-dl.txt`。") from exc
    return YOLO(str(path))


def find_class_id(names: Dict[int, str], target: str, fallback: Optional[int] = None) -> Optional[int]:
    """Find class ID matching target name (case-insensitive)."""
    t = target.strip().lower()
    for cid, cname in names.items():
        if str(cname).strip().lower() == t:
            return int(cid)
    return fallback
