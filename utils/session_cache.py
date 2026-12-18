"""Local disk auto-backup for accumulated session records against accidental page refresh."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

CACHE_DIR = Path(".cache/session_records")
META_FILE = CACHE_DIR / "records.json"


def has_cached_records() -> bool:
    """Return True if a non-empty cached session exists on disk."""
    if not META_FILE.exists():
        return False
    try:
        data = json.loads(META_FILE.read_text(encoding="utf-8"))
        return sum(len(v) for v in data.get("records_by_task", {}).values()) > 0
    except Exception:
        return False


def cached_record_count() -> int:
    """Return number of records currently stored in the local cache."""
    if not META_FILE.exists():
        return 0
    try:
        data = json.loads(META_FILE.read_text(encoding="utf-8"))
        return sum(len(v) for v in data.get("records_by_task", {}).values())
    except Exception:
        return 0


def save_records_cache(
    records_by_task: Dict[str, List[Dict]],
    gallery_by_task: Dict[str, List[Tuple[str, bytes]]],
) -> None:
    """Persist accumulated records and annotated PNGs to `.cache/session_records`."""
    total = sum(len(v) for v in records_by_task.values())
    if total == 0:
        clear_records_cache()
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    img_root = CACHE_DIR / "images"
    if img_root.exists():
        shutil.rmtree(img_root)
    img_root.mkdir(parents=True, exist_ok=True)

    gallery_meta: Dict[str, List[str]] = {}
    for task_key, items in gallery_by_task.items():
        task_dir = img_root / task_key
        task_dir.mkdir(parents=True, exist_ok=True)
        names: List[str] = []
        for idx, (fname, png_bytes) in enumerate(items):
            safe_name = f"{idx:04d}__{Path(fname).name}"
            (task_dir / safe_name).write_bytes(png_bytes)
            names.append(fname)
        gallery_meta[task_key] = names

    payload = {
        "records_by_task": records_by_task,
        "gallery_meta": gallery_meta,
    }
    META_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_records_cache() -> Tuple[Dict[str, List[Dict]], Dict[str, List[Tuple[str, bytes]]]]:
    """Restore cached records and annotated PNG bytes from disk."""
    if not META_FILE.exists():
        return {}, {}
    data = json.loads(META_FILE.read_text(encoding="utf-8"))
    records_by_task: Dict[str, List[Dict]] = data.get("records_by_task", {})
    gallery_meta: Dict[str, List[str]] = data.get("gallery_meta", {})
    gallery_by_task: Dict[str, List[Tuple[str, bytes]]] = {}

    img_root = CACHE_DIR / "images"
    for task_key, names in gallery_meta.items():
        task_dir = img_root / task_key
        items: List[Tuple[str, bytes]] = []
        for idx, orig_fname in enumerate(names):
            disk_path = task_dir / f"{idx:04d}__{Path(orig_fname).name}"
            if disk_path.exists():
                items.append((orig_fname, disk_path.read_bytes()))
        gallery_by_task[task_key] = items

    return records_by_task, gallery_by_task


def clear_records_cache() -> None:
    """Remove cached session records directory."""
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
