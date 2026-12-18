"""Image loading, bit-depth normalization, and encoding helpers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


def _normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Normalize integer (e.g. 16-bit TIFF) or float images cleanly to uint8."""
    if arr.dtype == np.uint8:
        return arr
    arr_f = arr.astype(np.float64)
    lo = float(np.percentile(arr_f, 0.1))
    hi = float(np.percentile(arr_f, 99.9))
    if hi <= lo:
        hi = float(arr_f.max())
        lo = float(arr_f.min())
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = np.clip((arr_f - lo) / (hi - lo) * 255.0, 0, 255)
    return scaled.astype(np.uint8)


def load_image_from_bytes(data: bytes) -> np.ndarray:
    """Decode image bytes (JPG/PNG/TIFF including 16-bit) into an RGB uint8 array."""
    buf = np.frombuffer(data, dtype=np.uint8)
    decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        # Fallback to Pillow for exotic TIFF compressions
        with Image.open(io.BytesIO(data)) as pil_img:
            rgb = pil_img.convert("RGB")
            return np.array(rgb, dtype=np.uint8)

    decoded = _normalize_to_uint8(decoded)

    if decoded.ndim == 2:
        return cv2.cvtColor(decoded, cv2.COLOR_GRAY2RGB)
    if decoded.shape[2] == 4:
        return cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def load_image_from_path(path: str | Path) -> np.ndarray:
    """Read an image file from disk into an RGB uint8 array."""
    data = Path(path).read_bytes()
    return load_image_from_bytes(data)


def resize_for_display(
    img_rgb: np.ndarray, max_width: int = 720
) -> Tuple[np.ndarray, float]:
    """Resize image proportionally so width <= max_width, returning (resized, scale)."""
    h, w = img_rgb.shape[:2]
    if w <= max_width:
        return img_rgb, 1.0
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img_rgb, (max_width, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def encode_png_bytes(img_rgb: np.ndarray) -> bytes:
    """Encode an RGB uint8 image into PNG bytes."""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Failed to encode image as PNG.")
    return buf.tobytes()
