"""Task 5: Fluorescence Microscopy Callose Foci Counter.

Combines White Top-Hat morphological filtering, Laplacian-of-Gaussian (LoG)
blob detection, and local aspect-ratio filtering to eliminate elongated
vascular/vein autofluorescence while preserving circular Callose deposits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from skimage.feature import blob_log

from modules.calibration import ScaleCalibration


@dataclass
class CalloseResult:
    count: int
    blobs: List[Tuple[float, float, float]]  # (y, x, radius_px)
    rejected_vein_count: int
    tophat_map: np.ndarray
    mean_diameter_px: float
    fov_area_px2: float
    mean_diameter_um: Optional[float] = None
    fov_area_mm2: Optional[float] = None
    density_per_mm2: Optional[float] = None

    def to_record(self, sample_name: str) -> Dict:
        return {
            "樣本名稱": sample_name,
            "分析項目": "Callose 螢光點計數",
            "Callose 斑點數": self.count,
            "濾除葉脈/條狀雜訊數": self.rejected_vein_count,
            "平均斑點直徑 (px)": round(self.mean_diameter_px, 2),
            "平均斑點直徑 (μm)": round(self.mean_diameter_um, 2) if self.mean_diameter_um is not None else None,
            "視野面積 (mm²)": round(self.fov_area_mm2, 4) if self.fov_area_mm2 is not None else None,
            "斑點密度 (foci/mm²)": (
                round(self.density_per_mm2, 1) if self.density_per_mm2 is not None else None
            ),
        }


def _extract_channel(img_rgb: np.ndarray, channel: str = "green") -> np.ndarray:
    if channel == "green":
        return img_rgb[:, :, 1]
    if channel == "max":
        return np.max(img_rgb, axis=2)
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)


def _component_vein_flags(
    binary_map: np.ndarray,
    max_aspect_ratio: float,
    max_spot_area_px: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Label binary components and flag elongated or oversized vascular structures."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_map)
    is_vein = np.zeros(num_labels, dtype=bool)
    for lbl in range(1, num_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area > max_spot_area_px:
            is_vein[lbl] = True
            continue
        if area < 6:
            continue
        x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        sub = labels[y0 : y0 + bh, x0 : x0 + bw]
        ys, xs = np.where(sub == lbl)
        coords = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        coords -= np.mean(coords, axis=0)
        cov = np.cov(coords, rowvar=False)
        eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.25)
        aspect = math.sqrt(float(eigvals[1])) / math.sqrt(float(eigvals[0]))
        if aspect > max_aspect_ratio:
            is_vein[lbl] = True
    return labels, is_vein


def analyze_callose(
    img_rgb: np.ndarray,
    calibration: Optional[ScaleCalibration] = None,
    channel: str = "green",
    tophat_radius: int = 9,
    min_sigma: float = 1.5,
    max_sigma: float = 6.0,
    log_threshold: float = 0.06,
    max_aspect_ratio: float = 2.4,
) -> CalloseResult:
    """
    Detect and count bright circular Callose deposits while rejecting vein autofluorescence.
    """
    h, w = img_rgb.shape[:2]
    raw = _extract_channel(img_rgb, channel=channel)

    # Light Gaussian smooth suppresses single-pixel sensor shot noise
    smooth = cv2.GaussianBlur(raw, (3, 3), 0.7)

    # White Top-Hat subtracts broad background glow and wide vascular bases
    k_size = max(3, int(tophat_radius) * 2 + 1)
    selem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    tophat = cv2.morphologyEx(smooth, cv2.MORPH_TOPHAT, selem)

    max_val = float(np.max(tophat))
    if max_val <= 1e-6:
        return CalloseResult(
            count=0,
            blobs=[],
            rejected_vein_count=0,
            tophat_map=tophat,
            mean_diameter_px=0.0,
            fov_area_px2=float(h * w),
        )

    norm = tophat.astype(np.float64) / 255.0

    # LoG blob detection
    raw_blobs = blob_log(
        norm,
        min_sigma=float(min_sigma),
        max_sigma=float(max(min_sigma + 0.5, max_sigma)),
        num_sigma=6,
        threshold=float(log_threshold),
        overlap=0.5,
    )

    # Build binary mask of bright Top-Hat structures for full-component vein filtering
    bw_thresh = max(10, int(round(max(float(np.percentile(tophat, 95)), max_val * 0.22))))
    _, binary = cv2.threshold(tophat, bw_thresh, 255, cv2.THRESH_BINARY)
    max_spot_area = math.pi * ((float(max_sigma) * math.sqrt(2.0) * 2.2) ** 2)
    labels, is_vein = _component_vein_flags(binary, float(max_aspect_ratio), max_spot_area)

    accepted: List[Tuple[float, float, float]] = []
    rejected = 0

    for y, x, sigma in raw_blobs:
        r_px = float(sigma * math.sqrt(2.0))
        cx = max(0, min(w - 1, int(round(x))))
        cy = max(0, min(h - 1, int(round(y))))
        lbl = int(labels[cy, cx])
        if lbl == 0:
            sub = labels[max(0, cy - 1) : min(h, cy + 2), max(0, cx - 1) : min(w, cx + 2)]
            nz = sub[sub > 0]
            if nz.size > 0:
                lbl = int(nz[0])
        if lbl > 0 and is_vein[lbl]:
            rejected += 1
            continue
        accepted.append((float(y), float(x), r_px))

    mean_diam_px = float(np.mean([2.0 * b[2] for b in accepted])) if accepted else 0.0
    fov_px2 = float(h * w)

    res = CalloseResult(
        count=len(accepted),
        blobs=accepted,
        rejected_vein_count=rejected,
        tophat_map=tophat,
        mean_diameter_px=mean_diam_px,
        fov_area_px2=fov_px2,
    )

    if calibration is not None and calibration.is_calibrated:
        if calibration.unit == "μm":
            res.mean_diameter_um = calibration.px_to_length(mean_diam_px)
            fov_um2 = calibration.px2_to_area(fov_px2)
            if fov_um2 and fov_um2 > 0:
                res.fov_area_mm2 = fov_um2 / 1_000_000.0
        else:
            # calibration.unit == "mm"
            diam_mm = calibration.px_to_length(mean_diam_px)
            res.mean_diameter_um = diam_mm * 1000.0 if diam_mm is not None else None
            res.fov_area_mm2 = calibration.px2_to_area(fov_px2)

        if res.fov_area_mm2 and res.fov_area_mm2 > 0:
            res.density_per_mm2 = len(accepted) / res.fov_area_mm2

    return res
