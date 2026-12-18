"""Dual-mode scale calibration: Petri dish auto-detection and 2-point line calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class ScaleCalibration:
    """Physical scale mapping between pixels and real-world units (mm or μm)."""

    mode: str  # "dish_auto", "two_point", "manual", "uncalibrated"
    unit: str  # "mm" or "μm"
    units_per_pixel: Optional[float]
    reference_pixel_length: Optional[float] = None
    reference_real_length: Optional[float] = None
    dish_circle: Optional[Tuple[int, int, int]] = None  # (cx, cy, radius_px)

    @property
    def is_calibrated(self) -> bool:
        return self.units_per_pixel is not None and self.units_per_pixel > 0

    def px_to_length(self, px: float) -> Optional[float]:
        if not self.is_calibrated:
            return None
        return float(px) * float(self.units_per_pixel)

    def px2_to_area(self, px2: float) -> Optional[float]:
        if not self.is_calibrated:
            return None
        factor = float(self.units_per_pixel)
        return float(px2) * (factor * factor)

    def length_to_px(self, real_length: float) -> Optional[float]:
        if not self.is_calibrated:
            return None
        return float(real_length) / float(self.units_per_pixel)


def detect_petri_dish(
    img_rgb: np.ndarray,
    min_radius_ratio: float = 0.28,
    max_radius_ratio: float = 0.495,
) -> Optional[Tuple[int, int, int]]:
    """
    Detect the outer circular Petri dish rim in an RGB image.

    Returns (cx, cy, radius_px) in original image coordinates, or None if not detected.
    """
    h, w = img_rgb.shape[:2]
    min_dim = min(h, w)
    if min_dim < 40:
        return None

    target_max = 720.0
    scale = min(1.0, target_max / float(max(h, w)))
    work = (
        cv2.resize(img_rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else img_rgb
    )

    wh, ww = work.shape[:2]
    w_min_dim = min(wh, ww)
    min_r = max(20, int(w_min_dim * min_radius_ratio))
    max_r = max(min_r + 10, int(w_min_dim * max_radius_ratio))

    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (7, 7), 1.5)

    best_circle = None
    best_score = -1.0
    cx_img, cy_img = ww / 2.0, wh / 2.0

    for param2 in (45, 32, 22):
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=int(w_min_dim * 0.4),
            param1=100,
            param2=param2,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is not None:
            for cx, cy, r in circles[0]:
                dist_center = math.hypot(cx - cx_img, cy - cy_img) / (0.5 * w_min_dim)
                if dist_center > 0.45:
                    continue
                # Prefer larger circles centered in the frame
                score = (r / float(w_min_dim)) - 0.5 * dist_center
                if score > best_score:
                    best_score = score
                    best_circle = (cx, cy, r)
            if best_circle is not None:
                break

    # Fallback: Canny edge + largest nearly-circular contour
    if best_circle is None:
        edges = cv2.Canny(blurred, 40, 120)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < math.pi * (min_r**2) * 0.4:
                continue
            (cx, cy), r = cv2.minEnclosingCircle(cnt)
            if min_r <= r <= max_r:
                dist_center = math.hypot(cx - cx_img, cy - cy_img) / (0.5 * w_min_dim)
                if dist_center <= 0.45:
                    score = (r / float(w_min_dim)) - 0.5 * dist_center
                    if score > best_score:
                        best_score = score
                        best_circle = (cx, cy, r)

    if best_circle is None:
        return None

    cx_orig = int(round(best_circle[0] / scale))
    cy_orig = int(round(best_circle[1] / scale))
    r_orig = int(round(best_circle[2] / scale))
    return (cx_orig, cy_orig, r_orig)


def calibrate_from_dish(
    dish_circle: Tuple[int, int, int],
    dish_diameter_mm: float = 90.0,
) -> ScaleCalibration:
    """Create a ScaleCalibration (mm/px) from a detected/adjusted Petri dish circle."""
    _, _, r_px = dish_circle
    if r_px <= 0 or dish_diameter_mm <= 0:
        raise ValueError("Petri dish radius and diameter must be positive.")
    diameter_px = 2.0 * float(r_px)
    return ScaleCalibration(
        mode="dish_auto",
        unit="mm",
        units_per_pixel=float(dish_diameter_mm) / diameter_px,
        reference_pixel_length=diameter_px,
        reference_real_length=float(dish_diameter_mm),
        dish_circle=dish_circle,
    )


def calibrate_from_two_points(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    real_length: float,
    unit: str = "mm",
) -> ScaleCalibration:
    """Create a ScaleCalibration from two clicked points and a known physical distance."""
    px_dist = math.hypot(float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1]))
    if px_dist <= 0 or real_length <= 0:
        raise ValueError("Pixel distance and real length must be positive.")
    return ScaleCalibration(
        mode="two_point",
        unit=unit,
        units_per_pixel=float(real_length) / px_dist,
        reference_pixel_length=px_dist,
        reference_real_length=float(real_length),
        dish_circle=None,
    )


def build_dish_inner_mask(
    shape: Tuple[int, int],
    dish_circle: Tuple[int, int, int],
    margin_ratio: float = 0.94,
) -> np.ndarray:
    """Return a uint8 binary mask (255 inside dish interior, excluding rim reflections)."""
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy, r = dish_circle
    inner_r = max(5, int(round(r * margin_ratio)))
    cv2.circle(mask, (int(cx), int(cy)), inner_r, 255, -1)
    return mask
