"""Task 3: Mycelial Growth Rate Assay (Clean-Agar Reference + LAB/Filament Enhancement)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from modules.calibration import ScaleCalibration, build_dish_inner_mask


@dataclass
class MyceliumResult:
    mask: np.ndarray
    contour: Optional[np.ndarray]
    eq_circle: Optional[Tuple[int, int, int]]
    roi_rect: Tuple[int, int, int, int]
    area_px: float
    eq_diameter_px: float
    dish_circle: Optional[Tuple[int, int, int]] = None
    area_mm2: Optional[float] = None
    eq_diameter_mm: Optional[float] = None
    inhibition_rate_pct: Optional[float] = None
    control_diameter_mm: Optional[float] = None

    def to_record(self, sample_name: str) -> Dict:
        return {
            "樣本名稱": sample_name,
            "分析項目": "菌絲生長測量",
            "菌絲面積 (px²)": round(self.area_px, 1),
            "等效直徑 (px)": round(self.eq_diameter_px, 2),
            "菌絲面積 (mm²)": round(self.area_mm2, 2) if self.area_mm2 is not None else None,
            "等效直徑 (mm)": round(self.eq_diameter_mm, 2) if self.eq_diameter_mm is not None else None,
            "對照組直徑 (mm)": round(self.control_diameter_mm, 2) if self.control_diameter_mm is not None else None,
            "抑菌率 (%)": round(self.inhibition_rate_pct, 2) if self.inhibition_rate_pct is not None else None,
        }


def _apply_rim_radial_gap_guard(
    fg: np.ndarray,
    dcx: float,
    dcy: float,
    w_dr: float,
    margin_ratio: float = 0.83,
) -> np.ndarray:
    """Suppress outer-rim glare crescents separated from the radial colony by clean agar."""
    wh, ww = fg.shape[:2]
    n_theta = 360
    n_r = max(20, int(round(w_dr * margin_ratio)))
    polar = cv2.warpPolar(fg, (n_r, n_theta), (float(dcx), float(dcy)), float(w_dr * margin_ratio), cv2.WARP_POLAR_LINEAR)
    polar_tol = cv2.dilate(polar, np.ones((5, 3), np.uint8))

    r_start = int(round(n_r * (0.40 / margin_ratio)))
    r_rim_min = int(round(n_r * (0.70 / margin_ratio)))
    min_gap = max(8, int(round(w_dr * 0.10)))
    reach_r = np.full(n_theta, n_r, dtype=np.int32)
    scan_end = min(n_r, r_rim_min + min_gap)
    for th in range(n_theta):
        row = polar_tol[th] > 0
        zero_run = 0
        for ri in range(r_start, scan_end):
            if not row[ri]:
                zero_run += 1
                if zero_run >= min_gap:
                    reach_r[th] = ri - zero_run + 4
                    break
            else:
                zero_run = 0

    yy, xx = np.ogrid[:wh, :ww]
    r_px = np.hypot(xx - dcx, yy - dcy)
    th_idx = (np.floor(np.degrees(np.arctan2(yy - dcy, xx - dcx)) % 360.0).astype(np.int32)) % n_theta
    out = fg.copy()
    out[r_px > reach_r[th_idx]] = 0
    return out


def analyze_mycelium(
    img_rgb: np.ndarray,
    calibration: Optional[ScaleCalibration] = None,
    roi_rect: Optional[Tuple[int, int, int, int]] = None,
    sensitivity: float = 0.55,
    control_diameter_mm: Optional[float] = None,
    plug_diameter_mm: float = 0.0,
    keep_largest_only: bool = True,
) -> MyceliumResult:
    """
    Segment fungal mycelium (including faint feathery/translucent hyphae) via clean-agar
    CIELAB contrast + morphological filament Top-Hat + network gap bridging.

    Calculates area A, equivalent diameter D_eq = 2*sqrt(A/pi), and Inhibition Rate (%).
    """
    h, w = img_rgb.shape[:2]
    dish_circle = calibration.dish_circle if calibration is not None else None

    if dish_circle is not None:
        inner_mask = build_dish_inner_mask((h, w), dish_circle, margin_ratio=0.83)
        dcx, dcy, dr = dish_circle
        r_in = max(10, int(round(dr * 0.83)))
        default_rect = (
            max(1, dcx - r_in),
            max(1, dcy - r_in),
            min(w - 2, 2 * r_in),
            min(h - 2, 2 * r_in),
        )
    else:
        inner_mask = np.full((h, w), 255, dtype=np.uint8)
        pad_x = max(4, int(round(w * 0.06)))
        pad_y = max(4, int(round(h * 0.06)))
        default_rect = (pad_x, pad_y, max(10, w - 2 * pad_x), max(10, h - 2 * pad_y))
        dcx, dcy = w // 2, h // 2
        dr = int(round(min(w, h) * 0.44))

    rect = roi_rect if roi_rect is not None else default_rect
    rx, ry, rw, rh = rect
    rx = max(1, min(rx, w - 10))
    ry = max(1, min(ry, h - 10))
    rw = max(8, min(rw, w - rx - 1))
    rh = max(8, min(rh, h - ry - 1))
    rect = (rx, ry, rw, rh)

    # Work at <= 720px max dim for resolution-normalized kernels and fast processing
    max_dim = max(h, w)
    work_scale = min(1.0, 720.0 / float(max_dim))
    if work_scale < 1.0:
        ww = max(32, int(round(w * work_scale)))
        wh = max(32, int(round(h * work_scale)))
        work_rgb = cv2.resize(img_rgb, (ww, wh), interpolation=cv2.INTER_AREA)
        work_inner = cv2.resize(inner_mask, (ww, wh), interpolation=cv2.INTER_NEAREST)
        w_dcx = dcx * work_scale
        w_dcy = dcy * work_scale
        w_dr = max(16.0, dr * work_scale)
        wrx = max(0, int(round(rx * work_scale)))
        wry = max(0, int(round(ry * work_scale)))
        wrw = max(8, int(round(rw * work_scale)))
        wrh = max(8, int(round(rh * work_scale)))
    else:
        ww, wh = w, h
        work_rgb = img_rgb
        work_inner = inner_mask
        w_dcx, w_dcy, w_dr = float(dcx), float(dcy), float(dr)
        wrx, wry, wrw, wrh = rect

    roi_mask = np.zeros((wh, ww), dtype=np.uint8)
    roi_mask[wry : wry + wrh, wrx : wrx + wrw] = 255
    valid_roi = (roi_mask > 0) & (work_inner > 0)

    gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Estimate clean-agar reference from lowest-texture pockets in the outer half of the dish
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.GaussianBlur(np.hypot(gx, gy), (9, 9), 2.5)

    yy, xx = np.ogrid[:wh, :ww]
    dist_c = np.hypot(xx - w_dcx, yy - w_dcy)
    outer_zone = valid_roi & (dist_c >= w_dr * 0.55)
    if np.count_nonzero(outer_zone) < 50:
        outer_zone = valid_roi

    grad_thresh = float(np.percentile(grad_mag[outer_zone], 20))
    smooth_agar = outer_zone & (grad_mag <= grad_thresh)
    if np.count_nonzero(smooth_agar) < 25:
        smooth_agar = outer_zone

    agar_lab = np.median(lab[smooth_agar], axis=0)
    delta_e = np.linalg.norm(lab - agar_lab, axis=2)

    # Morphological filament enhancement captures translucent branching hyphae;
    # gate black-hat to pixels actually darker than agar so clean-agar pockets aren't filled.
    k_fil = max(11, int(round(w_dr * 0.09)) | 1)
    se_fil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_fil, k_fil))
    w_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, se_fil)
    b_hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se_fil)
    dark_mask = (lab[:, :, 0] < agar_lab[0] - 8.0).astype(np.float32)
    filament = np.maximum(w_hat, b_hat * dark_mask)

    combined = delta_e + 0.8 * filament
    clean_vals = combined[smooth_agar]
    med = float(np.median(clean_vals))
    mad = max(2.0, 1.4826 * float(np.median(np.abs(clean_vals - med))))

    sens_clipped = float(np.clip(sensitivity, 0.0, 1.0))
    # Smoothly span dense core (0.0 -> ~16.1*MAD) to faintest hyphae (1.0 -> 2.6*MAD)
    # without dipping into the clean-agar noise floor.
    k_sigma = 2.6 + 13.5 * ((1.0 - sens_clipped) ** 1.6)
    thresh = med + k_sigma * mad

    work_fg = ((combined > thresh) & valid_roi).astype(np.uint8) * 255

    # Mildly bridge narrow gaps within lacy/feathery hyphal networks without flooding empty bays
    k_bridge = max(5, int(round(w_dr * 0.022)) | 1)
    se_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bridge, k_bridge))
    work_fg = cv2.morphologyEx(work_fg, cv2.MORPH_CLOSE, se_bridge, iterations=1)

    # Open before component linking so thin rim-glare bridges detach from the colony
    k_clean = max(5, int(round(w_dr * 0.018)) | 1)
    se_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_clean, k_clean))
    work_fg = cv2.morphologyEx(work_fg, cv2.MORPH_OPEN, se_clean, iterations=1)

    if dish_circle is not None:
        work_fg = _apply_rim_radial_gap_guard(work_fg, w_dcx, w_dcy, w_dr, margin_ratio=0.83)

    # Keep central colony + connected lobes while discarding isolated edge specks
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(work_fg)
    dish_area = math.pi * (w_dr**2)
    center_r = max(10.0, w_dr * 0.25)
    center_labels = set(np.unique(labels[(dist_c <= center_r) & (labels > 0)]))
    filtered = np.zeros((wh, ww), dtype=np.uint8)
    for lbl in range(1, num_lbl):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if lbl in center_labels or area >= dish_area * 0.015:
            filtered[labels == lbl] = 255

    filtered[~valid_roi] = 0

    if work_scale < 1.0:
        fg_mask = cv2.resize(filtered, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        fg_mask = filtered

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if keep_largest_only and contours:
        largest = max(contours, key=cv2.contourArea)
        clean_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(clean_mask, [largest], -1, 255, -1)
        fg_mask = clean_mask
        main_contour = largest
        area_px = float(cv2.contourArea(largest))
    elif contours:
        main_contour = max(contours, key=cv2.contourArea)
        area_px = float(np.count_nonzero(fg_mask))
    else:
        main_contour = None
        area_px = 0.0

    eq_diameter_px = 2.0 * math.sqrt(area_px / math.pi) if area_px > 0 else 0.0

    eq_circle = None
    if main_contour is not None and eq_diameter_px > 0:
        m = cv2.moments(main_contour)
        if m["m00"] > 0:
            ecx = int(round(m["m10"] / m["m00"]))
            ecy = int(round(m["m01"] / m["m00"]))
        else:
            ecx, ecy = rx + rw // 2, ry + rh // 2
        eq_circle = (ecx, ecy, int(round(eq_diameter_px / 2.0)))

    res = MyceliumResult(
        mask=fg_mask,
        contour=main_contour,
        eq_circle=eq_circle,
        roi_rect=rect,
        area_px=area_px,
        eq_diameter_px=eq_diameter_px,
        dish_circle=dish_circle,
        control_diameter_mm=control_diameter_mm if control_diameter_mm and control_diameter_mm > 0 else None,
    )

    if calibration is not None and calibration.is_calibrated:
        res.area_mm2 = calibration.px2_to_area(area_px)
        res.eq_diameter_mm = calibration.px_to_length(eq_diameter_px)
        if control_diameter_mm is not None and control_diameter_mm > 0 and res.eq_diameter_mm is not None:
            d_ctrl = float(control_diameter_mm) - float(plug_diameter_mm)
            d_treat = max(0.0, float(res.eq_diameter_mm) - float(plug_diameter_mm))
            if d_ctrl > 0:
                res.inhibition_rate_pct = ((d_ctrl - d_treat) / d_ctrl) * 100.0

    return res
