"""Task 2: Inhibition Zone / Halo Meter (Pure OpenCV + Radial Gradient Profiling).

Supports three central inoculation source types:
1. "disc": Filter paper disc (濾紙片) - auto-detect or fixed diameter
2. "well": Agar well / punch hole (培養基打孔) - auto-detect or fixed diameter
3. "colony": Direct bio-control colony (直接點接生防菌) - irregular contour segmentation
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from modules.calibration import ScaleCalibration, build_dish_inner_mask
from modules.yolo_loader import find_class_id, load_yolo_model

WEIGHT_PATH = Path("weights/halo_yolov8n_seg.pt")


def get_yolo_status() -> Dict[str, str]:
    """Check whether the YOLOv8n-seg halo segmentation weight file is installed."""
    exists = WEIGHT_PATH.exists()
    return {
        "task": "抑菌圈測量 (YOLOv8n-seg)",
        "weight_path": str(WEIGHT_PATH),
        "ready": "true" if exists else "false",
        "message": (
            "AI 分割權重檔已就緒，可同時偵測單盤多個抑菌圈。"
            if exists
            else f"尚未偵測到 `{WEIGHT_PATH}`，將使用免訓練純演算法模式。"
        ),
    }


SOURCE_TYPE_LABELS = {
    "disc": "濾紙片 (Filter Paper Disc)",
    "well": "培養基打孔 (Agar Well)",
    "colony": "直接點接生防菌 (Direct Colony)",
}


@dataclass
class HaloResult:
    source_type: str
    center: Tuple[int, int]
    center_circle: Optional[Tuple[int, int, int]]
    center_contour: Optional[np.ndarray]
    outer_polygon: np.ndarray
    auto_center_diameter_px: float
    center_diameter_px: float
    center_area_px: float
    outer_diameter_px: float
    outer_radius_px: float
    outer_area_px: float
    net_inhibition_area_px: float
    halo_width_px: float
    outer_circularity: float
    detected_polarity: str
    dish_circle: Optional[Tuple[int, int, int]] = None
    # Physical metrics (None if uncalibrated)
    center_diameter_mm: Optional[float] = None
    center_area_mm2: Optional[float] = None
    outer_diameter_mm: Optional[float] = None
    outer_radius_mm: Optional[float] = None
    outer_area_mm2: Optional[float] = None
    net_inhibition_area_mm2: Optional[float] = None
    halo_width_mm: Optional[float] = None

    def to_record(self, sample_name: str) -> Dict:
        return {
            "樣本名稱": sample_name,
            "分析項目": "抑菌圈測量",
            "中央來源類型": SOURCE_TYPE_LABELS.get(self.source_type, self.source_type),
            "中央直徑 (px)": round(self.center_diameter_px, 2),
            "抑菌圈外徑 (px)": round(self.outer_diameter_px, 2),
            "抑菌帶寬度 (px)": round(self.halo_width_px, 2),
            "純抑菌面積 (px²)": round(self.net_inhibition_area_px, 1),
            "中央直徑 (mm)": round(self.center_diameter_mm, 2) if self.center_diameter_mm is not None else None,
            "抑菌圈外徑 (mm)": round(self.outer_diameter_mm, 2) if self.outer_diameter_mm is not None else None,
            "抑菌半徑 (mm)": round(self.outer_radius_mm, 2) if self.outer_radius_mm is not None else None,
            "抑菌帶寬度 (mm)": round(self.halo_width_mm, 2) if self.halo_width_mm is not None else None,
            "純抑菌面積 (mm²)": (
                round(self.net_inhibition_area_mm2, 2) if self.net_inhibition_area_mm2 is not None else None
            ),
            "外圈圓度": round(self.outer_circularity, 3),
        }


def _find_circular_source(
    img_rgb: np.ndarray,
    hint: Tuple[int, int],
    search_radius: int,
    source_type: str,
    expected_radius_px: Optional[float] = None,
) -> Tuple[Tuple[int, int], float, Optional[np.ndarray]]:
    """Locate circular filter paper disc or agar well near hint."""
    h, w = img_rgb.shape[:2]
    hx, hy = int(hint[0]), int(hint[1])
    x0 = max(0, hx - search_radius)
    y0 = max(0, hy - search_radius)
    x1 = min(w, hx + search_radius)
    y1 = min(h, hy + search_radius)
    roi = img_rgb[y0:y1, x0:x1]
    if roi.size == 0:
        r_fallback = expected_radius_px if expected_radius_px else max(8.0, min(h, w) * 0.03)
        return (hx, hy), float(r_fallback), None

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
    roi_min = min(roi.shape[:2])

    if expected_radius_px is not None and expected_radius_px > 4:
        min_r = max(4, int(expected_radius_px * 0.6))
        max_r = max(min_r + 4, int(expected_radius_px * 1.45))
    else:
        min_r = max(5, int(roi_min * 0.04))
        max_r = max(min_r + 6, int(roi_min * 0.19))

    rcx, rcy = roi.shape[1] / 2.0, roi.shape[0] / 2.0
    best = None
    best_score = -1e9

    for param2 in (30, 20, 14):
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(10, min_r * 2),
            param1=90,
            param2=param2,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is not None:
            for cx, cy, r in circles[0]:
                dist = math.hypot(cx - rcx, cy - rcy)
                if dist > max(24.0, roi_min * 0.28):
                    continue
                # Prefer circles close to hint and expected size (or smaller central source over outer halo)
                size_penalty = abs(r - expected_radius_px) if expected_radius_px else 0.2 * r
                score = -dist - 0.8 * size_penalty
                if score > best_score:
                    best_score = score
                    best = (cx, cy, r)
            if best is not None:
                break

    if best is not None:
        return (int(round(x0 + best[0])), int(round(y0 + best[1]))), float(best[2]), None

    # Fallback: threshold + circular contour near center
    thresh_mode = cv2.THRESH_BINARY if source_type == "disc" else cv2.THRESH_BINARY_INV
    _, bw = cv2.threshold(blurred, 0, 255, thresh_mode + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_cnt = None
    best_cnt_score = -1e9
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < math.pi * (min_r**2) * 0.5 or area > math.pi * (max_r**2) * 1.4:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim <= 0:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)
        if circ < 0.45:
            continue
        m = cv2.moments(cnt)
        if m["m00"] <= 0:
            continue
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]
        dist = math.hypot(cx - rcx, cy - rcy)
        score = circ * 50.0 - dist
        if score > best_cnt_score:
            best_cnt_score = score
            best_cnt = cnt

    if best_cnt is not None:
        (cx, cy), r = cv2.minEnclosingCircle(best_cnt)
        shifted_cnt = best_cnt.copy()
        shifted_cnt[:, :, 0] += x0
        shifted_cnt[:, :, 1] += y0
        return (int(round(x0 + cx)), int(round(y0 + cy))), float(r), shifted_cnt

    r_fallback = expected_radius_px if expected_radius_px else max(8.0, min(h, w) * 0.03)
    return (hx, hy), float(r_fallback), None


def _find_colony_source(
    img_rgb: np.ndarray,
    hint: Tuple[int, int],
    search_radius: int,
) -> Tuple[Tuple[int, int], float, np.ndarray]:
    """Segment an irregular central bio-control colony near hint using LAB color distance."""
    h, w = img_rgb.shape[:2]
    hx, hy = int(hint[0]), int(hint[1])
    # Keep colony search compact so outer clear-zone rings aren't mistaken for the colony itself
    sr = max(24, min(search_radius, int(round(search_radius * 0.65))))
    x0 = max(0, hx - sr)
    y0 = max(0, hy - sr)
    x1 = min(w, hx + sr)
    y1 = min(h, hy + sr)
    roi = img_rgb[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]

    lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (5, 5), 1.0)

    # Estimate surrounding clear-zone agar baseline from mid-ring around center
    yy, xx = np.ogrid[:rh, :rw]
    rcx, rcy = rw / 2.0, rh / 2.0
    dist_map = np.hypot(xx - rcx, yy - rcy)
    half_roi = min(rh, rw) * 0.5
    ring_mask = (dist_map >= 0.45 * half_roi) & (dist_map <= 0.78 * half_roi)
    if np.count_nonzero(ring_mask) < 20:
        ring_mask = np.ones((rh, rw), dtype=bool)
    bg_lab = np.median(lab[ring_mask], axis=0)

    delta_e = np.linalg.norm(lab - bg_lab, axis=2)
    delta_u8 = np.clip(delta_e * (255.0 / max(1.0, float(np.percentile(delta_e, 99.5)))), 0, 255).astype(
        np.uint8
    )

    _, bw = cv2.threshold(delta_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel, iterations=2)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_cnt = None
    best_score = -1e9
    min_area = max(36.0, math.pi * (max(4.0, half_roi * 0.06) ** 2))
    max_area = math.pi * ((half_roi * 0.52) ** 2)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        m = cv2.moments(cnt)
        if m["m00"] <= 0:
            continue
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]
        dist = math.hypot(cx - rcx, cy - rcy)
        if dist > half_roi * 0.45:
            continue
        contains_hint = cv2.pointPolygonTest(cnt, (rcx, rcy), False) >= 0
        score = (1000.0 if contains_hint else 0.0) + math.sqrt(area) - 2.5 * dist
        if score > best_score:
            best_score = score
            best_cnt = cnt

    if best_cnt is None:
        r_fallback = max(8, int(round(min(rh, rw) * 0.1)))
        angles = np.linspace(0, 2 * math.pi, 36, endpoint=False)
        pts = np.column_stack(
            [hx + r_fallback * np.cos(angles), hy + r_fallback * np.sin(angles)]
        ).astype(np.int32)
        return (hx, hy), float(r_fallback), pts.reshape(-1, 1, 2)

    shifted = best_cnt.copy()
    shifted[:, :, 0] += x0
    shifted[:, :, 1] += y0
    area = cv2.contourArea(shifted)
    eq_r = math.sqrt(area / math.pi)
    m = cv2.moments(shifted)
    cx = int(round(m["m10"] / m["m00"])) if m["m00"] > 0 else hx
    cy = int(round(m["m01"] / m["m00"])) if m["m00"] > 0 else hy
    return (cx, cy), float(eq_r), shifted


def _ray_start_radii(
    center: Tuple[int, int],
    angles: np.ndarray,
    center_contour: Optional[np.ndarray],
    center_radius_px: float,
) -> np.ndarray:
    """Compute radial starting distance along each ray angle from center to source edge."""
    if center_contour is None or len(center_contour) < 3:
        return np.full(len(angles), float(center_radius_px), dtype=np.float64)

    pts = center_contour.reshape(-1, 2).astype(np.float64)
    dx = pts[:, 0] - float(center[0])
    dy = pts[:, 1] - float(center[1])
    pt_angles = np.mod(np.arctan2(dy, dx), 2 * math.pi)
    pt_radii = np.hypot(dx, dy)

    starts = np.empty(len(angles), dtype=np.float64)
    bin_half = (2 * math.pi / len(angles)) * 0.75
    for idx, ang in enumerate(angles):
        diff = np.abs(np.angle(np.exp(1j * (pt_angles - ang))))
        near = pt_radii[diff <= bin_half]
        starts[idx] = float(np.max(near)) if len(near) > 0 else float(center_radius_px)
    return starts


def _compute_texture_and_l_maps(
    img_rgb: np.ndarray,
    dish_radius: float,
    center: Tuple[int, int],
    effective_r_px: float,
    center_contour: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute resolution-normalized local texture energy (with central object masked) and L-channel."""
    h, w = img_rgb.shape[:2]
    target_dish_r = 240.0
    scale = min(1.0, target_dish_r / max(40.0, float(dish_radius)))

    # Mask out the central disc/colony with surrounding clear-zone gray before DoG
    # so the sharp central edge never creates a false high-texture ring.
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    yy, xx = np.ogrid[:h, :w]
    dist_c = np.hypot(xx - center[0], yy - center[1])
    ring_r0 = effective_r_px + max(5.0, dish_radius * 0.025)
    ring_r1 = ring_r0 + max(8.0, dish_radius * 0.045)
    clear_ring = (dist_c >= ring_r0) & (dist_c <= ring_r1)
    fill_gray = int(round(float(np.median(gray[clear_ring])))) if np.any(clear_ring) else int(np.median(gray))

    gray_masked = gray.copy()
    if center_contour is not None and len(center_contour) >= 3:
        mask_c = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask_c, [center_contour.astype(np.int32)], -1, 255, -1)
        pad_k = max(3, int(round(dish_radius * 0.02)) | 1)
        mask_c = cv2.dilate(mask_c, np.ones((pad_k, pad_k), np.uint8))
        gray_masked[mask_c > 0] = fill_gray
    else:
        cv2.circle(
            gray_masked,
            (int(center[0]), int(center[1])),
            int(round(effective_r_px + max(3.0, dish_radius * 0.015))),
            fill_gray,
            -1,
        )

    if scale < 1.0:
        ww = max(32, int(round(w * scale)))
        wh = max(32, int(round(h * scale)))
        gray_w = cv2.resize(gray_masked, (ww, wh), interpolation=cv2.INTER_AREA).astype(np.float32)
    else:
        gray_w = gray_masked.astype(np.float32)

    # Difference-of-Gaussians energy captures bacterial lawn roughness while staying ~0 on smooth agar
    dog = np.abs(cv2.GaussianBlur(gray_w, (0, 0), 0.9) - cv2.GaussianBlur(gray_w, (0, 0), 3.0))
    tex_w = cv2.GaussianBlur(dog, (13, 13), 2.8)
    if scale < 1.0:
        tex_map = cv2.resize(tex_w, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float64)
    else:
        tex_map = tex_w.astype(np.float64)

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_sigma = max(1.0, dish_radius * 0.006)
    l_chan = cv2.GaussianBlur(lab[:, :, 0], (0, 0), l_sigma).astype(np.float64)
    return tex_map, l_chan


def analyze_halo(
    img_rgb: np.ndarray,
    calibration: Optional[ScaleCalibration] = None,
    source_type: str = "disc",
    known_center_diameter_mm: Optional[float] = None,
    center_hint: Optional[Tuple[int, int]] = None,
    n_rays: int = 72,
    smooth_sigma: float = 3.0,
    polarity: str = "auto",
    boundary_threshold: float = 0.45,
    texture_weight: Optional[float] = None,
) -> HaloResult:
    """
    Measure inhibition zone radius, diameter, halo width, and net inhibition area.

    Combines local bacterial-lawn texture energy with LAB luminance contrast in polar
    coordinates using first-sustained-crossing detection, avoiding drift into pigment
    gradients or mottled outer lawn streaks.
    """
    h, w = img_rgb.shape[:2]
    dish_circle = calibration.dish_circle if calibration is not None else None

    if center_hint is not None:
        hint = center_hint
    elif dish_circle is not None:
        hint = (dish_circle[0], dish_circle[1])
    else:
        hint = (w // 2, h // 2)

    dish_radius = float(dish_circle[2]) if dish_circle is not None else float(min(h, w) * 0.45)
    search_radius = max(30, int(round(dish_radius * 0.42)))

    expected_r_px = None
    if (
        known_center_diameter_mm is not None
        and known_center_diameter_mm > 0
        and calibration is not None
        and calibration.is_calibrated
    ):
        expected_r_px = calibration.length_to_px(known_center_diameter_mm) / 2.0

    # 1. Detect central object
    if source_type == "colony":
        center, auto_r_px, center_contour = _find_colony_source(img_rgb, hint, search_radius)
        effective_r_px = auto_r_px
        center_circle = None
        center_area_px = float(cv2.contourArea(center_contour))
    else:
        center, auto_r_px, center_contour = _find_circular_source(
            img_rgb, hint, search_radius, source_type=source_type, expected_radius_px=expected_r_px
        )
        effective_r_px = expected_r_px if expected_r_px is not None else auto_r_px
        center_circle = (center[0], center[1], int(round(effective_r_px)))
        center_area_px = math.pi * (effective_r_px**2)

    # 2. Compute texture energy and L-channel luminance maps
    tex_map, l_chan = _compute_texture_and_l_maps(
        img_rgb, dish_radius, center=center, effective_r_px=effective_r_px, center_contour=center_contour
    )

    if dish_circle is not None:
        inner_mask = build_dish_inner_mask((h, w), dish_circle, margin_ratio=0.92)
    else:
        inner_mask = np.full((h, w), 255, dtype=np.uint8)

    angles = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    ray_starts = _ray_start_radii(center, angles, center_contour, effective_r_px)
    r_offsets = np.round(ray_starts).astype(np.int32) + max(3, int(round(effective_r_px * 0.15)))

    max_possible_r = int(round(dish_radius * 0.92))
    radii_grid = np.arange(0, max_possible_r, dtype=np.float64)

    valid_lengths = []
    ray_tex = []
    ray_l = []
    for idx, ang in enumerate(angles):
        cos_a, sin_a = math.cos(ang), math.sin(ang)
        xs = np.round(center[0] + radii_grid * cos_a).astype(np.int32)
        ys = np.round(center[1] + radii_grid * sin_a).astype(np.int32)
        in_bounds = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        xs_c = np.clip(xs, 0, w - 1)
        ys_c = np.clip(ys, 0, h - 1)
        in_dish = in_bounds & (inner_mask[ys_c, xs_c] > 0)

        false_idx = np.where(~in_dish)[0]
        r_end = int(false_idx[0]) if len(false_idx) > 0 else max_possible_r
        valid_lengths.append(r_end)
        ray_tex.append(tex_map[ys_c, xs_c])
        ray_l.append(l_chan[ys_c, xs_c])

    # Align polar arrays by distance d outside the central object edge
    spans = [max(0, (valid_lengths[i] - 4) - int(r_offsets[i])) for i in range(n_rays)]
    max_span = max(spans) if spans else 0

    if max_span < 10:
        smooth_radii = ray_starts + 2.0
        detected_polarity = "dark_zone" if polarity == "auto" else polarity
    else:
        tex_polar = np.zeros((n_rays, max_span), dtype=np.float64)
        l_polar = np.zeros((n_rays, max_span), dtype=np.float64)
        valid_mask = np.zeros((n_rays, max_span), dtype=bool)
        for i in range(n_rays):
            sp = spans[i]
            if sp > 0:
                r0 = int(r_offsets[i])
                tex_polar[i, :sp] = ray_tex[i][r0 : r0 + sp]
                l_polar[i, :sp] = ray_l[i][r0 : r0 + sp]
                valid_mask[i, :sp] = True
                if sp < max_span:
                    tex_polar[i, sp:] = tex_polar[i, sp - 1]
                    l_polar[i, sp:] = l_polar[i, sp - 1]

        # Smooth in polar (theta, d) space
        sigma_d = max(1.2, smooth_sigma * 0.65 * (dish_radius / 240.0))
        tex_s = gaussian_filter(tex_polar, sigma=(1.6, sigma_d), mode=("wrap", "nearest"))
        l_s = gaussian_filter(l_polar, sigma=(1.6, sigma_d), mode=("wrap", "nearest"))

        # Clear-zone baseline right outside central object
        clear_span = min(max_span // 2, max(5, int(round(dish_radius * 0.045))))
        clear_tex = float(np.percentile(tex_s[:, :clear_span], 35))
        clear_l = float(np.median(l_s[:, :clear_span]))

        # Lawn baseline from inner-dish area well away from center
        yy, xx = np.ogrid[:h, :w]
        dist_center = np.hypot(xx - center[0], yy - center[1])
        lawn_mask = (inner_mask > 0) & (dist_center >= max(effective_r_px * 2.8, dish_radius * 0.34))
        if np.count_nonzero(lawn_mask) >= 50:
            lawn_tex = float(np.percentile(tex_map[lawn_mask], 65))
            lawn_l = float(np.median(l_chan[lawn_mask]))
        else:
            lawn_tex = float(np.percentile(tex_s[:, max_span // 2 :], 65))
            lawn_l = float(np.median(l_s[:, max_span // 2 :]))

        detected_polarity = polarity
        if polarity == "auto":
            detected_polarity = "dark_zone" if lawn_l >= clear_l else "bright_zone"

        tex_contrast = max(0.0, lawn_tex - clear_tex)
        l_contrast = abs(lawn_l - clear_l)

        tex_norm = (
            np.clip((tex_s - clear_tex) / max(1e-3, tex_contrast), 0.0, 1.5)
            if tex_contrast > 1.0
            else np.zeros_like(tex_s)
        )
        if l_contrast > 3.0:
            if detected_polarity == "dark_zone":
                l_norm = np.clip((l_s - clear_l) / l_contrast, 0.0, 1.5)
            else:
                l_norm = np.clip((clear_l - l_s) / l_contrast, 0.0, 1.5)
        else:
            l_norm = np.zeros_like(l_s)

        if texture_weight is not None:
            w_tex = float(np.clip(texture_weight, 0.0, 1.0))
        elif tex_contrast > 1.5:
            w_tex = 0.78
        else:
            w_tex = 0.15
        score = w_tex * tex_norm + (1.0 - w_tex) * l_norm

        sustain = max(4, min(max_span // 3, int(round(dish_radius * 0.03))))
        thresh = float(np.clip(boundary_threshold, 0.15, 0.85))
        raw_outer_radii = np.empty(n_rays, dtype=np.float64)

        for idx in range(n_rays):
            sp = spans[idx]
            if sp < sustain + 2:
                raw_outer_radii[idx] = float(r_offsets[idx]) + 2.0
                continue
            row = score[idx, :sp]
            found_d = None
            for j in range(0, sp - sustain):
                if row[j] >= thresh and float(np.mean(row[j : j + sustain])) >= thresh:
                    found_d = j
                    break
            if found_d is None:
                if float(np.max(row)) < thresh * 0.65:
                    found_d = 2
                else:
                    found_d = int(np.argmax(np.gradient(row)))
            raw_outer_radii[idx] = float(r_offsets[idx] + found_d)

        # Robust outlier rejection + angular smoothing
        med_r = float(np.median(raw_outer_radii))
        mad = float(np.median(np.abs(raw_outer_radii - med_r)))
        tol = max(8.0, 0.12 * med_r, 2.5 * mad)
        clean_radii = np.where(np.abs(raw_outer_radii - med_r) <= tol, raw_outer_radii, med_r)
        clean_radii = np.maximum(clean_radii, ray_starts + 1.0)
        smooth_radii = gaussian_filter1d(clean_radii, sigma=1.8, mode="wrap")
        smooth_radii = np.maximum(smooth_radii, ray_starts + 1.0)

    outer_pts = np.column_stack(
        [
            center[0] + smooth_radii * np.cos(angles),
            center[1] + smooth_radii * np.sin(angles),
        ]
    ).astype(np.int32)

    outer_poly_cnt = outer_pts.reshape(-1, 1, 2)
    outer_area_px = float(cv2.contourArea(outer_poly_cnt))
    outer_perim_px = float(cv2.arcLength(outer_poly_cnt, True))
    outer_circ = (4.0 * math.pi * outer_area_px / (outer_perim_px**2)) if outer_perim_px > 0 else 0.0

    outer_radius_px = float(np.mean(smooth_radii))
    outer_diameter_px = 2.0 * math.sqrt(outer_area_px / math.pi) if outer_area_px > 0 else 2.0 * outer_radius_px
    halo_width_px = float(np.mean(smooth_radii - ray_starts))
    net_area_px = max(0.0, outer_area_px - center_area_px)

    center_diam_px = 2.0 * effective_r_px
    auto_center_diam_px = 2.0 * auto_r_px

    res = HaloResult(
        source_type=source_type,
        center=center,
        center_circle=center_circle,
        center_contour=center_contour,
        outer_polygon=outer_pts,
        auto_center_diameter_px=auto_center_diam_px,
        center_diameter_px=center_diam_px,
        center_area_px=center_area_px,
        outer_diameter_px=outer_diameter_px,
        outer_radius_px=outer_radius_px,
        outer_area_px=outer_area_px,
        net_inhibition_area_px=net_area_px,
        halo_width_px=halo_width_px,
        outer_circularity=min(1.0, outer_circ),
        detected_polarity=detected_polarity,
        dish_circle=dish_circle,
    )

    if calibration is not None and calibration.is_calibrated:
        res.center_diameter_mm = calibration.px_to_length(center_diam_px)
        res.center_area_mm2 = calibration.px2_to_area(center_area_px)
        res.outer_diameter_mm = calibration.px_to_length(outer_diameter_px)
        res.outer_radius_mm = calibration.px_to_length(outer_radius_px)
        res.outer_area_mm2 = calibration.px2_to_area(outer_area_px)
        res.net_inhibition_area_mm2 = calibration.px2_to_area(net_area_px)
        res.halo_width_mm = calibration.px_to_length(halo_width_px)

    return res


def _mask_centroid_and_contour(mask_u8: np.ndarray) -> Tuple[Tuple[int, int], Optional[np.ndarray]]:
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        ys, xs = np.where(mask_u8 > 0)
        if len(xs) == 0:
            return (0, 0), None
        return (int(round(float(np.mean(xs)))), int(round(float(np.mean(ys))))), None
    largest = max(contours, key=cv2.contourArea)
    m = cv2.moments(largest)
    if m["m00"] > 0:
        cx = int(round(m["m10"] / m["m00"]))
        cy = int(round(m["m01"] / m["m00"]))
    else:
        ys, xs = np.where(mask_u8 > 0)
        cx = int(round(float(np.mean(xs)))) if len(xs) else 0
        cy = int(round(float(np.mean(ys)))) if len(ys) else 0
    return (cx, cy), largest


def analyze_halo_yolo(
    img_rgb: np.ndarray,
    calibration: Optional[ScaleCalibration] = None,
    weight_path: str | Path = WEIGHT_PATH,
    source_type: str = "colony",
    known_center_diameter_mm: Optional[float] = None,
    conf: float = 0.35,
    iou: float = 0.45,
    imgsz: int = 640,
    include_zero_halos: bool = True,
) -> List[HaloResult]:
    """
    Detect one or more inhibition zones and central sources using YOLOv8n-seg.

    Pairs each `halo` mask with its enclosed `source` mask, supporting both full-disc
    and ring-style halo masks, and computes net inhibition area (outer - source).
    """
    model = load_yolo_model(str(weight_path))
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    pred = model.predict(
        bgr,
        conf=float(conf),
        iou=float(iou),
        imgsz=int(imgsz),
        retina_masks=True,
        verbose=False,
    )[0]

    h, w = img_rgb.shape[:2]
    dish_circle = calibration.dish_circle if calibration is not None else None

    if pred.masks is None or pred.boxes is None or len(pred.boxes) == 0:
        return []

    halo_cid = find_class_id(model.names, "halo", fallback=0)
    source_cid = find_class_id(model.names, "source", fallback=1)

    cls_ids = pred.boxes.cls.cpu().numpy().astype(int)
    raw_masks = pred.masks.data.cpu().numpy()

    halo_masks: List[np.ndarray] = []
    source_items: List[Tuple[np.ndarray, Tuple[int, int], Optional[np.ndarray]]] = []

    for cid, m in zip(cls_ids, raw_masks):
        if m.shape[0] != h or m.shape[1] != w:
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        bin_u8 = (m > 0.5).astype(np.uint8) * 255
        if np.count_nonzero(bin_u8) < 16:
            continue
        if cid == halo_cid:
            halo_masks.append(bin_u8)
        elif cid == source_cid:
            c_pt, c_cnt = _mask_centroid_and_contour(bin_u8)
            source_items.append((bin_u8, c_pt, c_cnt))

    matched_sources = set()
    results: List[HaloResult] = []

    def _build_result(
        outer_mask: np.ndarray,
        source_mask: Optional[np.ndarray],
        center_pt: Tuple[int, int],
        center_cnt: Optional[np.ndarray],
    ) -> HaloResult:
        outer_area_px = float(np.count_nonzero(outer_mask))
        outer_diam_px = 2.0 * math.sqrt(outer_area_px / math.pi) if outer_area_px > 0 else 0.0
        outer_radius_px = outer_diam_px / 2.0
        _, outer_cnt = _mask_centroid_and_contour(outer_mask)
        if outer_cnt is not None:
            outer_poly = outer_cnt.reshape(-1, 2).astype(np.int32)
            perim = float(cv2.arcLength(outer_cnt, True))
            outer_circ = (4.0 * math.pi * outer_area_px / (perim**2)) if perim > 0 else 0.0
        else:
            outer_poly = np.empty((0, 2), dtype=np.int32)
            outer_circ = 0.0

        auto_center_area_px = float(np.count_nonzero(source_mask)) if source_mask is not None else 0.0
        auto_center_diam_px = (
            2.0 * math.sqrt(auto_center_area_px / math.pi) if auto_center_area_px > 0 else 0.0
        )

        if (
            known_center_diameter_mm is not None
            and known_center_diameter_mm > 0
            and calibration is not None
            and calibration.is_calibrated
        ):
            eff_center_diam_px = float(calibration.length_to_px(known_center_diameter_mm))
            eff_center_area_px = math.pi * ((eff_center_diam_px / 2.0) ** 2)
        else:
            eff_center_diam_px = auto_center_diam_px
            eff_center_area_px = auto_center_area_px

        if source_mask is not None and known_center_diameter_mm is None:
            net_area_px = float(np.count_nonzero((outer_mask > 0) & (source_mask == 0)))
        else:
            net_area_px = max(0.0, outer_area_px - eff_center_area_px)

        halo_width_px = max(0.0, (outer_diam_px - eff_center_diam_px) / 2.0)
        center_circle = (
            (center_pt[0], center_pt[1], int(round(eff_center_diam_px / 2.0)))
            if eff_center_diam_px > 0 and center_cnt is None
            else None
        )

        res = HaloResult(
            source_type=source_type,
            center=center_pt,
            center_circle=center_circle,
            center_contour=center_cnt,
            outer_polygon=outer_poly,
            auto_center_diameter_px=auto_center_diam_px,
            center_diameter_px=eff_center_diam_px,
            center_area_px=eff_center_area_px,
            outer_diameter_px=outer_diam_px,
            outer_radius_px=outer_radius_px,
            outer_area_px=outer_area_px,
            net_inhibition_area_px=net_area_px,
            halo_width_px=halo_width_px,
            outer_circularity=min(1.0, outer_circ),
            detected_polarity="yolo_seg",
            dish_circle=dish_circle,
        )
        if calibration is not None and calibration.is_calibrated:
            res.center_diameter_mm = calibration.px_to_length(eff_center_diam_px)
            res.center_area_mm2 = calibration.px2_to_area(eff_center_area_px)
            res.outer_diameter_mm = calibration.px_to_length(outer_diam_px)
            res.outer_radius_mm = calibration.px_to_length(outer_radius_px)
            res.outer_area_mm2 = calibration.px2_to_area(outer_area_px)
            res.net_inhibition_area_mm2 = calibration.px2_to_area(net_area_px)
            res.halo_width_mm = calibration.px_to_length(halo_width_px)
        return res

    # Measure every detected source 1-to-1 (paired with its enclosing halo if present, else 0 halo)
    matched_halos = set()
    for s_mask, s_pt, s_cnt in source_items:
        sx = max(0, min(w - 1, s_pt[0]))
        sy = max(0, min(h - 1, s_pt[1]))
        best_h_idx = None
        best_score = 0
        for h_idx, h_mask in enumerate(halo_masks):
            if h_idx in matched_halos:
                continue
            overlap = int(np.count_nonzero((h_mask > 0) & (s_mask > 0)))
            inside = h_mask[sy, sx] > 0
            if inside or overlap > 0:
                score = overlap + (100000 if inside else 0)
                if score > best_score:
                    best_score = score
                    best_h_idx = h_idx

        if best_h_idx is not None:
            matched_halos.add(best_h_idx)
            h_mask = halo_masks[best_h_idx]
            outer_union = cv2.bitwise_or(h_mask, s_mask)
            results.append(_build_result(outer_union, s_mask, s_pt, s_cnt))
        elif include_zero_halos:
            results.append(_build_result(s_mask, s_mask, s_pt, s_cnt))

    # Fallback: if no sources were detected at all, still report detected halos
    if not source_items:
        for h_mask in halo_masks:
            h_pt, _ = _mask_centroid_and_contour(h_mask)
            results.append(_build_result(h_mask, None, h_pt, None))

    results.sort(key=lambda r: (r.center[1] // 40, r.center[0]))
    return results
