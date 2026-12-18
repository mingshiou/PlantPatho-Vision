"""High-contrast overlay drawing helpers for PlantPatho-Vision."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _thickness(img: np.ndarray, base: int = 2) -> int:
    dim = max(img.shape[:2])
    return max(base, int(round(dim / 500.0 * base)))


def _font_scale(img: np.ndarray, base: float = 0.65) -> float:
    dim = max(img.shape[:2])
    return max(base, dim / 1200.0)


def draw_label(
    canvas: np.ndarray,
    text: str,
    org: Tuple[int, int],
    bg_color: Tuple[int, int, int] = (20, 20, 20),
    fg_color: Tuple[int, int, int] = (255, 255, 255),
) -> None:
    """Draw readable text with a solid background box on an RGB image."""
    scale = _font_scale(canvas, 0.55)
    thick = max(1, _thickness(canvas, 1))
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(org[1])
    x = max(4, min(x, canvas.shape[1] - tw - 8))
    y = max(th + 8, min(y, canvas.shape[0] - baseline - 4))
    cv2.rectangle(canvas, (x - 4, y - th - 4), (x + tw + 4, y + baseline + 4), bg_color, -1)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg_color, thick, cv2.LINE_AA)


def draw_calibration_overlay(
    img_rgb: np.ndarray,
    dish_circle: Optional[Tuple[int, int, int]] = None,
    line_points: Optional[Sequence[Tuple[int, int]]] = None,
    label_text: Optional[str] = None,
) -> np.ndarray:
    """Overlay detected Petri dish circle and/or 2-point calibration line."""
    canvas = img_rgb.copy()
    thick = _thickness(canvas, 2)

    if dish_circle is not None:
        cx, cy, r = dish_circle
        cv2.circle(canvas, (int(cx), int(cy)), int(r), (0, 220, 255), thick, cv2.LINE_AA)
        cv2.circle(canvas, (int(cx), int(cy)), max(3, thick * 2), (0, 220, 255), -1)
        if label_text:
            draw_label(canvas, label_text, (max(10, cx - r), max(30, cy - r + 25)), (0, 110, 140))

    if line_points:
        pts = [(int(p[0]), int(p[1])) for p in line_points]
        for idx, pt in enumerate(pts):
            cv2.circle(canvas, pt, max(5, thick * 2), (255, 80, 80), -1)
            cv2.circle(canvas, pt, max(7, thick * 3), (255, 255, 255), max(1, thick // 2))
            draw_label(canvas, f"P{idx + 1}", (pt[0] + 10, pt[1] - 10), (160, 30, 30))
        if len(pts) >= 2:
            cv2.line(canvas, pts[0], pts[1], (255, 230, 0), thick, cv2.LINE_AA)
            if label_text:
                mid = ((pts[0][0] + pts[1][0]) // 2, (pts[0][1] + pts[1][1]) // 2)
                draw_label(canvas, label_text, (mid[0] + 8, mid[1] - 8), (120, 90, 0))

    return canvas


def draw_halo_overlay(
    img_rgb: np.ndarray,
    center: Tuple[int, int],
    center_contour: Optional[np.ndarray],
    center_circle: Optional[Tuple[int, int, int]],
    outer_polygon: Optional[np.ndarray],
    dish_circle: Optional[Tuple[int, int, int]] = None,
    summary_text: Optional[str] = None,
) -> np.ndarray:
    """Draw central source boundary, outer inhibition zone polygon, and dish rim."""
    canvas = img_rgb.copy()
    thick = _thickness(canvas, 2)

    if dish_circle is not None:
        dcx, dcy, dr = dish_circle
        cv2.circle(canvas, (int(dcx), int(dcy)), int(dr), (100, 180, 255), max(1, thick - 1), cv2.LINE_AA)

    if outer_polygon is not None and len(outer_polygon) >= 3:
        overlay = canvas.copy()
        poly = outer_polygon.reshape(-1, 1, 2).astype(np.int32)
        cv2.fillPoly(overlay, [poly], (0, 255, 140))
        canvas = cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0)
        cv2.polylines(canvas, [poly], isClosed=True, color=(0, 230, 120), thickness=thick, lineType=cv2.LINE_AA)

    if center_contour is not None and len(center_contour) >= 3:
        cnt = center_contour.reshape(-1, 1, 2).astype(np.int32)
        cv2.drawContours(canvas, [cnt], -1, (255, 165, 0), thick, cv2.LINE_AA)
    elif center_circle is not None:
        ccx, ccy, cr = center_circle
        cv2.circle(canvas, (int(ccx), int(ccy)), int(cr), (255, 165, 0), thick, cv2.LINE_AA)

    cv2.drawMarker(
        canvas,
        (int(center[0]), int(center[1])),
        (255, 60, 60),
        markerType=cv2.MARKER_CROSS,
        markerSize=max(12, thick * 6),
        thickness=thick,
    )

    if summary_text:
        draw_label(canvas, summary_text, (16, 36), (15, 70, 45))

    return canvas


def draw_mycelium_overlay(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    contour: Optional[np.ndarray],
    eq_circle: Optional[Tuple[int, int, int]] = None,
    dish_circle: Optional[Tuple[int, int, int]] = None,
    roi_rect: Optional[Tuple[int, int, int, int]] = None,
    summary_text: Optional[str] = None,
) -> np.ndarray:
    """Draw semi-transparent mycelium foreground mask, contour, and equivalent circle."""
    canvas = img_rgb.copy()
    thick = _thickness(canvas, 2)

    if mask is not None and mask.any():
        overlay = canvas.copy()
        overlay[mask > 0] = (255, 90, 200)
        canvas = cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0)

    if dish_circle is not None:
        dcx, dcy, dr = dish_circle
        cv2.circle(canvas, (int(dcx), int(dcy)), int(dr), (100, 180, 255), max(1, thick - 1), cv2.LINE_AA)

    if roi_rect is not None:
        x, y, w, h = roi_rect
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (220, 220, 120), max(1, thick - 1), cv2.LINE_4)

    if contour is not None and len(contour) >= 3:
        cv2.drawContours(canvas, [contour.astype(np.int32)], -1, (255, 220, 0), thick, cv2.LINE_AA)

    if eq_circle is not None:
        ecx, ecy, er = eq_circle
        cv2.circle(canvas, (int(ecx), int(ecy)), int(er), (0, 235, 255), max(1, thick - 1), cv2.LINE_AA)

    if summary_text:
        draw_label(canvas, summary_text, (16, 36), (90, 20, 75))

    return canvas


def draw_callose_overlay(
    img_rgb: np.ndarray,
    blobs: Iterable[Tuple[float, float, float]],
    summary_text: Optional[str] = None,
) -> np.ndarray:
    """Draw numbered detection rings over fluorescence Callose foci."""
    canvas = img_rgb.copy()
    thick = max(1, _thickness(canvas, 1))
    scale = max(0.4, _font_scale(canvas, 0.45) * 0.75)

    for idx, (y, x, r) in enumerate(blobs, start=1):
        cx, cy = int(round(x)), int(round(y))
        radius = max(5, int(round(r * 1.4)))
        cv2.circle(canvas, (cx, cy), radius, (255, 230, 0), thick, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(idx),
            (cx + radius + 2, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 180, 60),
            max(1, thick),
            cv2.LINE_AA,
        )

    if summary_text:
        draw_label(canvas, summary_text, (16, 36), (25, 55, 110))

    return canvas


def draw_multi_halo_overlay(
    img_rgb: np.ndarray,
    halo_results: Sequence,
    dish_circle: Optional[Tuple[int, int, int]] = None,
    summary_text: Optional[str] = None,
) -> np.ndarray:
    """Draw one or more HaloResult zones on the same plate with #1, #2 labels."""
    canvas = img_rgb.copy()
    thick = _thickness(canvas, 2)

    if dish_circle is not None:
        dcx, dcy, dr = dish_circle
        cv2.circle(canvas, (int(dcx), int(dcy)), int(dr), (100, 180, 255), max(1, thick - 1), cv2.LINE_AA)

    for idx, res in enumerate(halo_results, start=1):
        if res.outer_polygon is not None and len(res.outer_polygon) >= 3:
            overlay = canvas.copy()
            poly = res.outer_polygon.reshape(-1, 1, 2).astype(np.int32)
            cv2.fillPoly(overlay, [poly], (0, 255, 140))
            canvas = cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0)
            cv2.polylines(canvas, [poly], isClosed=True, color=(0, 230, 120), thickness=thick, lineType=cv2.LINE_AA)

        if res.center_contour is not None and len(res.center_contour) >= 3:
            cnt = res.center_contour.reshape(-1, 1, 2).astype(np.int32)
            cv2.drawContours(canvas, [cnt], -1, (255, 165, 0), thick, cv2.LINE_AA)
        elif res.center_circle is not None:
            ccx, ccy, cr = res.center_circle
            cv2.circle(canvas, (int(ccx), int(ccy)), int(cr), (255, 165, 0), thick, cv2.LINE_AA)

        cx, cy = int(res.center[0]), int(res.center[1])
        cv2.drawMarker(
            canvas, (cx, cy), (255, 60, 60), markerType=cv2.MARKER_CROSS, markerSize=max(10, thick * 5), thickness=thick
        )
        tag = (
            f"#{idx}: {res.outer_diameter_mm:.1f}mm"
            if res.outer_diameter_mm is not None
            else f"#{idx}: {res.outer_diameter_px:.0f}px"
        )
        draw_label(canvas, tag, (cx + 8, cy - 10), (15, 70, 45))

    if summary_text:
        draw_label(canvas, summary_text, (16, 36), (15, 70, 45))

    return canvas


def draw_cfu_overlay(
    img_rgb: np.ndarray,
    detections: Sequence,
    dish_circle: Optional[Tuple[int, int, int]] = None,
    summary_text: Optional[str] = None,
    show_numbers: bool = True,
) -> np.ndarray:
    """Draw CFU bounding boxes (cyan for single colonies, magenta for merged colonies)."""
    canvas = img_rgb.copy()
    thick = max(1, _thickness(canvas, 1))
    scale = max(0.38, _font_scale(canvas, 0.42) * 0.7)

    if dish_circle is not None:
        dcx, dcy, dr = dish_circle
        cv2.circle(canvas, (int(dcx), int(dcy)), int(dr), (100, 180, 255), max(1, thick), cv2.LINE_AA)

    for det in detections:
        color = (255, 80, 220) if det.is_merged else (0, 235, 160)
        cv2.rectangle(canvas, (det.x1, det.y1), (det.x2, det.y2), color, thick)
        if show_numbers:
            label = f"{det.index}(x{det.est_count})" if det.is_merged else str(det.index)
            cv2.putText(
                canvas,
                label,
                (det.x1, max(12, det.y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                max(1, thick),
                cv2.LINE_AA,
            )

    if summary_text:
        draw_label(canvas, summary_text, (16, 36), (20, 65, 85))

    return canvas


def draw_stomata_overlay(
    img_rgb: np.ndarray,
    measurements: Sequence,
    summary_text: Optional[str] = None,
    label_mode: str = "index",  # "none", "index", "full"
    show_boxes: bool = False,
) -> np.ndarray:
    """Draw crisp stomata long axis (cyan), short axis (magenta), pinpoint keypoints, and optional compact labels."""
    canvas = img_rgb.copy()
    dim = max(canvas.shape[:2])
    line_thick = max(1, min(3, dim // 700))
    pt_r = max(2, min(4, dim // 550))
    font_scale = max(0.36, min(0.65, dim / 1600.0))
    font_thick = max(1, line_thick)

    for m in measurements:
        x1, y1, x2, y2 = m.bbox
        if show_boxes:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (180, 220, 255), 1, cv2.LINE_AA)

        lp1 = (int(round(m.length_p1[0])), int(round(m.length_p1[1])))
        lp2 = (int(round(m.length_p2[0])), int(round(m.length_p2[1])))
        wp1 = (int(round(m.width_p1[0])), int(round(m.width_p1[1])))
        wp2 = (int(round(m.width_p2[0])), int(round(m.width_p2[1])))

        # Long axis: bright cyan; Short axis: vivid magenta (high contrast on green/yellow leaves)
        cv2.line(canvas, lp1, lp2, (0, 240, 255), line_thick, cv2.LINE_AA)
        cv2.line(canvas, wp1, wp2, (255, 50, 200), line_thick, cv2.LINE_AA)

        for pt in (lp1, lp2):
            cv2.circle(canvas, pt, pt_r + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, pt_r, (0, 240, 255), -1, cv2.LINE_AA)
        for pt in (wp1, wp2):
            cv2.circle(canvas, pt, pt_r + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, pt_r, (255, 50, 200), -1, cv2.LINE_AA)

        if label_mode != "none":
            tag = f"#{m.index}" if label_mode == "index" else f"#{m.index} {m.aperture_ratio:.2f}"
            tx = max(2, min(x1, canvas.shape[1] - 40))
            ty = max(14, y1 - 3)
            # Crisp dark outline + white text (no opaque box covering neighboring stomata)
            cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thick + 2, cv2.LINE_AA)
            cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)

    if summary_text:
        draw_label(canvas, summary_text, (16, 32), (25, 55, 95))

    return canvas


def crop_stoma_zoom_pair(
    img_rgb: np.ndarray,
    m,
    out_size: int = 240,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return zoomed-in (original_crop, annotated_crop) for verifying a single stoma's 4 keypoints."""
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = m.bbox
    bw = max(12, x2 - x1)
    bh = max(12, y2 - y1)
    half = int(round(max(bw, bh) * 0.95))
    cx = int(round(0.5 * (x1 + x2)))
    cy = int(round(0.5 * (y1 + y2)))

    rx0 = max(0, cx - half)
    ry0 = max(0, cy - half)
    rx1 = min(w, cx + half)
    ry1 = min(h, cy + half)

    patch = img_rgb[ry0:ry1, rx0:rx1]
    if patch.size == 0:
        blank = np.zeros((out_size, out_size, 3), dtype=np.uint8)
        return blank, blank

    ph, pw = patch.shape[:2]
    sx = out_size / float(pw)
    sy = out_size / float(ph)

    orig_zoom = cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
    ann_zoom = orig_zoom.copy()

    def _map(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (int(round((pt[0] - rx0) * sx)), int(round((pt[1] - ry0) * sy)))

    lp1, lp2 = _map(m.length_p1), _map(m.length_p2)
    wp1, wp2 = _map(m.width_p1), _map(m.width_p2)

    cv2.line(ann_zoom, lp1, lp2, (0, 240, 255), 2, cv2.LINE_AA)
    cv2.line(ann_zoom, wp1, wp2, (255, 50, 200), 2, cv2.LINE_AA)

    for lbl, pt, col in [("L1", lp1, (0, 240, 255)), ("L2", lp2, (0, 240, 255)), ("W1", wp1, (255, 50, 200)), ("W2", wp2, (255, 50, 200))]:
        cv2.circle(ann_zoom, pt, 5, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(ann_zoom, pt, 4, col, -1, cv2.LINE_AA)
        tx = max(4, min(out_size - 24, pt[0] + 6))
        ty = max(14, min(out_size - 6, pt[1] - 4))
        cv2.putText(ann_zoom, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(ann_zoom, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    return orig_zoom, ann_zoom


def draw_lesion_overlay(
    img_rgb: np.ndarray,
    class_map: np.ndarray,
    leaf_contour: Optional[np.ndarray] = None,
    summary_text: Optional[str] = None,
    show_healthy_tint: bool = False,
) -> np.ndarray:
    """Draw leaf contour and symptom masks (Yellow = Chlorosis, Red = Necrosis)."""
    canvas = img_rgb.copy()
    thick = _thickness(canvas, 2)

    if show_healthy_tint and np.any(class_map == 1):
        overlay = canvas.copy()
        overlay[class_map == 1] = (40, 200, 90)
        canvas = cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0)

    if np.any(class_map == 2):
        overlay = canvas.copy()
        overlay[class_map == 2] = (255, 220, 0)
        canvas = cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0)

    if np.any(class_map == 3):
        overlay = canvas.copy()
        overlay[class_map == 3] = (230, 45, 45)
        canvas = cv2.addWeighted(overlay, 0.52, canvas, 0.48, 0)

    if leaf_contour is not None and len(leaf_contour) >= 3:
        cv2.drawContours(canvas, [leaf_contour.astype(np.int32)], -1, (0, 210, 255), thick, cv2.LINE_AA)

    if summary_text:
        draw_label(canvas, summary_text, (16, 36), (30, 75, 45))

    return canvas
