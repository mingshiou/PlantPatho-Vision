"""Task 1: CFU Colony Counter (YOLOv8n detect + merged colony geometric estimation)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from modules.calibration import ScaleCalibration
from modules.yolo_loader import load_yolo_model

WEIGHT_PATH = Path("weights/cfu_yolov8n.pt")


def get_status() -> Dict[str, str]:
    """Check whether the CFU detection model weight file is installed."""
    exists = WEIGHT_PATH.exists()
    return {
        "task": "菌落計數 (CFU Counting)",
        "weight_path": str(WEIGHT_PATH),
        "ready": "true" if exists else "false",
        "message": (
            "權重檔已就緒，可進行菌落偵測與計數。"
            if exists
            else f"尚未偵測到權重檔 `{WEIGHT_PATH}`。請完成標註與訓練後放入 `weights/`。"
        ),
    }


@dataclass
class ColonyDetection:
    index: int
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    area_px: float
    est_count: int = 1
    is_merged: bool = False


@dataclass
class CFUResult:
    raw_box_count: int
    estimated_cfu_count: int
    merged_box_count: int
    detections: List[ColonyDetection]
    median_box_area_px: float
    mean_conf: float
    dish_circle: Optional[Tuple[int, int, int]] = None
    plated_volume_ul: Optional[float] = None
    dilution_factor: Optional[float] = None
    cfu_per_ml: Optional[float] = None

    def to_record(self, sample_name: str) -> Dict:
        return {
            "樣本名稱": sample_name,
            "分析項目": "菌落計數 (CFU)",
            "偵測框數": self.raw_box_count,
            "估算總菌落數 (CFU)": self.estimated_cfu_count,
            "融合菌落框數": self.merged_box_count,
            "平均信心度": round(self.mean_conf, 3),
            "塗盤體積 (μL)": round(self.plated_volume_ul, 2) if self.plated_volume_ul is not None else None,
            "稀釋倍數": float(self.dilution_factor) if self.dilution_factor is not None else None,
            "原液濃度 (CFU/mL)": float(self.cfu_per_ml) if self.cfu_per_ml is not None else None,
        }


def compute_cfu_per_ml(
    colony_count: int,
    plated_volume_ul: Optional[float],
    dilution_factor: Optional[float],
) -> Optional[float]:
    """Compute stock concentration (CFU/mL) from plate count, plated volume (μL), and dilution factor."""
    if plated_volume_ul is None or dilution_factor is None:
        return None
    if plated_volume_ul <= 0 or dilution_factor <= 0:
        return None
    return float(colony_count) * (1000.0 / float(plated_volume_ul)) * float(dilution_factor)


def _estimate_merged_count(img_rgb: np.ndarray, x1: int, y1: int, x2: int, y2: int, median_area: float) -> int:
    """Estimate colony count inside an oversized merged bounding box via convex hull / foreground area."""
    box_area = float((x2 - x1) * (y2 - y1))
    if median_area <= 0:
        return 2
    ratio_est = max(2, int(round(box_area / median_area)))
    crop = img_rgb[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
    if crop.size == 0:
        return ratio_est

    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    # Estimate background from border pixels of the bounding box
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_val = float(np.median(border))
    diff = np.abs(gray.astype(np.float32) - bg_val).astype(np.uint8)
    _, bw = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return ratio_est

    hull_area = 0.0
    for cnt in contours:
        if cv2.contourArea(cnt) >= 9.0:
            hull = cv2.convexHull(cnt)
            hull_area += float(cv2.contourArea(hull))
    if hull_area <= 0:
        return ratio_est

    typical_colony_area = median_area * (math.pi / 4.0)
    hull_est = max(2, int(round(hull_area / max(1.0, typical_colony_area))))
    return max(2, min(hull_est, ratio_est + 2, 30))


def analyze_cfu(
    img_rgb: np.ndarray,
    calibration: Optional[ScaleCalibration] = None,
    weight_path: str | Path = WEIGHT_PATH,
    conf: float = 0.25,
    iou: float = 0.45,
    max_det: int = 500,
    imgsz: int = 640,
    filter_outside_dish: bool = True,
    estimate_merged: bool = True,
    merged_area_ratio: float = 2.5,
    plated_volume_ul: Optional[float] = None,
    dilution_factor: Optional[float] = None,
) -> CFUResult:
    """Detect and count CFU colonies using YOLOv8n with optional dish filtering & merged estimation."""
    model = load_yolo_model(str(weight_path))
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    pred = model.predict(
        bgr,
        conf=float(conf),
        iou=float(iou),
        max_det=int(max_det),
        imgsz=int(imgsz),
        verbose=False,
    )[0]

    dish_circle = calibration.dish_circle if calibration is not None else None
    raw_items: List[Tuple[int, int, int, int, float, float]] = []

    if pred.boxes is not None and len(pred.boxes) > 0:
        xyxy = pred.boxes.xyxy.cpu().numpy()
        confs = pred.boxes.conf.cpu().numpy()
        for box, c in zip(xyxy, confs):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            w_b = max(1, x2 - x1)
            h_b = max(1, y2 - y1)
            if filter_outside_dish and dish_circle is not None:
                cx_b = 0.5 * (x1 + x2)
                cy_b = 0.5 * (y1 + y2)
                if math.hypot(cx_b - dish_circle[0], cy_b - dish_circle[1]) > dish_circle[2] * 0.98:
                    continue
            raw_items.append((x1, y1, x2, y2, float(c), float(w_b * h_b)))

    # Sort top-to-bottom, left-to-right for readable numbering
    raw_items.sort(key=lambda item: (item[1] // 20, item[0]))

    areas = [item[5] for item in raw_items]
    median_area = float(np.median(areas)) if len(areas) >= 4 else (float(np.mean(areas)) if areas else 0.0)

    detections: List[ColonyDetection] = []
    merged_count = 0
    total_est = 0
    for idx, (x1, y1, x2, y2, c, area_px) in enumerate(raw_items, start=1):
        is_merged = bool(estimate_merged and median_area > 0 and area_px >= merged_area_ratio * median_area)
        est = _estimate_merged_count(img_rgb, x1, y1, x2, y2, median_area) if is_merged else 1
        if is_merged:
            merged_count += 1
        total_est += est
        detections.append(
            ColonyDetection(
                index=idx,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                conf=c,
                area_px=area_px,
                est_count=est,
                is_merged=is_merged,
            )
        )

    mean_conf = float(np.mean([d.conf for d in detections])) if detections else 0.0
    res = CFUResult(
        raw_box_count=len(detections),
        estimated_cfu_count=total_est,
        merged_box_count=merged_count,
        detections=detections,
        median_box_area_px=median_area,
        mean_conf=mean_conf,
        dish_circle=dish_circle,
    )

    if plated_volume_ul is not None and dilution_factor is not None:
        conc = compute_cfu_per_ml(total_est, plated_volume_ul, dilution_factor)
        if conc is not None:
            res.plated_volume_ul = float(plated_volume_ul)
            res.dilution_factor = float(dilution_factor)
            res.cfu_per_ml = conc

    return res
