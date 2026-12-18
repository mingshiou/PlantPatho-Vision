"""Task 6: Stomatal Aperture Measurement (YOLOv8-pose 4-keypoint detection)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from modules.calibration import ScaleCalibration
from modules.yolo_loader import load_yolo_model

WEIGHT_PATH = Path("weights/stomata_pose.pt")


def get_status() -> Dict[str, str]:
    """Check whether the Stomata pose model weight file is installed."""
    exists = WEIGHT_PATH.exists()
    return {
        "task": "氣孔開閉狀態量化 (Stomatal Aperture)",
        "weight_path": str(WEIGHT_PATH),
        "ready": "true" if exists else "false",
        "message": (
            "權重檔已就緒，可進行氣孔長短軸與開閉比量測。"
            if exists
            else f"尚未偵測到權重檔 `{WEIGHT_PATH}`。請完成 4 關鍵點標註與訓練後放入 `weights/`。"
        ),
    }


@dataclass
class StomaMeasurement:
    index: int
    bbox: Tuple[int, int, int, int]
    conf: float
    length_p1: Tuple[float, float]
    length_p2: Tuple[float, float]
    width_p1: Tuple[float, float]
    width_p2: Tuple[float, float]
    length_px: float
    width_px: float
    aperture_ratio: float  # W / L
    length_um: Optional[float] = None
    width_um: Optional[float] = None


@dataclass
class StomataResult:
    count: int
    measurements: List[StomaMeasurement]
    mean_length_px: float
    mean_width_px: float
    mean_aperture_ratio: float
    std_aperture_ratio: float
    mean_length_um: Optional[float] = None
    mean_width_um: Optional[float] = None

    def to_record(self, sample_name: str) -> Dict:
        return {
            "樣本名稱": sample_name,
            "分析項目": "氣孔開閉狀態量化",
            "有效氣孔數": self.count,
            "平均長軸 L (px)": round(self.mean_length_px, 2),
            "平均短軸 W (px)": round(self.mean_width_px, 2),
            "平均長軸 L (μm)": round(self.mean_length_um, 2) if self.mean_length_um is not None else None,
            "平均短軸 W (μm)": round(self.mean_width_um, 2) if self.mean_width_um is not None else None,
            "平均開閉比 (W/L)": round(self.mean_aperture_ratio, 4),
            "開閉比標準差": round(self.std_aperture_ratio, 4),
        }

    def to_detail_dataframe(self, sample_name: str) -> pd.DataFrame:
        rows = []
        for m in self.measurements:
            rows.append(
                {
                    "樣本名稱": sample_name,
                    "氣孔編號": m.index,
                    "信心度": round(m.conf, 3),
                    "長軸 L (px)": round(m.length_px, 2),
                    "短軸 W (px)": round(m.width_px, 2),
                    "長軸 L (μm)": round(m.length_um, 2) if m.length_um is not None else None,
                    "短軸 W (μm)": round(m.width_um, 2) if m.width_um is not None else None,
                    "開閉比 (W/L)": round(m.aperture_ratio, 4),
                }
            )
        return pd.DataFrame(rows)


def _segments_intersect(
    a1: Tuple[float, float],
    a2: Tuple[float, float],
    b1: Tuple[float, float],
    b2: Tuple[float, float],
) -> bool:
    """Return True if closed line segments a1-a2 and b1-b2 properly intersect."""

    def _ccw(p1: Tuple[float, float], p2: Tuple[float, float], p3: Tuple[float, float]) -> float:
        return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    d1 = _ccw(b1, b2, a1)
    d2 = _ccw(b1, b2, a2)
    d3 = _ccw(a1, a2, b1)
    d4 = _ccw(a1, a2, b2)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def _pair_axes(
    pts: Sequence[Tuple[float, float]],
    axis_mode: str = "01_23",
) -> Tuple[Tuple[Tuple[float, float], Tuple[float, float]], Tuple[Tuple[float, float], Tuple[float, float]]]:
    """
    Pair 4 keypoints into (length_pair, width_pair).

    - "01_23": assumes points (0, 1) and (2, 3) are the two axes.
    - "02_13": assumes points (0, 2) and (1, 3) are the two axes.
    - "auto": selects the intersecting diagonal pair (order-independent for any 4-point annotation).
    """
    if axis_mode == "01_23":
        pair_a = (pts[0], pts[1])
        pair_b = (pts[2], pts[3])
    elif axis_mode == "02_13":
        pair_a = (pts[0], pts[2])
        pair_b = (pts[1], pts[3])
    else:
        candidates = [
            ((0, 1), (2, 3)),
            ((0, 2), (1, 3)),
            ((0, 3), (1, 2)),
        ]
        chosen = None
        for (i1, i2), (j1, j2) in candidates:
            if _segments_intersect(pts[i1], pts[i2], pts[j1], pts[j2]):
                chosen = ((pts[i1], pts[i2]), (pts[j1], pts[j2]))
                break
        if chosen is None:
            # Fallback to the pair whose midpoints are closest to each other
            best_mid_dist = 1e18
            for (i1, i2), (j1, j2) in candidates:
                mx1 = 0.5 * (pts[i1][0] + pts[i2][0])
                my1 = 0.5 * (pts[i1][1] + pts[i2][1])
                mx2 = 0.5 * (pts[j1][0] + pts[j2][0])
                my2 = 0.5 * (pts[j1][1] + pts[j2][1])
                md = math.hypot(mx1 - mx2, my1 - my2)
                if md < best_mid_dist:
                    best_mid_dist = md
                    chosen = ((pts[i1], pts[i2]), (pts[j1], pts[j2]))
        pair_a, pair_b = chosen  # type: ignore[misc]

    len_a = math.hypot(pair_a[1][0] - pair_a[0][0], pair_a[1][1] - pair_a[0][1])
    len_b = math.hypot(pair_b[1][0] - pair_b[0][0], pair_b[1][1] - pair_b[0][1])
    if len_a >= len_b:
        return pair_a, pair_b
    return pair_b, pair_a


def analyze_stomata(
    img_rgb: np.ndarray,
    calibration: Optional[ScaleCalibration] = None,
    weight_path: str | Path = WEIGHT_PATH,
    conf: float = 0.35,
    iou: float = 0.45,
    kpt_conf_thresh: float = 0.25,
    axis_mode: str = "01_23",
    imgsz: int = 1024,
) -> StomataResult:
    """Detect stomata and measure length, width, and aperture ratio (W/L) from 4 keypoints."""
    model = load_yolo_model(str(weight_path))
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    pred = model.predict(
        bgr,
        conf=float(conf),
        iou=float(iou),
        max_det=300,
        imgsz=int(imgsz),
        verbose=False,
    )[0]

    raw_items: List[Tuple[Tuple[int, int, int, int], float, List[Tuple[float, float]]]] = []
    if pred.boxes is not None and pred.keypoints is not None and len(pred.boxes) > 0:
        xyxy = pred.boxes.xyxy.cpu().numpy()
        confs = pred.boxes.conf.cpu().numpy()
        kpts_data = pred.keypoints.data.cpu().numpy()  # (N, 4, 3) -> x, y, conf

        for box, c, kpts in zip(xyxy, confs, kpts_data):
            if len(kpts) < 4:
                continue
            # Check keypoint visibility/confidence if provided
            if kpts.shape[1] >= 3 and np.any(kpts[:4, 2] < float(kpt_conf_thresh)):
                continue
            pts = [(float(kpts[i, 0]), float(kpts[i, 1])) for i in range(4)]
            # Skip collapsed keypoints at (0, 0)
            if any(p[0] <= 0 and p[1] <= 0 for p in pts):
                continue
            b = (int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3])))
            raw_items.append((b, float(c), pts))

    raw_items.sort(key=lambda item: (item[0][1] // 30, item[0][0]))

    measurements: List[StomaMeasurement] = []
    for idx, (bbox, c, pts) in enumerate(raw_items, start=1):
        (lp1, lp2), (wp1, wp2) = _pair_axes(pts, axis_mode=axis_mode)
        length_px = math.hypot(lp2[0] - lp1[0], lp2[1] - lp1[1])
        width_px = math.hypot(wp2[0] - wp1[0], wp2[1] - wp1[1])
        if length_px < 1.0:
            continue
        ratio = width_px / length_px

        length_um = None
        width_um = None
        if calibration is not None and calibration.is_calibrated:
            l_val = calibration.px_to_length(length_px)
            w_val = calibration.px_to_length(width_px)
            if l_val is not None and w_val is not None:
                mult = 1000.0 if calibration.unit == "mm" else 1.0
                length_um = l_val * mult
                width_um = w_val * mult

        measurements.append(
            StomaMeasurement(
                index=idx,
                bbox=bbox,
                conf=c,
                length_p1=lp1,
                length_p2=lp2,
                width_p1=wp1,
                width_p2=wp2,
                length_px=length_px,
                width_px=width_px,
                aperture_ratio=ratio,
                length_um=length_um,
                width_um=width_um,
            )
        )

    if not measurements:
        return StomataResult(
            count=0,
            measurements=[],
            mean_length_px=0.0,
            mean_width_px=0.0,
            mean_aperture_ratio=0.0,
            std_aperture_ratio=0.0,
        )

    mean_l = float(np.mean([m.length_px for m in measurements]))
    mean_w = float(np.mean([m.width_px for m in measurements]))
    ratios = [m.aperture_ratio for m in measurements]
    mean_r = float(np.mean(ratios))
    std_r = float(np.std(ratios))

    um_l = [m.length_um for m in measurements if m.length_um is not None]
    um_w = [m.width_um for m in measurements if m.width_um is not None]

    return StomataResult(
        count=len(measurements),
        measurements=measurements,
        mean_length_px=mean_l,
        mean_width_px=mean_w,
        mean_aperture_ratio=mean_r,
        std_aperture_ratio=std_r,
        mean_length_um=float(np.mean(um_l)) if um_l else None,
        mean_width_um=float(np.mean(um_w)) if um_w else None,
    )
