"""Task 4: Lesion Area & Disease Severity Index (Hybrid: Leaf Extraction + HSV/CIELAB Color Segmentation).

Supports:
1. Leaf extraction via YOLOv8n-seg (`weights/leaf_yolov8n_seg.pt` or `lesion_yolov8n_seg.pt`)
   OR controlled white-background OpenCV leaf segmentation (works immediately without weights).
2. Mutually exclusive HSV + CIELAB (L*, a*, b*) pixel classification inside the leaf mask:
   - Necrosis (壞疽): dark/water-soaked (low L*), gray/bleached (low S), or brown (high a*)
   - Chlorosis (黃化): yellow Hue + high CIELAB b*
   - Healthy (健康葉肉): remaining leaf area
3. Customizable 0-5 Disease Severity Index (DSI) grading.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from modules.calibration import ScaleCalibration
from modules.yolo_loader import find_class_id, load_yolo_model

LEAF_WEIGHT_PATH = Path("weights/leaf_yolov8n_seg.pt")
LEGACY_WEIGHT_PATH = Path("weights/lesion_yolov8n_seg.pt")


def find_leaf_weight() -> Optional[Path]:
    """Return existing leaf segmentation weight path if available."""
    for p in (LEAF_WEIGHT_PATH, LEGACY_WEIGHT_PATH):
        if p.exists():
            return p
    return None


def get_status() -> Dict[str, str]:
    """Check whether a leaf segmentation weight file is installed."""
    w = find_leaf_weight()
    return {
        "task": "病斑面積與病害指數 (DSI)",
        "weight_path": str(w if w is not None else LEAF_WEIGHT_PATH),
        "ready": "true",  # White-background OpenCV + HSV/LAB mode works immediately
        "ai_ready": "true" if w is not None else "false",
        "message": (
            f"已偵測到 AI 切葉片權重 `{w}`，搭配 HSV/LAB 色彩分析可精準量化病徵（支援白底或黑底拍攝）。"
            if w is not None
            else "目前使用「純色背景自動切葉片 + HSV/LAB 色彩分析」模式；放入 `weights/leaf_yolov8n_seg.pt` 即可啟用 AI 切葉片。"
        ),
    }


@dataclass
class DSIGradeThresholds:
    """Customizable upper percentage bounds for Disease Severity grades 0-5."""

    g0_max: float = 0.0
    g1_max: float = 10.0
    g2_max: float = 25.0
    g3_max: float = 50.0
    g4_max: float = 75.0

    def validate(self) -> bool:
        bounds = [self.g0_max, self.g1_max, self.g2_max, self.g3_max, self.g4_max]
        return all(0.0 <= b <= 100.0 for b in bounds) and bounds == sorted(bounds)

    def classify(self, disease_pct: float) -> int:
        pct = float(disease_pct)
        if pct <= self.g0_max:
            return 0
        if pct <= self.g1_max:
            return 1
        if pct <= self.g2_max:
            return 2
        if pct <= self.g3_max:
            return 3
        if pct <= self.g4_max:
            return 4
        return 5


def compute_dsi(grades: Sequence[int], max_grade: int = 5) -> float:
    """Compute Disease Severity Index (%) = sum(grade) / (N * max_grade) * 100."""
    if not grades or max_grade <= 0:
        return 0.0
    return (sum(int(g) for g in grades) / (len(grades) * float(max_grade))) * 100.0


@dataclass
class LesionColorParams:
    """HSV / CIELAB thresholds for symptom segmentation inside leaf mask."""

    # White background removal (fallback when AI leaf mask is not used)
    bg_L_min: int = 195
    bg_S_max: int = 45
    keep_largest_leaf: bool = True

    # Necrosis (壞疽): dark / low-saturation bleached / brown-red
    necrosis_L_max: int = 92
    necrosis_S_max: int = 45
    necrosis_a_min: int = 131

    # Chlorosis (黃化): yellow Hue (OpenCV 0-179) + CIELAB b* yellow axis (0-255, 128=neutral)
    chlorosis_H_max: int = 33
    chlorosis_b_min: int = 140


@dataclass
class LesionResult:
    leaf_mask: np.ndarray  # uint8 0/255
    class_map: np.ndarray  # uint8 0=bg, 1=healthy, 2=chlorosis, 3=necrosis
    leaf_contour: Optional[np.ndarray]
    leaf_area_px: float
    healthy_area_px: float
    chlorosis_area_px: float
    necrosis_area_px: float
    chlorosis_pct: float
    necrosis_pct: float
    disease_pct: float
    severity_grade: int
    leaf_mode: str
    leaf_area_mm2: Optional[float] = None
    chlorosis_area_mm2: Optional[float] = None
    necrosis_area_mm2: Optional[float] = None

    def to_record(self, sample_name: str) -> Dict:
        return {
            "樣本名稱": sample_name,
            "分析項目": "病斑面積與病害指數 (DSI)",
            "切葉方式": self.leaf_mode,
            "葉片總面積 (px²)": round(self.leaf_area_px, 1),
            "葉片總面積 (mm²)": round(self.leaf_area_mm2, 2) if self.leaf_area_mm2 is not None else None,
            "黃化面積 (%)": round(self.chlorosis_pct, 2),
            "壞疽面積 (%)": round(self.necrosis_pct, 2),
            "總病害佔比 (%)": round(self.disease_pct, 2),
            "嚴重度等級 (0-5)": self.severity_grade,
        }


def _extract_leaf_mask_solid_bg(
    img_rgb: np.ndarray,
    bg_L_min: int = 195,
    bg_S_max: int = 45,
    keep_largest_only: bool = True,
) -> np.ndarray:
    """Segment leaf foreground from controlled solid background (white or black) while filling interior holes."""
    h, w = img_rgb.shape[:2]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

    # Check border pixels to infer bright (white) vs dark (black) background
    border_l = np.concatenate(
        [lab[0, :, 0], lab[-1, :, 0], lab[:, 0, 0], lab[:, -1, 0]]
    )
    if float(np.median(border_l)) < 128.0:
        # Dark/black background
        bg_l_hi = max(35, 255 - int(bg_L_min))
        is_bg = (lab[:, :, 0] <= bg_l_hi) & (hsv[:, :, 1] <= int(bg_S_max) + 25)
    else:
        # Bright/white background
        is_bg = (lab[:, :, 0] >= int(bg_L_min)) & (hsv[:, :, 1] <= int(bg_S_max))
    fg = np.where(is_bg, 0, 255).astype(np.uint8)

    k_size = max(3, int(round(min(h, w) * 0.006)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros((h, w), dtype=np.uint8)

    min_leaf_area = float(h * w) * 0.005
    valid = [c for c in contours if cv2.contourArea(c) >= min_leaf_area]
    if not valid:
        valid = [max(contours, key=cv2.contourArea)]

    clean_mask = np.zeros((h, w), dtype=np.uint8)
    if keep_largest_only:
        largest = max(valid, key=cv2.contourArea)
        cv2.drawContours(clean_mask, [largest], -1, 255, -1)
    else:
        cv2.drawContours(clean_mask, valid, -1, 255, -1)
    return clean_mask


def _extract_leaf_mask_yolo(
    img_rgb: np.ndarray,
    weight_path: Path,
    conf: float = 0.35,
    iou: float = 0.45,
    keep_largest_only: bool = True,
) -> np.ndarray:
    """Segment leaf foreground using a single-class `leaf` YOLOv8n-seg model."""
    h, w = img_rgb.shape[:2]
    model = load_yolo_model(str(weight_path))
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    pred = model.predict(
        bgr,
        conf=float(conf),
        iou=float(iou),
        imgsz=640,
        retina_masks=True,
        verbose=False,
    )[0]

    if pred.masks is None or pred.boxes is None or len(pred.boxes) == 0:
        return np.zeros((h, w), dtype=np.uint8)

    leaf_cid = find_class_id(model.names, "leaf", fallback=None)
    cls_ids = pred.boxes.cls.cpu().numpy().astype(int)
    raw_masks = pred.masks.data.cpu().numpy()

    candidates = []
    for cid, m in zip(cls_ids, raw_masks):
        if leaf_cid is not None and cid != leaf_cid:
            continue
        if m.shape[0] != h or m.shape[1] != w:
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        bin_u8 = (m > 0.5).astype(np.uint8) * 255
        area = int(np.count_nonzero(bin_u8))
        if area > 16:
            candidates.append((area, bin_u8))

    if not candidates:
        return np.zeros((h, w), dtype=np.uint8)

    if keep_largest_only:
        return max(candidates, key=lambda item: item[0])[1]

    merged = np.zeros((h, w), dtype=np.uint8)
    for _, m in candidates:
        merged = cv2.bitwise_or(merged, m)
    return merged


def analyze_lesion(
    img_rgb: np.ndarray,
    calibration: Optional[ScaleCalibration] = None,
    color_params: Optional[LesionColorParams] = None,
    dsi_thresholds: Optional[DSIGradeThresholds] = None,
    use_yolo_leaf: bool = True,
    yolo_conf: float = 0.35,
    weight_path: Optional[str | Path] = None,
) -> LesionResult:
    """
    Segment leaf from background, then classify leaf pixels via HSV + CIELAB into:
    1 = healthy, 2 = chlorosis (黃化), 3 = necrosis (壞疽).
    """
    params = color_params or LesionColorParams()
    thresholds = dsi_thresholds or DSIGradeThresholds()

    w_path = Path(weight_path) if weight_path is not None else find_leaf_weight()
    if use_yolo_leaf and w_path is not None and w_path.exists():
        leaf_mask = _extract_leaf_mask_yolo(
            img_rgb, w_path, conf=yolo_conf, keep_largest_only=params.keep_largest_leaf
        )
        leaf_mode = f"AI 切葉片 ({w_path.name})"
    else:
        leaf_mask = _extract_leaf_mask_solid_bg(
            img_rgb,
            bg_L_min=params.bg_L_min,
            bg_S_max=params.bg_S_max,
            keep_largest_only=params.keep_largest_leaf,
        )
        leaf_mode = "純背景自動切葉片 (HSV/LAB)"

    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leaf_contour = max(contours, key=cv2.contourArea) if contours else None
    leaf_bool = leaf_mask > 0
    leaf_area_px = float(np.count_nonzero(leaf_bool))

    h, w = img_rgb.shape[:2]
    class_map = np.zeros((h, w), dtype=np.uint8)

    if leaf_area_px <= 0:
        return LesionResult(
            leaf_mask=leaf_mask,
            class_map=class_map,
            leaf_contour=None,
            leaf_area_px=0.0,
            healthy_area_px=0.0,
            chlorosis_area_px=0.0,
            necrosis_area_px=0.0,
            chlorosis_pct=0.0,
            necrosis_pct=0.0,
            disease_pct=0.0,
            severity_grade=0,
            leaf_mode=leaf_mode,
        )

    # Slight blur smooths pixel-level compression artifacts before color classification
    smooth_rgb = cv2.GaussianBlur(img_rgb, (3, 3), 0.6)
    hsv = cv2.cvtColor(smooth_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(smooth_rgb, cv2.COLOR_RGB2LAB)

    H = hsv[:, :, 0]
    S = hsv[:, :, 1]
    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]

    # 1. Necrosis: dark/water-soaked OR bleached gray OR reddish-brown necrotic tissue
    necrosis_mask = leaf_bool & (
        (L <= int(params.necrosis_L_max))
        | ((S <= int(params.necrosis_S_max)) & (L <= 235))
        | ((a >= int(params.necrosis_a_min)) & (L <= 185))
    )

    # 2. Chlorosis: non-necrotic leaf pixels with yellow hue & yellow b* value
    chlorosis_mask = (
        leaf_bool
        & (~necrosis_mask)
        & (H <= int(params.chlorosis_H_max))
        & (b >= int(params.chlorosis_b_min))
    )

    # 3. Healthy: remaining leaf pixels
    healthy_mask = leaf_bool & (~necrosis_mask) & (~chlorosis_mask)

    class_map[healthy_mask] = 1
    class_map[chlorosis_mask] = 2
    class_map[necrosis_mask] = 3

    healthy_px = float(np.count_nonzero(healthy_mask))
    chlorosis_px = float(np.count_nonzero(chlorosis_mask))
    necrosis_px = float(np.count_nonzero(necrosis_mask))

    chlorosis_pct = (chlorosis_px / leaf_area_px) * 100.0
    necrosis_pct = (necrosis_px / leaf_area_px) * 100.0
    disease_pct = ((chlorosis_px + necrosis_px) / leaf_area_px) * 100.0
    grade = thresholds.classify(disease_pct)

    res = LesionResult(
        leaf_mask=leaf_mask,
        class_map=class_map,
        leaf_contour=leaf_contour,
        leaf_area_px=leaf_area_px,
        healthy_area_px=healthy_px,
        chlorosis_area_px=chlorosis_px,
        necrosis_area_px=necrosis_px,
        chlorosis_pct=chlorosis_pct,
        necrosis_pct=necrosis_pct,
        disease_pct=disease_pct,
        severity_grade=grade,
        leaf_mode=leaf_mode,
    )

    if calibration is not None and calibration.is_calibrated:
        mult = 0.000001 if calibration.unit == "μm" else 1.0  # convert μm² to mm² if needed
        la = calibration.px2_to_area(leaf_area_px)
        ca = calibration.px2_to_area(chlorosis_px)
        na = calibration.px2_to_area(necrosis_px)
        res.leaf_area_mm2 = la * mult if la is not None else None
        res.chlorosis_area_mm2 = ca * mult if ca is not None else None
        res.necrosis_area_mm2 = na * mult if na is not None else None

    return res
