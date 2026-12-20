"""Integration and unit tests for YOLO-powered modules (CFU, Halo-seg, Stomata-pose)."""

from __future__ import annotations

import math

import numpy as np

from modules.calibration import calibrate_from_dish, calibrate_from_two_points
from modules.cfu_counter import (
    WEIGHT_PATH as CFU_WEIGHT,
    analyze_cfu,
    compute_cfu_per_ml,
    get_status as cfu_status,
)
from modules.halo_meter import WEIGHT_PATH as HALO_WEIGHT, analyze_halo_yolo, get_yolo_status
from modules.stomata_analyzer import (
    WEIGHT_PATH as STOMATA_WEIGHT,
    _pair_axes,
    analyze_stomata,
    get_status as stomata_status,
)
from modules.lesion_profiler import (
    LEAF_WEIGHT_PATH,
    DSIGradeThresholds,
    analyze_lesion,
    get_status as lesion_status,
)
from utils.demo_samples import make_demo_halo_image, make_demo_leaf_image


def test_weight_files_detected_and_loadable():
    assert CFU_WEIGHT.exists()
    assert HALO_WEIGHT.exists()
    assert STOMATA_WEIGHT.exists()
    assert LEAF_WEIGHT_PATH.exists()
    assert cfu_status()["ready"] == "true"
    assert get_yolo_status()["ready"] == "true"
    assert stomata_status()["ready"] == "true"
    assert lesion_status()["ai_ready"] == "true"


def test_cfu_inference_pipeline_runs_cleanly():
    img = np.full((640, 640, 3), 210, dtype=np.uint8)
    cal = calibrate_from_dish((320, 320, 280), dish_diameter_mm=90.0)
    res = analyze_cfu(img, calibration=cal, conf=0.25)
    assert res.raw_box_count >= 0
    assert res.estimated_cfu_count >= res.raw_box_count
    assert res.dish_circle == (320, 320, 280)
    rec = res.to_record("blank_plate")
    assert rec["分析項目"] == "菌落計數 (CFU)"
    assert rec["原液濃度 (CFU/mL)"] is None

    # Volume + dilution factor -> CFU/mL conversion (e.g., 100 uL of 10^-7)
    assert abs(compute_cfu_per_ml(120, 100.0, 1e7) - 1.2e10) < 1e-3
    assert abs(compute_cfu_per_ml(120, 100.0, 200.0) - 2.4e5) < 1e-3
    assert compute_cfu_per_ml(120, 0.0, 1e7) is None

    res_dil = analyze_cfu(img, calibration=cal, conf=0.25, plated_volume_ul=100.0, dilution_factor=1e7)
    assert res_dil.plated_volume_ul == 100.0
    assert res_dil.dilution_factor == 1e7
    assert res_dil.cfu_per_ml == compute_cfu_per_ml(res_dil.estimated_cfu_count, 100.0, 1e7)
    rec_dil = res_dil.to_record("dil_plate")
    assert rec_dil["塗盤體積 (μL)"] == 100.0
    assert rec_dil["稀釋倍數"] == 1e7
    assert isinstance(rec_dil["原液濃度 (CFU/mL)"], float)


def test_halo_yolo_on_synthetic_plate():
    img = make_demo_halo_image(source_type="colony", size=640)
    cal = calibrate_from_dish((320, 320, 281), dish_diameter_mm=90.0)
    results = analyze_halo_yolo(img, calibration=cal, conf=0.20)
    assert isinstance(results, list)


def test_stomata_axis_pairing_order_independent():
    # Diamond-like stomata endpoints: L=(0,0)-(20,0), W=(10,-4)-(10,4)
    p_l1, p_l2 = (0.0, 0.0), (20.0, 0.0)
    p_w1, p_w2 = (10.0, -4.0), (10.0, 4.0)

    for perm in [
        [p_l1, p_l2, p_w1, p_w2],
        [p_l2, p_l1, p_w2, p_w1],
    ]:
        (la, lb), (wa, wb) = _pair_axes(perm, axis_mode="01_23")
        l_len = math.hypot(lb[0] - la[0], lb[1] - la[1])
        w_len = math.hypot(wb[0] - wa[0], wb[1] - wa[1])
        assert abs(l_len - 20.0) < 1e-6
        assert abs(w_len - 8.0) < 1e-6


def test_stomata_inference_pipeline_runs_cleanly():
    img = np.full((640, 640, 3), 120, dtype=np.uint8)
    cal = calibrate_from_two_points((0, 0), (100, 0), real_length=50.0, unit="μm")
    res = analyze_stomata(img, calibration=cal, conf=0.35)
    assert res.count >= 0
    rec = res.to_record("stomata_test")
    assert rec["分析項目"] == "氣孔開閉狀態量化"


def test_lesion_hybrid_white_bg_hsv_lab():
    img = make_demo_leaf_image(size=512)
    cal = calibrate_from_two_points((382, 484), (482, 484), real_length=20.0, unit="mm")
    cfg = DSIGradeThresholds(g0_max=0.0, g1_max=10.0, g2_max=25.0, g3_max=50.0, g4_max=75.0)
    res = analyze_lesion(img, calibration=cal, dsi_thresholds=cfg, use_yolo_leaf=False)

    assert res.leaf_area_px > 20000
    assert res.chlorosis_pct > 2.0
    assert res.necrosis_pct > 0.5
    assert abs(res.disease_pct - (res.chlorosis_pct + res.necrosis_pct)) < 1e-6
    assert res.severity_grade == cfg.classify(res.disease_pct)
    assert res.leaf_area_mm2 is not None and res.leaf_area_mm2 > 0
    rec = res.to_record("leaf_demo")
    assert rec["嚴重度等級 (0-5)"] == res.severity_grade


def test_lesion_hybrid_yolo_leaf_hsv_lab():
    img = make_demo_leaf_image(size=512)
    cal = calibrate_from_two_points((382, 484), (482, 484), real_length=20.0, unit="mm")
    res = analyze_lesion(img, calibration=cal, use_yolo_leaf=True, yolo_conf=0.25)
    assert res.leaf_mode == "AI 切葉片 (leaf_yolov8n_seg.pt)"
    assert res.leaf_area_px > 20000
    assert res.chlorosis_pct > 2.0
    assert res.necrosis_pct > 0.5
