"""Unit tests for PlantPatho-Vision Phase 1 calibration, CV algorithms, and exporters."""

from __future__ import annotations

import io
import math
import zipfile

import cv2
import numpy as np
import pandas as pd

from modules.calibration import (
    calibrate_from_dish,
    calibrate_from_two_points,
    detect_petri_dish,
)
from modules.callose_counter import analyze_callose
from modules.halo_meter import analyze_halo
from modules.lesion_profiler import DSIGradeThresholds, compute_dsi
from modules.mycelium_growth import analyze_mycelium
from utils.demo_samples import (
    make_demo_callose_image,
    make_demo_halo_image,
    make_demo_mycelium_image,
)
from utils.exporter import (
    export_bundle_zip,
    export_csv_bytes,
    export_excel_bytes,
    records_to_dataframe,
)
from utils.image_io import encode_png_bytes, load_image_from_bytes


def test_petri_dish_detection_and_calibration():
    img = make_demo_halo_image(source_type="disc", size=640)
    circle = detect_petri_dish(img)
    assert circle is not None
    cx, cy, r = circle
    assert abs(cx - 320) <= 10
    assert abs(cy - 320) <= 10
    assert abs(r - int(640 * 0.44)) <= 12

    cal = calibrate_from_dish(circle, dish_diameter_mm=90.0)
    assert cal.is_calibrated
    assert abs(cal.px_to_length(2 * r) - 90.0) < 1e-6


def test_two_point_calibration():
    cal = calibrate_from_two_points((100, 50), (200, 50), real_length=50.0, unit="μm")
    assert cal.is_calibrated
    assert cal.unit == "μm"
    assert abs(cal.px_to_length(100.0) - 50.0) < 1e-6
    assert abs(cal.px2_to_area(100.0 * 100.0) - 2500.0) < 1e-4


def test_halo_meter_all_three_source_types():
    for src in ("disc", "well", "colony"):
        img = make_demo_halo_image(source_type=src, size=640)
        circle = detect_petri_dish(img)
        assert circle is not None
        cal = calibrate_from_dish(circle, dish_diameter_mm=90.0)

        res = analyze_halo(img, calibration=cal, source_type=src)
        # Synthetic halo radius is 0.19 * 640 = 121.6 px -> diameter ~243.2 px
        assert abs(res.outer_diameter_px - 243.2) < 28.0
        assert res.outer_diameter_mm is not None
        assert res.net_inhibition_area_mm2 is not None
        assert res.net_inhibition_area_mm2 > 0
        assert res.halo_width_mm is not None and res.halo_width_mm > 5.0
        rec = res.to_record(f"sample_{src}")
        assert rec["樣本名稱"] == f"sample_{src}"

    # Verify fixed diameter override for disc
    img_disc = make_demo_halo_image(source_type="disc", size=640)
    cal = calibrate_from_dish((320, 320, 282), dish_diameter_mm=90.0)
    res_fixed = analyze_halo(img_disc, calibration=cal, source_type="disc", known_center_diameter_mm=6.0)
    assert abs(res_fixed.center_diameter_mm - 6.0) < 1e-3


def test_mycelium_growth_and_inhibition_rate():
    img = make_demo_mycelium_image(size=640)
    circle = detect_petri_dish(img)
    assert circle is not None
    cal = calibrate_from_dish(circle, dish_diameter_mm=90.0)

    res = analyze_mycelium(img, calibration=cal, sensitivity=0.55, control_diameter_mm=70.0)
    # Synthetic mycelium average radius ~0.21 * 640 = 134.4 px -> diameter ~268.8 px
    assert abs(res.eq_diameter_px - 268.8) < 35.0
    assert res.eq_diameter_mm is not None
    assert res.area_mm2 is not None and res.area_mm2 > 0
    assert res.inhibition_rate_pct is not None
    assert 0.0 < res.inhibition_rate_pct < 80.0


def test_callose_foci_filters_vein_and_counts_spots():
    img = make_demo_callose_image(size=512)
    cal = calibrate_from_two_points((382, 484), (482, 484), real_length=100.0, unit="μm")
    res = analyze_callose(img, calibration=cal)
    # 18 circular spots planted; vein segments should be rejected or suppressed
    assert 12 <= res.count <= 22
    assert res.mean_diameter_um is not None and res.mean_diameter_um > 0
    assert res.density_per_mm2 is not None and res.density_per_mm2 > 0


def test_dsi_custom_thresholds():
    cfg = DSIGradeThresholds(g0_max=0.0, g1_max=5.0, g2_max=15.0, g3_max=35.0, g4_max=65.0)
    assert cfg.validate()
    grades = [cfg.classify(p) for p in [0.0, 3.0, 12.0, 30.0, 50.0, 80.0]]
    assert grades == [0, 1, 2, 3, 4, 5]
    dsi = compute_dsi(grades)
    assert abs(dsi - ((0 + 1 + 2 + 3 + 4 + 5) / 30.0 * 100.0)) < 1e-6


def test_image_io_and_exporters():
    # 16-bit grayscale TIFF round-trip normalization
    arr16 = (np.linspace(0, 65535, 64 * 64, dtype=np.uint16)).reshape(64, 64)
    ok, tiff_buf = cv2.imencode(".tiff", arr16)
    assert ok
    rgb = load_image_from_bytes(tiff_buf.tobytes())
    assert rgb.dtype == np.uint8
    assert rgb.shape == (64, 64, 3)

    df = records_to_dataframe([{"樣本名稱": "A1", "數值": 12.3}, {"樣本名稱": "B1", "數值": 45.6}])
    csv_bytes = export_csv_bytes(df)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")

    xlsx_bytes = export_excel_bytes(df)
    read_back = pd.read_excel(io.BytesIO(xlsx_bytes))
    assert list(read_back["樣本名稱"]) == ["A1", "B1"]

    png_bytes = encode_png_bytes(rgb)
    zip_bytes = export_bundle_zip(df, [("001_A1.png", png_bytes)], prefix="test")
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "test.csv" in names
        assert "test.xlsx" in names
        assert "annotated/001_A1.png" in names
