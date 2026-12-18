"""Unit tests for ZIP naming, multi-sheet export, session cache, and black/white bg lesion extraction."""

from __future__ import annotations

import io
import zipfile

import cv2
import numpy as np
import openpyxl

from modules.lesion_profiler import analyze_lesion
from modules.stomata_analyzer import StomaMeasurement
from scripts.reorder_stomata_pose_labels import process_dataset_dir, reorder_pose_line
from utils import session_cache
from utils.exporter import (
    export_multi_task_zip,
    export_multisheet_excel_bytes,
    make_annotated_filename,
    records_to_dataframe,
)
from utils.visualizer import crop_stoma_zoom_pair, draw_stomata_overlay


def test_make_annotated_filename():
    used = set()
    assert make_annotated_filename("plate01.jpg", "cfu", used) == "plate01_CFU.png"
    assert make_annotated_filename("plate01.png", "cfu", used) == "plate01_2_CFU.png"
    assert make_annotated_filename("Xcc_D3.png#1", "halo", used) == "Xcc_D3_Halo.png"
    assert make_annotated_filename("leaf_a.tif", "lesion", used) == "leaf_a_Lesion.png"
    assert make_annotated_filename("sto_1.jpg", "stomata", used) == "sto_1_Stomata.png"


def test_multisheet_excel_and_zip_export():
    sheets = {
        "菌落計數 (CFU)": records_to_dataframe([{"樣本名稱": "A1", "估算總菌落數 (CFU)": 42}]),
        "抑菌圈測量": records_to_dataframe([{"樣本名稱": "B1", "抑菌圈外徑 (mm)": 21.5}]),
    }
    xlsx_bytes = export_multisheet_excel_bytes(sheets)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert set(wb.sheetnames) == {"菌落計數 (CFU)", "抑菌圈測量"}

    zip_bytes = export_multi_task_zip(
        sheets,
        [("A1_CFU.png", b"png1"), ("B1_Halo.png", b"png2")],
        prefix="all_rec",
    )
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "all_rec.xlsx" in names
        assert "csv/菌落計數 (CFU).csv" in names
        assert "csv/抑菌圈測量.csv" in names
        assert "annotated/A1_CFU.png" in names
        assert "annotated/B1_Halo.png" in names


def test_session_cache_roundtrip(tmp_path, monkeypatch):
    cache_dir = tmp_path / "session_records"
    meta_file = cache_dir / "records.json"
    monkeypatch.setattr(session_cache, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(session_cache, "META_FILE", meta_file)

    assert not session_cache.has_cached_records()
    records = {"cfu": [{"樣本名稱": "s1", "數值": 12}]}
    gallery = {"cfu": [("s1.png", b"fake-png-bytes")]}
    session_cache.save_records_cache(records, gallery)

    assert session_cache.has_cached_records()
    assert session_cache.cached_record_count() == 1
    loaded_r, loaded_g = session_cache.load_records_cache()
    assert loaded_r["cfu"][0]["樣本名稱"] == "s1"
    assert loaded_g["cfu"][0] == ("s1.png", b"fake-png-bytes")

    session_cache.clear_records_cache()
    assert not session_cache.has_cached_records()


def test_lesion_solid_black_bg_extraction():
    img = np.full((320, 320, 3), (12, 12, 12), dtype=np.uint8)
    cv2.ellipse(img, (160, 160), (70, 110), 0, 0, 360, (55, 145, 62), -1)
    cv2.circle(img, (150, 145), 25, (215, 195, 55), -1)  # chlorosis
    cv2.circle(img, (150, 145), 10, (75, 52, 38), -1)  # necrosis

    res = analyze_lesion(img, use_yolo_leaf=False)
    assert res.leaf_area_px > 18000
    assert res.chlorosis_pct > 2.0
    assert res.necrosis_pct > 0.5


def test_stomata_overlay_and_zoom_crop():
    img = np.full((300, 300, 3), (140, 170, 70), dtype=np.uint8)
    m = StomaMeasurement(
        index=1,
        bbox=(120, 120, 150, 145),
        conf=0.92,
        length_p1=(124.0, 132.0),
        length_p2=(146.0, 132.0),
        width_p1=(135.0, 127.0),
        width_p2=(135.0, 137.0),
        length_px=22.0,
        width_px=10.0,
        aperture_ratio=10.0 / 22.0,
    )
    for mode in ("none", "index", "full"):
        out = draw_stomata_overlay(img, [m], summary_text="Stomata: 1", label_mode=mode, show_boxes=False)
        assert out.shape == img.shape
    orig_z, ann_z = crop_stoma_zoom_pair(img, m, out_size=240)
    assert orig_z.shape == (240, 240, 3)
    assert ann_z.shape == (240, 240, 3)
    assert not np.array_equal(orig_z, ann_z)


def test_reorder_stomata_pose_labels(tmp_path):
    # Short axis given first (bottom->top), Long axis given second (right->left)
    raw = "0 0.50 0.50 0.10 0.08 0.50 0.53 2 0.50 0.47 2 0.54 0.50 2 0.46 0.50 2"
    out = reorder_pose_line(raw)
    toks = out.split()
    assert len(toks) == 17
    # Long axis (dx=0.08) becomes slots 0,1 with smaller x (0.46) first -> (0.46, 0.50) then (0.54, 0.50)
    assert abs(float(toks[5]) - 0.46) < 1e-5
    assert abs(float(toks[8]) - 0.54) < 1e-5
    # Short axis (dy=0.06) becomes slots 2,3 with smaller y (0.47) first -> (0.50, 0.47) then (0.50, 0.53)
    assert abs(float(toks[12]) - 0.47) < 1e-5
    assert abs(float(toks[15]) - 0.53) < 1e-5

    lbl_dir = tmp_path / "train" / "labels"
    lbl_dir.mkdir(parents=True)
    f = lbl_dir / "img1.txt"
    f.write_text(raw + "\n", encoding="utf-8")
    n_files, n_lines = process_dataset_dir(tmp_path)
    assert n_files == 1 and n_lines == 1
    assert f.read_text(encoding="utf-8").strip() == out


def test_i18n_keys_and_page_labels_complete():
    from utils.i18n import COL_EN_MAP, COL_ZH_MAP, PAGE_LABELS_I18N, TRANSLATIONS, tr

    assert set(TRANSLATIONS["zh"].keys()) == set(TRANSLATIONS["en"].keys())
    assert set(PAGE_LABELS_I18N["zh"].keys()) == set(PAGE_LABELS_I18N["en"].keys())
    assert len(COL_EN_MAP) == len(COL_ZH_MAP)
    assert tr("set_lang_sub", "en") == "Interface Language"
    assert tr("set_lang_sub", "zh") == "介面語言 (Language)"


def test_i18n_dataframe_translation_roundtrip():
    from modules.halo_meter import SOURCE_TYPE_LABELS
    from utils.i18n import COL_EN_MAP, reverse_translate_records_df, translate_dataframe

    canonical = records_to_dataframe(
        [
            {
                "樣本名稱": "plate_01",
                "分析項目": "抑菌圈測量",
                "中央來源類型": SOURCE_TYPE_LABELS["disc"],
                "抑菌圈外徑 (mm)": 24.5,
                "比例尺設定": "0.14060 mm/px",
                "當次參數設定": "conf=0.35",
            }
        ]
    )
    en_df = translate_dataframe(canonical, "en")
    assert "Sample" in en_df.columns
    assert "Assay" in en_df.columns
    assert "Outer Diameter (mm)" in en_df.columns
    assert en_df.loc[0, "Assay"] == "Inhibition Zone"
    assert en_df.loc[0, "Source Type"] == "Filter Paper Disc"

    en_df.loc[0, "Sample"] = "plate_01_edited"
    back = reverse_translate_records_df(en_df, "en")
    assert list(back.columns) == list(canonical.columns)
    assert back.loc[0, "樣本名稱"] == "plate_01_edited"
    assert back.loc[0, "分析項目"] == "抑菌圈測量"
    assert back.loc[0, "中央來源類型"] == SOURCE_TYPE_LABELS["disc"]
    assert back.loc[0, "抑菌圈外徑 (mm)"] == 24.5
    assert "樣本名稱" in COL_EN_MAP
