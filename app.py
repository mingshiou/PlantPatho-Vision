"""PlantPatho-Vision — 植病研究智慧影像分析與表型量化平台 (Streamlit Local Web App)."""

from __future__ import annotations

import hashlib
import importlib
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from modules import (
    callose_counter,
    cfu_counter,
    halo_meter,
    lesion_profiler,
    mycelium_growth,
    stomata_analyzer,
)
from modules.calibration import (
    ScaleCalibration,
    calibrate_from_dish,
    calibrate_from_two_points,
    detect_petri_dish,
)
from utils.exporter import (
    export_bundle_zip,
    export_csv_bytes,
    export_excel_bytes,
    export_multi_task_zip,
    export_multisheet_excel_bytes,
    make_annotated_filename,
    records_to_dataframe,
)
import utils.i18n as _i18n_mod

_i18n_file = getattr(_i18n_mod, "__file__", None)
if _i18n_file:
    _i18n_mtime = Path(_i18n_file).stat().st_mtime
    if getattr(_i18n_mod, "_LOADED_MTIME", None) != _i18n_mtime:
        _i18n_mod = importlib.reload(_i18n_mod)
        _i18n_mod._LOADED_MTIME = _i18n_mtime

from utils.i18n import (
    get_lang,
    get_page_labels,
    page_label,
    reverse_translate_records_df,
    tr,
    translate_dataframe,
)
from utils.image_io import encode_png_bytes, load_image_from_bytes, resize_for_display
from utils.session_cache import (
    cached_record_count,
    clear_records_cache,
    has_cached_records,
    load_records_cache,
    save_records_cache,
)
from utils.ui_theme import inject_theme_css
from utils.visualizer import (
    crop_stoma_zoom_pair,
    draw_calibration_overlay,
    draw_callose_overlay,
    draw_cfu_overlay,
    draw_halo_overlay,
    draw_lesion_overlay,
    draw_multi_halo_overlay,
    draw_mycelium_overlay,
    draw_stomata_overlay,
)

try:
    from streamlit_image_coordinates import streamlit_image_coordinates

    HAS_IMG_COORDS = True
except ImportError:
    HAS_IMG_COORDS = False


st.set_page_config(
    page_title="PlantPatho-Vision",
    page_icon="🌿",
    layout="wide",
)

APP_VERSION = "v1.0.0"
APP_AUTHOR = "MingShiou"
TASK_ORDER = ["cfu", "halo", "mycelium", "lesion", "callose", "stomata"]
PAGE_LABELS: Dict[str, str] = get_page_labels("zh")


def _init_session_state() -> None:
    if "lang" not in st.session_state:
        st.session_state["lang"] = "zh"
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "home"
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False
    if "records_by_task" not in st.session_state:
        st.session_state["records_by_task"] = {k: [] for k in TASK_ORDER}
    if "gallery_by_task" not in st.session_state:
        st.session_state["gallery_by_task"] = {k: [] for k in TASK_ORDER}
    if "workspaces" not in st.session_state:
        st.session_state["workspaces"] = {k: {} for k in TASK_ORDER}
    if "two_point_clicks" not in st.session_state:
        st.session_state["two_point_clicks"] = {}
    if "center_hint" not in st.session_state:
        st.session_state["center_hint"] = {}
    if "shared_calibration" not in st.session_state:
        st.session_state["shared_calibration"] = None
    if "dsi_thresholds" not in st.session_state:
        st.session_state["dsi_thresholds"] = lesion_profiler.DSIGradeThresholds()
    if "pending_dialog" not in st.session_state:
        st.session_state["pending_dialog"] = None
    if "cache_banner_dismissed" not in st.session_state:
        st.session_state["cache_banner_dismissed"] = False


def _sanitize_widget_state(key: str, valid_options: List, default_val) -> None:
    """Reset stale localized widget values safely when switching UI language."""
    if key in st.session_state and st.session_state[key] not in valid_options:
        st.session_state[key] = default_val


def _total_record_count() -> int:
    return sum(len(v) for v in st.session_state["records_by_task"].values())


def _is_page_dirty(page_key: str) -> bool:
    if page_key not in TASK_ORDER:
        return False
    ws = st.session_state["workspaces"].get(page_key, {})
    return bool(ws.get("single_dirty") or ws.get("batch_dirty"))


def _sync_cache() -> None:
    save_records_cache(
        st.session_state["records_by_task"],
        st.session_state["gallery_by_task"],
    )


def _add_task_records(
    task_key: str,
    records: List[Dict],
    orig_names: List[str],
    annotated_imgs: List[np.ndarray],
) -> None:
    for rec, oname, img in zip(records, orig_names, annotated_imgs):
        st.session_state["records_by_task"][task_key].append(rec)
        st.session_state["gallery_by_task"][task_key].append((oname, encode_png_bytes(img)))
    _sync_cache()


def _format_calibration_desc(cal: Optional[ScaleCalibration], lang: Optional[str] = None) -> str:
    cur_lang = lang or get_lang()
    if cal is None or not cal.is_calibrated:
        return tr("cal_uncalibrated", cur_lang)
    mode_map = {
        "dish_auto": tr("cal_desc_dish", cur_lang, val=cal.reference_real_length, unit=cal.unit),
        "two_point": tr("cal_desc_2pt", cur_lang, val=cal.reference_real_length, unit=cal.unit),
        "manual": tr("cal_desc_manual", cur_lang),
    }
    return f"{cal.units_per_pixel:.5f} {cal.unit}/px ({mode_map.get(cal.mode, cal.mode)})"


def _build_task_zip_images(task_key: str) -> List[Tuple[str, bytes]]:
    """Build deduplicated `(stem_SUFFIX.png, bytes)` pairs for ZIP export."""
    items = st.session_state["gallery_by_task"].get(task_key, [])
    used_names: set = set()
    seen_hashes: Dict[Tuple[str, str], str] = {}
    out: List[Tuple[str, bytes]] = []
    for orig_name, png_bytes in items:
        digest = hashlib.sha1(png_bytes).hexdigest()[:12]
        base = orig_name.split("#")[0].strip() or "image"
        if (base, digest) in seen_hashes:
            continue
        out_name = make_annotated_filename(orig_name, task_key, used_names=used_names)
        seen_hashes[(base, digest)] = out_name
        out.append((out_name, png_bytes))
    return out


def _render_confirm_dialog_body(payload: Dict, lang: str) -> None:
    dtype = payload["type"]

    if dtype == "nav_confirm":
        cur_label = page_label(payload["from_page"], lang)
        tgt_label = page_label(payload["to_page"], lang)
        st.warning(tr("nav_confirm_msg", lang, from_label=cur_label, to_label=tgt_label))
        c1, c2 = st.columns(2)
        if c1.button(tr("nav_confirm_yes", lang), type="primary", use_container_width=True):
            st.session_state["active_page"] = payload["to_page"]
            st.rerun()
        if c2.button(tr("nav_confirm_no", lang), use_container_width=True):
            st.rerun()

    elif dtype == "overwrite_confirm":
        task_key = payload["task_key"]
        ws = st.session_state["workspaces"][task_key]
        old_name = ws.get("img_name", tr("cur_image_fallback", lang))
        new_name = payload["new_name"]
        st.warning(tr("overwrite_msg", lang, old_name=old_name, new_name=new_name))
        c1, c2 = st.columns(2)
        if c1.button(tr("overwrite_yes", lang), type="primary", use_container_width=True):
            ws["raw_img"] = load_image_from_bytes(payload["raw_bytes"])
            ws["img_name"] = new_name
            ws["file_sig"] = payload["new_sig"]
            ws["ignored_sig"] = None
            ws["single_result"] = None
            ws["single_dirty"] = False
            ws["show_overlay"] = True
            st.session_state["center_hint"].pop(task_key, None)
            st.rerun()
        if c2.button(tr("overwrite_no", lang), use_container_width=True):
            ws["ignored_sig"] = payload["new_sig"]
            st.rerun()

    elif dtype == "clear_ws_confirm":
        task_key = payload["task_key"]
        st.warning(tr("clear_ws_msg", lang))
        c1, c2 = st.columns(2)
        if c1.button(tr("confirm_remove", lang), type="primary", use_container_width=True):
            ws = st.session_state["workspaces"][task_key]
            for k in ("raw_img", "img_name", "single_result", "file_sig", "ignored_sig"):
                ws.pop(k, None)
            ws["single_dirty"] = False
            ws["single_gen"] = ws.get("single_gen", 0) + 1
            st.session_state["center_hint"].pop(task_key, None)
            st.rerun()
        if c2.button(tr("cancel", lang), use_container_width=True):
            st.rerun()

    elif dtype == "clear_batch_confirm":
        task_key = payload["task_key"]
        st.warning(tr("clear_batch_msg", lang))
        c1, c2 = st.columns(2)
        if c1.button(tr("confirm_remove", lang), type="primary", use_container_width=True):
            ws = st.session_state["workspaces"][task_key]
            for k in ("batch_files", "batch_result"):
                ws.pop(k, None)
            ws["batch_dirty"] = False
            ws["batch_gen"] = ws.get("batch_gen", 0) + 1
            st.rerun()
        if c2.button(tr("cancel", lang), use_container_width=True):
            st.rerun()

    elif dtype == "delete_rows_confirm":
        task_key = payload["task_key"]
        indices: List[int] = sorted(payload["indices"], reverse=True)
        task_title = page_label(task_key, lang)
        st.warning(tr("delete_rows_msg", lang, task_title=task_title, count=len(indices)))
        c1, c2 = st.columns(2)
        if c1.button(tr("confirm_delete", lang), type="primary", use_container_width=True):
            recs = st.session_state["records_by_task"][task_key]
            gals = st.session_state["gallery_by_task"][task_key]
            for idx in indices:
                if 0 <= idx < len(recs):
                    recs.pop(idx)
                if 0 <= idx < len(gals):
                    gals.pop(idx)
            _sync_cache()
            st.rerun()
        if c2.button(tr("cancel", lang), use_container_width=True):
            st.rerun()

    elif dtype == "clear_all_confirm":
        total = _total_record_count()
        st.error(tr("clear_all_msg", lang, total=total))
        c1, c2 = st.columns(2)
        if c1.button(tr("confirm_clear_all", lang), type="primary", use_container_width=True):
            st.session_state["records_by_task"] = {k: [] for k in TASK_ORDER}
            st.session_state["gallery_by_task"] = {k: [] for k in TASK_ORDER}
            clear_records_cache()
            st.rerun()
        if c2.button(tr("cancel", lang), use_container_width=True):
            st.rerun()


@st.dialog("⚠️ 請確認操作")
def _show_confirm_dialog_zh(payload: Dict) -> None:
    _render_confirm_dialog_body(payload, "zh")


@st.dialog("⚠️ Confirm Action")
def _show_confirm_dialog_en(payload: Dict) -> None:
    _render_confirm_dialog_body(payload, "en")


def _show_confirm_dialog(payload: Dict) -> None:
    if get_lang() == "en":
        _show_confirm_dialog_en(payload)
    else:
        _show_confirm_dialog_zh(payload)


def _calibration_widget(
    img_rgb: np.ndarray,
    task_key: str,
    allow_dish: bool = True,
    default_mode: str = "dish_auto",
    default_unit: str = "mm",
) -> ScaleCalibration:
    """Render scale calibration UI (Petri dish auto-detect when applicable + 2-point line + manual)."""
    lang = get_lang()
    h, w = img_rgb.shape[:2]
    with st.container(border=True):
        st.markdown(tr("cal_header", lang))

        if allow_dish:
            mode_options = ["dish_auto", "two_point", "manual"]
            default_choice = "dish_auto" if default_mode == "dish_auto" else "two_point"
        else:
            mode_options = ["two_point", "manual"]
            default_choice = "two_point"

        cal_key = f"{task_key}_cal_mode"
        _sanitize_widget_state(cal_key, mode_options, default_choice)
        chosen = st.radio(
            tr("cal_method", lang),
            mode_options,
            index=mode_options.index(default_choice),
            format_func=lambda m: tr(f"cal_mode_{m}", lang),
            horizontal=True,
            key=cal_key,
        )

        if chosen == "dish_auto":
            c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1])
            with c1:
                dish_diam = st.number_input(
                    tr("dish_diam_mm", lang),
                    min_value=10.0,
                    max_value=300.0,
                    value=90.0,
                    step=5.0,
                    key=f"{task_key}_dish_mm",
                )
            detected = detect_petri_dish(img_rgb)
            if detected is None:
                detected = (w // 2, h // 2, int(min(h, w) * 0.44))
                st.warning(tr("dish_fallback_warn", lang))

            with c2:
                dx = st.slider(tr("cal_dx", lang), -w // 4, w // 4, 0, key=f"{task_key}_dx")
            with c3:
                dy = st.slider(tr("cal_dy", lang), -h // 4, h // 4, 0, key=f"{task_key}_dy")
            with c4:
                dr = st.slider(tr("cal_dr", lang), -min(h, w) // 5, min(h, w) // 5, 0, key=f"{task_key}_dr")

            circle = (
                max(1, min(w - 1, detected[0] + dx)),
                max(1, min(h - 1, detected[1] + dy)),
                max(10, detected[2] + dr),
            )
            cal = calibrate_from_dish(circle, dish_diameter_mm=dish_diam)
            st.caption(
                tr("cal_dish_cap", lang, cx=circle[0], cy=circle[1], r=circle[2], scale=cal.units_per_pixel)
            )
            with st.expander(tr("cal_dish_preview", lang), expanded=False):
                preview = draw_calibration_overlay(
                    img_rgb, dish_circle=circle, label_text=f"{dish_diam:.1f} mm ({circle[2]*2} px)"
                )
                disp, _ = resize_for_display(preview, max_width=520)
                st.image(disp)
            return cal

        if chosen == "two_point":
            c1, c2, c3 = st.columns([1.2, 1, 1])
            with c1:
                real_len = st.number_input(
                    tr("real_len", lang),
                    min_value=0.001,
                    max_value=100000.0,
                    value=100.0 if default_unit == "μm" else 10.0,
                    step=10.0 if default_unit == "μm" else 1.0,
                    key=f"{task_key}_line_len",
                )
            with c2:
                unit = st.selectbox(
                    tr("len_unit", lang),
                    ["μm", "mm"],
                    index=0 if default_unit == "μm" else 1,
                    key=f"{task_key}_line_unit",
                )
            with c3:
                st.write("")
                if st.button(tr("clear_pts", lang), key=f"{task_key}_clear_pts"):
                    st.session_state["two_point_clicks"][task_key] = []
                    st.rerun()

            pts: List[Tuple[int, int]] = st.session_state["two_point_clicks"].setdefault(task_key, [])

            with st.expander(tr("expand_2pt", lang), expanded=len(pts) < 2):
                if HAS_IMG_COORDS:
                    st.caption(tr("two_pt_cap", lang))
                    preview_img = draw_calibration_overlay(img_rgb, line_points=pts)
                    disp_img, disp_scale = resize_for_display(preview_img, max_width=620)
                    click = streamlit_image_coordinates(Image.fromarray(disp_img), key=f"{task_key}_coords_picker")
                    if click is not None:
                        orig_pt = (int(round(click["x"] / disp_scale)), int(round(click["y"] / disp_scale)))
                        if not pts or pts[-1] != orig_pt:
                            if len(pts) >= 2:
                                pts = [orig_pt]
                            else:
                                pts.append(orig_pt)
                            st.session_state["two_point_clicks"][task_key] = pts
                            st.rerun()
                else:
                    p1x = st.number_input("P1 X", 0, w - 1, w // 4, key=f"{task_key}_p1x")
                    p1y = st.number_input("P1 Y", 0, h - 1, h - 40, key=f"{task_key}_p1y")
                    p2x = st.number_input("P2 X", 0, w - 1, w // 4 + 100, key=f"{task_key}_p2x")
                    p2y = st.number_input("P2 Y", 0, h - 1, h - 40, key=f"{task_key}_p2y")
                    pts = [(int(p1x), int(p1y)), (int(p2x), int(p2y))]

            if len(pts) == 2:
                px_dist = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
                if px_dist > 1.0:
                    cal = calibrate_from_two_points(pts[0], pts[1], real_length=real_len, unit=unit)
                    st.success(
                        tr("two_pt_ok", lang, px=px_dist, real=real_len, unit=unit, scale=cal.units_per_pixel)
                    )
                    st.session_state["shared_calibration"] = cal
                    return cal

            shared = st.session_state.get("shared_calibration")
            if shared is not None and shared.is_calibrated:
                st.info(tr("two_pt_shared", lang, scale=shared.units_per_pixel, unit=shared.unit))
                return shared
            return ScaleCalibration(mode="uncalibrated", unit=unit, units_per_pixel=None)

        # Manual / Uncalibrated
        c1, c2, c3 = st.columns([1.2, 1, 1])
        with c1:
            use_manual = st.checkbox(tr("use_manual", lang), value=False, key=f"{task_key}_use_manual")
        with c2:
            unit = st.selectbox(
                tr("unit", lang), ["mm", "μm"], index=0 if default_unit == "mm" else 1, key=f"{task_key}_man_unit"
            )
        with c3:
            factor = st.number_input(
                tr("factor_per_px", lang, unit=unit),
                min_value=0.0001,
                max_value=100.0,
                value=0.1406 if unit == "mm" else 1.0,
                format="%.5f",
                disabled=not use_manual,
                key=f"{task_key}_man_factor",
            )
        if use_manual:
            return ScaleCalibration(mode="manual", unit=unit, units_per_pixel=float(factor))
        return ScaleCalibration(mode="uncalibrated", unit=unit, units_per_pixel=None)


def _handle_single_uploader(task_key: str, prompt_text: str) -> Tuple[Optional[np.ndarray], str]:
    """Handle single-image upload with dirty-state overwrite confirmation, removal button, & Option-B persistence."""
    lang = get_lang()
    ws = st.session_state["workspaces"][task_key]
    gen = ws.get("single_gen", 0)
    uploaded = st.file_uploader(
        prompt_text,
        type=["jpg", "jpeg", "png", "tif", "tiff"],
        key=f"{task_key}_single_uploader_{gen}",
    )

    if uploaded is not None:
        sig = f"{uploaded.name}:{uploaded.size}"
        if sig != ws.get("file_sig") and sig != ws.get("ignored_sig"):
            if ws.get("single_dirty"):
                ws["ignored_sig"] = sig
                st.session_state["pending_dialog"] = {
                    "type": "overwrite_confirm",
                    "task_key": task_key,
                    "new_name": uploaded.name,
                    "new_sig": sig,
                    "raw_bytes": uploaded.getvalue(),
                }
                st.rerun()
            else:
                ws["raw_img"] = load_image_from_bytes(uploaded.getvalue())
                ws["img_name"] = uploaded.name
                ws["file_sig"] = sig
                ws["ignored_sig"] = None
                ws["single_result"] = None
                ws["single_dirty"] = False
                ws["show_overlay"] = True
                st.session_state["center_hint"].pop(task_key, None)

    if ws.get("raw_img") is not None:
        c_info, c_rm = st.columns([3, 1.2])
        c_info.caption(tr("loaded_img", lang, name=ws.get("img_name", "")))
        if c_rm.button(tr("rm_single", lang), key=f"{task_key}_rm_single_{gen}", use_container_width=True):
            if ws.get("single_dirty"):
                st.session_state["pending_dialog"] = {"type": "clear_ws_confirm", "task_key": task_key}
            else:
                for k in ("raw_img", "img_name", "single_result", "file_sig", "ignored_sig"):
                    ws.pop(k, None)
                ws["single_dirty"] = False
                ws["single_gen"] = gen + 1
                st.session_state["center_hint"].pop(task_key, None)
            st.rerun()

    return ws.get("raw_img"), ws.get("img_name", "")


def _render_single_image_viewer(
    ws: Dict,
    task_key: str,
    annotated_img: Optional[np.ndarray],
    caption_overlay: str,
) -> None:
    """Render single large image with instant Show/Hide annotation toggle."""
    lang = get_lang()
    raw_img = ws.get("raw_img")
    if raw_img is None:
        return

    if annotated_img is not None:
        vkey = f"{task_key}_view_toggle"
        vopts = ["overlay", "original"]
        vdef = "overlay" if ws.get("show_overlay", True) else "original"
        _sanitize_widget_state(vkey, vopts, vdef)
        view_choice = st.radio(
            tr("view_toggle", lang),
            vopts,
            index=0 if ws.get("show_overlay", True) else 1,
            format_func=lambda v: tr(f"view_{v}", lang),
            horizontal=True,
            key=vkey,
        )
        ws["show_overlay"] = view_choice == "overlay"
        img_to_show = annotated_img if ws["show_overlay"] else raw_img
        cap = caption_overlay if ws["show_overlay"] else tr("orig_caption", lang, name=ws.get("img_name", ""))
    else:
        img_to_show = raw_img
        cap = tr("orig_caption", lang, name=ws.get("img_name", ""))

    disp, _ = resize_for_display(img_to_show, max_width=760)
    st.image(disp, caption=cap)


def _render_right_sticky_panel(
    task_key: str,
    param_form_fn: Callable[[], Dict],
    submit_label: Optional[str] = None,
) -> Tuple[bool, Dict]:
    """Render the right-side sticky panel containing cumulative data summary + parameter form."""
    lang = get_lang()
    btn_text = submit_label or tr("submit_btn", lang)
    st.markdown('<div class="ppv-sticky-marker"></div>', unsafe_allow_html=True)

    # 1. Cumulative Experimental Data Summary
    with st.container(border=True):
        st.markdown(tr("cum_data", lang))
        total = _total_record_count()
        st.metric(tr("cum_metric", lang), tr("cum_unit", lang, n=total))
        sep = " | " if lang == "en" else "｜"
        parts = [
            f"{page_label(k, lang)}: {len(st.session_state['records_by_task'][k])}"
            for k in TASK_ORDER
            if st.session_state["records_by_task"][k]
        ]
        if parts:
            st.caption(sep.join(parts))
        else:
            st.caption(tr("no_records_yet", lang))

        if st.button(tr("goto_records", lang), key=f"{task_key}_goto_records", use_container_width=True):
            if _is_page_dirty(task_key):
                st.session_state["pending_dialog"] = {
                    "type": "nav_confirm",
                    "from_page": task_key,
                    "to_page": "records",
                }
            else:
                st.session_state["active_page"] = "records"
            st.rerun()

    # 2. Parameter Form (adjust all sliders first, then click Confirm to execute)
    with st.form(key=f"{task_key}_params_form"):
        st.markdown(tr("params_header", lang))
        params = param_form_fn()
        submitted = st.form_submit_button(btn_text, type="primary", use_container_width=True)

    return submitted, params


def _render_batch_uploader_and_results(
    task_key: str,
    upload_label: str,
    extra_batch_ui: Optional[Callable[[], Dict]] = None,
) -> Tuple[List, Dict]:
    """Manage batch uploaded files in session_state with clean removal & page-switch persistence."""
    lang = get_lang()
    ws = st.session_state["workspaces"][task_key]
    bgen = ws.get("batch_gen", 0)
    files = st.file_uploader(
        upload_label,
        type=["jpg", "jpeg", "png", "tif", "tiff"],
        accept_multiple_files=True,
        key=f"{task_key}_batch_uploader_{bgen}",
    )
    if files:
        ws["batch_files"] = [(f.name, f.getvalue()) for f in files]

    saved_files = ws.get("batch_files", [])
    if saved_files:
        c_info, c_rm = st.columns([3, 1.3])
        c_info.info(tr("batch_loaded_info", lang, n=len(saved_files)))
        if c_rm.button(tr("rm_batch", lang), key=f"{task_key}_rm_batch_{bgen}", use_container_width=True):
            if ws.get("batch_dirty"):
                st.session_state["pending_dialog"] = {"type": "clear_batch_confirm", "task_key": task_key}
            else:
                for k in ("batch_files", "batch_result"):
                    ws.pop(k, None)
                ws["batch_dirty"] = False
                ws["batch_gen"] = bgen + 1
            st.rerun()

    extra = extra_batch_ui() if extra_batch_ui else {}
    return saved_files, extra


def _show_batch_results_panel(task_key: str, zip_prefix: str) -> None:
    lang = get_lang()
    ws = st.session_state["workspaces"][task_key]
    bres = ws.get("batch_result")
    if not bres:
        return

    rows: List[Dict] = bres["rows"]
    gallery: List[Tuple[str, np.ndarray]] = bres["gallery"]
    extra_metric = bres.get("extra_metric")
    if extra_metric:
        st.metric(extra_metric[0], extra_metric[1])

    df_canonical = records_to_dataframe(rows)
    df_display = translate_dataframe(df_canonical, lang)
    st.dataframe(df_display, use_container_width=True)

    c_add, c_dl = st.columns(2)
    with c_add:
        if st.button(tr("add_all_records", lang), type="primary", key=f"{task_key}_batch_commit"):
            _add_task_records(
                task_key,
                rows,
                [fname for fname, _ in gallery],
                [ann for _, ann in gallery],
            )
            ws["batch_dirty"] = False
            st.success(tr("added_many_ok", lang, n=len(rows), title=page_label(task_key, lang)))
    with c_dl:
        used: set = set()
        zip_imgs: List[Tuple[str, bytes]] = []
        seen: set = set()
        for fname, ann in gallery:
            base = fname.split("#")[0].strip() or "image"
            if base in seen:
                continue
            seen.add(base)
            zip_imgs.append((make_annotated_filename(fname, task_key, used), encode_png_bytes(ann)))
        zip_bytes = export_bundle_zip(df_display, zip_imgs, prefix=zip_prefix)
        st.download_button(
            tr("dl_batch_zip", lang),
            zip_bytes,
            f"{zip_prefix}_results.zip",
            key=f"{task_key}_batch_dl",
        )

    with st.expander(tr("view_batch_previews", lang), expanded=False):
        cols = st.columns(3)
        for idx, (fname, ann) in enumerate(gallery):
            disp, _ = resize_for_display(ann, max_width=400)
            cols[idx % 3].image(disp, caption=fname)


# ---------------------------------------------------------------------------
# Individual Task Pages (6 Tasks, No Task Numbers)
# ---------------------------------------------------------------------------


_SUPERSCRIPT_TRANS = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _format_cfu_per_ml(val: float) -> str:
    """Format CFU/mL into clean scientific notation for UI metrics."""
    if val <= 0:
        return "0 CFU/mL"
    if val < 1000:
        return f"{val:.1f} CFU/mL"
    mant, exp_str = f"{val:.2e}".split("e")
    sup = str(int(exp_str)).translate(_SUPERSCRIPT_TRANS)
    return f"{mant} × 10{sup} CFU/mL"


def _render_cfu_page() -> None:
    lang = get_lang()
    task_key = "cfu"
    st.header(page_label(task_key, lang))
    st.caption(tr("cfu_caption", lang))

    if not cfu_counter.WEIGHT_PATH.exists():
        st.warning(tr("cfu_missing_weight", lang) if lang == "en" else cfu_counter.get_status()["message"])
        return

    ws = st.session_state["workspaces"][task_key]
    mopts = ["single", "batch"]
    _sanitize_widget_state("cfu_mode_radio", mopts, ws.get("mode", "single"))
    work_mode = st.radio(
        tr("analysis_mode", lang),
        mopts,
        index=0 if ws.get("mode", "single") == "single" else 1,
        format_func=lambda m: tr(f"mode_{m}", lang),
        horizontal=True,
        key="cfu_mode_radio",
    )
    ws["mode"] = work_mode

    col_left, col_right = st.columns([2.2, 1], gap="large")

    with col_left:
        if ws["mode"] == "single":
            raw_img, img_name = _handle_single_uploader(task_key, tr("cfu_up_single", lang))
            cal = (
                _calibration_widget(raw_img, task_key=task_key, allow_dish=True, default_mode="dish_auto", default_unit="mm")
                if raw_img is not None
                else None
            )
        else:
            batch_files, batch_cfg = _render_batch_uploader_and_results(
                task_key,
                tr("cfu_up_batch", lang),
                lambda: {
                    "dish_mm": st.number_input(tr("batch_dish_mm", lang), 10.0, 300.0, 90.0, 5.0, key="cfu_b_mm"),
                    "auto_dish": st.checkbox(tr("batch_auto_dish_filter", lang), value=True, key="cfu_b_auto"),
                },
            )

    def _cfu_params_form() -> Dict:
        conf = st.slider(
            tr("cfu_conf", lang),
            0.05,
            0.90,
            0.25,
            0.05,
            key="cfu_p_conf",
            help=tr("cfu_conf_help", lang),
        )
        iou = st.slider(
            tr("iou_label", lang),
            0.10,
            0.90,
            0.45,
            0.05,
            key="cfu_p_iou",
            help=tr("cfu_iou_help", lang),
        )
        max_det = st.number_input(
            tr("cfu_maxdet", lang),
            100,
            2000,
            500,
            50,
            key="cfu_p_maxdet",
            help=tr("cfu_maxdet_help", lang),
        )
        filter_dish = st.checkbox(
            tr("cfu_fdish", lang),
            value=True,
            key="cfu_p_fdish",
            help=tr("cfu_fdish_help", lang),
        )
        est_merged = st.checkbox(
            tr("cfu_merged", lang),
            value=True,
            key="cfu_p_merged",
            help=tr("cfu_merged_help", lang),
        )
        show_nums = st.checkbox(
            tr("cfu_nums", lang),
            value=True,
            key="cfu_p_nums",
            help=tr("cfu_nums_help", lang),
        )
        with st.expander(tr("cfu_conc_exp", lang), expanded=False):
            calc_conc = st.checkbox(
                tr("cfu_calc_conc", lang),
                value=False,
                key="cfu_p_calcconc",
                help=tr("cfu_calc_conc_help", lang),
            )
            plated_vol_ul = st.number_input(
                tr("cfu_vol_ul", lang),
                min_value=0.1,
                max_value=50000.0,
                value=100.0,
                step=10.0,
                key="cfu_p_vol",
                help=tr("cfu_vol_help", lang),
            )
            dil_opts = ["serial", "custom"]
            _sanitize_widget_state("cfu_p_dilmode", dil_opts, "serial")
            dil_mode = st.radio(
                tr("cfu_dil_mode", lang),
                dil_opts,
                format_func=lambda m: tr(f"cfu_dil_mode_{m}", lang),
                horizontal=True,
                key="cfu_p_dilmode",
            )
            c_exp, c_cust = st.columns(2)
            dil_exp = c_exp.number_input(
                tr("cfu_dil_exp", lang),
                min_value=0,
                max_value=15,
                value=7,
                step=1,
                key="cfu_p_dilexp",
                help=tr("cfu_dil_exp_help", lang),
            )
            dil_custom = c_cust.number_input(
                tr("cfu_dil_custom", lang),
                min_value=1.0,
                max_value=1e15,
                value=200.0,
                step=10.0,
                key="cfu_p_dilcust",
                help=tr("cfu_dil_custom_help", lang),
            )
        return {
            "conf": conf,
            "iou": iou,
            "max_det": int(max_det),
            "filter_dish": filter_dish,
            "est_merged": est_merged,
            "show_nums": show_nums,
            "calc_conc": calc_conc,
            "plated_vol_ul": float(plated_vol_ul),
            "dil_mode": dil_mode,
            "dil_exp": int(dil_exp),
            "dil_custom": float(dil_custom),
        }

    with col_right:
        submitted, params = _render_right_sticky_panel(task_key, _cfu_params_form)

    eff_vol = params["plated_vol_ul"] if params["calc_conc"] else None
    if params["calc_conc"]:
        if params["dil_mode"] == "serial":
            eff_dil: Optional[float] = 10.0 ** params["dil_exp"]
            dil_tag = f"10^-{params['dil_exp']}"
        else:
            eff_dil = params["dil_custom"]
            dil_tag = f"{eff_dil:g}x"
        conc_desc = f", vol={eff_vol:g}μL, dil={dil_tag}" if lang == "en" else f", 塗盤={eff_vol:g}μL, 稀釋={dil_tag}"
    else:
        eff_dil = None
        dil_tag = ""
        conc_desc = ""

    params_desc = (
        f"conf={params['conf']:.2f}, iou={params['iou']:.2f}, max_det={params['max_det']}, "
        f"dish_filter={'ON' if params['filter_dish'] else 'OFF'}, merge_est={'ON' if params['est_merged'] else 'OFF'}{conc_desc}"
        if lang == "en"
        else f"conf={params['conf']:.2f}, iou={params['iou']:.2f}, max_det={params['max_det']}, "
        f"皿外過濾={'開' if params['filter_dish'] else '關'}, 融合估算={'開' if params['est_merged'] else '關'}{conc_desc}"
    )

    if ws["mode"] == "single":
        with col_left:
            if raw_img is None:
                st.info(tr("cfu_empty_info", lang))
                return

            if submitted:
                res = cfu_counter.analyze_cfu(
                    raw_img,
                    calibration=cal,
                    conf=params["conf"],
                    iou=params["iou"],
                    max_det=params["max_det"],
                    filter_outside_dish=params["filter_dish"],
                    estimate_merged=params["est_merged"],
                    plated_volume_ul=eff_vol,
                    dilution_factor=eff_dil,
                )
                summary = f"CFU: {res.estimated_cfu_count} (Boxes: {res.raw_box_count})"
                annotated = draw_cfu_overlay(
                    raw_img,
                    res.detections,
                    dish_circle=res.dish_circle,
                    summary_text=summary,
                    show_numbers=params["show_nums"],
                )
                ws["single_result"] = {
                    "res": res,
                    "annotated": annotated,
                    "cal_desc": _format_calibration_desc(cal, lang),
                    "params_desc": params_desc,
                    "dil_tag": dil_tag,
                }
                ws["single_dirty"] = True

            sres = ws.get("single_result")
            if sres is None:
                _render_single_image_viewer(ws, task_key, None, "")
                st.info(tr("prompt_click_run", lang))
                return

            res: cfu_counter.CFUResult = sres["res"]
            annotated: np.ndarray = sres["annotated"]
            _render_single_image_viewer(ws, task_key, annotated, tr("cfu_legend", lang))

            with st.container(border=True):
                c1, c2, c3 = st.columns(3)
                c1.metric(tr("cfu_m_est", lang), f"{res.estimated_cfu_count}")
                c2.metric(tr("cfu_m_raw", lang), f"{res.raw_box_count}")
                c3.metric(tr("cfu_m_merged", lang), f"{res.merged_box_count}")
                if res.cfu_per_ml is not None:
                    dil_show = sres.get("dil_tag") or f"{res.dilution_factor:g}x"
                    st.metric(
                        tr("cfu_m_conc", lang),
                        _format_cfu_per_ml(res.cfu_per_ml),
                        help=tr("cfu_m_dil_info", lang, vol=res.plated_volume_ul, dil=dil_show),
                    )
                    st.caption(tr("cfu_m_dil_info", lang, vol=res.plated_volume_ul, dil=dil_show))

                b1, b2 = st.columns([2.2, 1.3])
                sample_id = b1.text_input(tr("sample_dilution", lang), value=img_name, key="cfu_sample_id")
                b2.write("")
                if b2.button(tr("add_single_rec", lang), type="primary", key="cfu_add_rec", use_container_width=True):
                    rec = res.to_record(sample_id)
                    rec["比例尺設定"] = sres["cal_desc"]
                    rec["當次參數設定"] = sres["params_desc"]
                    _add_task_records(task_key, [rec], [img_name], [annotated])
                    ws["single_dirty"] = False
                    st.success(tr("added_single_ok", lang, sid=sample_id))
        return

    # Batch mode
    with col_left:
        if submitted:
            if not batch_files:
                st.warning(tr("need_one_image", lang))
            else:
                rows: List[Dict] = []
                gallery: List[Tuple[str, np.ndarray]] = []
                prog = st.progress(0.0)
                for idx, (fname, fbytes) in enumerate(batch_files):
                    img = load_image_from_bytes(fbytes)
                    cal_b = ScaleCalibration(mode="uncalibrated", unit="mm", units_per_pixel=None)
                    if batch_cfg["auto_dish"]:
                        dish = detect_petri_dish(img)
                        if dish is not None:
                            cal_b = calibrate_from_dish(dish, dish_diameter_mm=batch_cfg["dish_mm"])
                    res = cfu_counter.analyze_cfu(
                        img,
                        calibration=cal_b,
                        conf=params["conf"],
                        iou=params["iou"],
                        max_det=params["max_det"],
                        filter_outside_dish=params["filter_dish"] and batch_cfg["auto_dish"],
                        estimate_merged=params["est_merged"],
                        plated_volume_ul=eff_vol,
                        dilution_factor=eff_dil,
                    )
                    annotated = draw_cfu_overlay(
                        img,
                        res.detections,
                        dish_circle=res.dish_circle,
                        summary_text=f"{fname}: {res.estimated_cfu_count} CFU",
                        show_numbers=params["show_nums"],
                    )
                    rec = res.to_record(fname)
                    rec["比例尺設定"] = _format_calibration_desc(cal_b, lang)
                    rec["當次參數設定"] = params_desc
                    rows.append(rec)
                    gallery.append((fname, annotated))
                    prog.progress((idx + 1) / len(batch_files))

                ws["batch_result"] = {"rows": rows, "gallery": gallery}
                ws["batch_dirty"] = True

        _show_batch_results_panel(task_key, zip_prefix="cfu_batch")


def _render_halo_page() -> None:
    lang = get_lang()
    task_key = "halo"
    st.header(page_label(task_key, lang))
    st.caption(tr("halo_caption", lang))

    ws = st.session_state["workspaces"][task_key]
    has_yolo = halo_meter.WEIGHT_PATH.exists()

    c_eng, c_mode = st.columns([1.2, 1])
    with c_eng:
        engine_options = ["yolo", "cv"] if has_yolo else ["cv"]
        _sanitize_widget_state("halo_engine", engine_options, engine_options[0])
        engine = st.radio(
            tr("halo_eng_label", lang),
            engine_options,
            format_func=lambda e: tr(f"halo_eng_{e}", lang),
            horizontal=True,
            key="halo_engine",
        )
    with c_mode:
        mopts = ["single", "batch"]
        _sanitize_widget_state("halo_mode_radio", mopts, ws.get("mode", "single"))
        work_mode = st.radio(
            tr("analysis_mode", lang),
            mopts,
            index=0 if ws.get("mode", "single") == "single" else 1,
            format_func=lambda m: tr(f"mode_{m}", lang),
            horizontal=True,
            key="halo_mode_radio",
        )
    ws["mode"] = work_mode
    use_yolo = engine == "yolo"

    col_left, col_right = st.columns([2.2, 1], gap="large")

    with col_left:
        if ws["mode"] == "single":
            raw_img, img_name = _handle_single_uploader(task_key, tr("halo_up_single", lang))
            cal = (
                _calibration_widget(raw_img, task_key=task_key, allow_dish=True, default_mode="dish_auto", default_unit="mm")
                if raw_img is not None
                else None
            )
            if raw_img is not None and not use_yolo:
                with st.expander(tr("halo_hint_exp", lang), expanded=False):
                    if st.button(tr("halo_hint_reset", lang), key="halo_reset_hint"):
                        st.session_state["center_hint"].pop(task_key, None)
                        st.rerun()
                    if HAS_IMG_COORDS:
                        preview_hint = raw_img.copy()
                        cur_hint = st.session_state["center_hint"].get(task_key)
                        if cur_hint is not None:
                            cv2.drawMarker(preview_hint, cur_hint, (255, 60, 60), cv2.MARKER_CROSS, 24, 3)
                        disp_h, scale_h = resize_for_display(preview_hint, max_width=520)
                        click_h = streamlit_image_coordinates(Image.fromarray(disp_h), key="halo_hint_picker")
                        if click_h is not None:
                            new_hint = (
                                int(round(click_h["x"] / scale_h)),
                                int(round(click_h["y"] / scale_h)),
                            )
                            if new_hint != cur_hint:
                                st.session_state["center_hint"][task_key] = new_hint
                                st.rerun()
        else:
            batch_files, batch_cfg = _render_batch_uploader_and_results(
                task_key,
                tr("halo_up_batch", lang),
                lambda: {
                    "dish_mm": st.number_input(tr("batch_dish_mm", lang), 10.0, 300.0, 90.0, 5.0, key="halo_b_mm"),
                    "auto_dish": st.checkbox(tr("batch_auto_dish_scale", lang), value=True, key="halo_b_auto"),
                },
            )

    def _halo_params_form() -> Dict:
        src_opts = ["disc", "well", "colony"]
        def_src = "colony" if use_yolo else "disc"
        _sanitize_widget_state("halo_p_src", src_opts, def_src)
        src_type = st.selectbox(
            tr("halo_src_label", lang),
            src_opts,
            index=2 if use_yolo else 0,
            format_func=lambda s: tr(f"halo_src_{s}", lang),
            key="halo_p_src",
            help=tr("halo_src_help", lang),
        )

        known_diam = None
        if src_type in ("disc", "well"):
            use_fixed_d = st.checkbox(
                tr("halo_fixd", lang),
                value=False,
                key="halo_p_fixd",
                help=tr("halo_fixd_help", lang),
            )
            if use_fixed_d:
                known_diam = st.number_input(
                    tr("halo_known_mm", lang),
                    1.0,
                    40.0,
                    6.0,
                    0.5,
                    key="halo_p_known_mm",
                    help=tr("halo_known_help", lang),
                )

        if use_yolo:
            yolo_conf = st.slider(
                tr("halo_yconf", lang),
                0.05,
                0.95,
                0.35,
                0.05,
                key="halo_p_yconf",
                help=tr("halo_yconf_help", lang),
            )
            yolo_iou = st.slider(
                tr("iou_label", lang),
                0.10,
                0.90,
                0.45,
                0.05,
                key="halo_p_yiou",
                help=tr("halo_yiou_help", lang),
            )
            st.caption(tr("halo_each_source_cap", lang))
            return {
                "use_yolo": True,
                "src_type": src_type,
                "known_diam": known_diam,
                "yolo_conf": yolo_conf,
                "yolo_iou": yolo_iou,
            }

        pol_opts = ["auto", "dark_zone", "bright_zone"]
        _sanitize_widget_state("halo_p_pol", pol_opts, "auto")
        polarity = st.selectbox(
            tr("halo_pol_label", lang),
            pol_opts,
            format_func=lambda p: tr(f"halo_pol_{p}", lang),
            key="halo_p_pol",
            help=tr("halo_pol_help", lang),
        )
        smooth_sigma = st.slider(
            tr("halo_sig", lang),
            1.0,
            8.0,
            3.0,
            0.5,
            key="halo_p_sig",
            help=tr("halo_sig_help", lang),
        )
        n_rays = st.slider(
            tr("halo_rays", lang),
            36,
            144,
            72,
            12,
            key="halo_p_rays",
            help=tr("halo_rays_help", lang),
        )
        bthresh = st.slider(
            tr("halo_bt", lang),
            0.20,
            0.75,
            0.45,
            0.05,
            key="halo_p_bt",
            help=tr("halo_bt_help", lang),
        )
        fopts = ["auto", "texture", "intensity"]
        _sanitize_widget_state("halo_p_fmode", fopts, "auto")
        feat_mode = st.selectbox(
            tr("halo_fmode", lang),
            fopts,
            format_func=lambda f: tr(f"halo_feat_{f}", lang),
            key="halo_p_fmode",
            help=tr("halo_fmode_help", lang),
        )
        tex_w = None if feat_mode == "auto" else (0.85 if feat_mode == "texture" else 0.15)
        return {
            "use_yolo": False,
            "src_type": src_type,
            "known_diam": known_diam,
            "polarity": polarity,
            "smooth_sigma": smooth_sigma,
            "n_rays": n_rays,
            "bthresh": bthresh,
            "tex_w": tex_w,
        }

    with col_right:
        submitted, params = _render_right_sticky_panel(task_key, _halo_params_form)

    if params["use_yolo"]:
        params_desc = (
            f"engine=YOLO, src={params['src_type']}, conf={params['yolo_conf']:.2f}, iou={params['yolo_iou']:.2f}"
            + (f", fixed_center={params['known_diam']}mm" if params["known_diam"] else "")
            if lang == "en"
            else f"引擎=AI分割, 來源={params['src_type']}, conf={params['yolo_conf']:.2f}, iou={params['yolo_iou']:.2f}"
            + (f", 固定中央={params['known_diam']}mm" if params["known_diam"] else "")
        )
    else:
        params_desc = (
            f"engine=OpenCV, src={params['src_type']}, pol={params['polarity']}, "
            f"rays={params['n_rays']}, sigma={params['smooth_sigma']}, bt={params['bthresh']}"
            if lang == "en"
            else f"引擎=OpenCV, 來源={params['src_type']}, 極性={params['polarity']}, "
            f"射線={params['n_rays']}, 平滑={params['smooth_sigma']}, 邊界門檻={params['bthresh']}"
        )

    if ws["mode"] == "single":
        with col_left:
            if raw_img is None:
                st.info(tr("halo_empty_info", lang))
                return

            if submitted:
                if params["use_yolo"]:
                    results = halo_meter.analyze_halo_yolo(
                        raw_img,
                        calibration=cal,
                        source_type=params["src_type"],
                        known_center_diameter_mm=params["known_diam"],
                        conf=params["yolo_conf"],
                        iou=params["yolo_iou"],
                        include_zero_halos=True,
                    )
                    if not results:
                        st.warning(tr("halo_yolo_none", lang))
                    else:
                        annotated = draw_multi_halo_overlay(
                            raw_img,
                            results,
                            dish_circle=cal.dish_circle,
                            summary_text=f"Detected {len(results)} source(s)",
                        )
                        ws["single_result"] = {
                            "results": results,
                            "annotated": annotated,
                            "cal_desc": _format_calibration_desc(cal, lang),
                            "params_desc": params_desc,
                            "is_calibrated": cal.is_calibrated,
                        }
                        ws["single_dirty"] = True
                else:
                    hint = st.session_state["center_hint"].get(task_key)
                    r = halo_meter.analyze_halo(
                        raw_img,
                        calibration=cal,
                        source_type=params["src_type"],
                        known_center_diameter_mm=params["known_diam"],
                        center_hint=hint,
                        n_rays=params["n_rays"],
                        smooth_sigma=params["smooth_sigma"],
                        polarity=params["polarity"],
                        boundary_threshold=params["bthresh"],
                        texture_weight=params["tex_w"],
                    )
                    summary = (
                        f"Outer D: {r.outer_diameter_mm:.2f} mm | Net Area: {r.net_inhibition_area_mm2:.1f} mm2"
                        if r.outer_diameter_mm is not None
                        else f"Outer D: {r.outer_diameter_px:.1f} px"
                    )
                    annotated = draw_halo_overlay(
                        raw_img,
                        center=r.center,
                        center_contour=r.center_contour,
                        center_circle=r.center_circle,
                        outer_polygon=r.outer_polygon,
                        dish_circle=r.dish_circle,
                        summary_text=summary,
                    )
                    ws["single_result"] = {
                        "results": [r],
                        "annotated": annotated,
                        "cal_desc": _format_calibration_desc(cal, lang),
                        "params_desc": params_desc,
                        "is_calibrated": cal.is_calibrated,
                    }
                    ws["single_dirty"] = True

            sres = ws.get("single_result")
            if sres is None:
                _render_single_image_viewer(ws, task_key, None, "")
                st.info(tr("prompt_click_run", lang))
                return

            results: List[halo_meter.HaloResult] = sres["results"]
            annotated: np.ndarray = sres["annotated"]
            _render_single_image_viewer(ws, task_key, annotated, tr("halo_legend", lang))

            with st.container(border=True):
                sample_id = st.text_input(tr("sample_group", lang), value=img_name, key="halo_sample_id")
                zone_rows = []
                for zi, r in enumerate(results, start=1):
                    z_name = f"{sample_id}#{zi}" if len(results) > 1 else sample_id
                    rec = r.to_record(z_name)
                    rec["比例尺設定"] = sres["cal_desc"]
                    rec["當次參數設定"] = sres["params_desc"]
                    zone_rows.append(rec)

                if len(results) == 1:
                    r0 = results[0]
                    if sres["is_calibrated"] and r0.outer_diameter_mm is not None:
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric(tr("halo_m_outer", lang), f"{r0.outer_diameter_mm:.2f} mm")
                        m2.metric(tr("halo_m_center", lang), f"{r0.center_diameter_mm:.2f} mm")
                        m3.metric(tr("halo_m_width", lang), f"{r0.halo_width_mm:.2f} mm")
                        m4.metric(tr("halo_m_net", lang), f"{r0.net_inhibition_area_mm2:.2f} mm²")
                    else:
                        m1, m2 = st.columns(2)
                        m1.metric(tr("halo_m_outer_px", lang), f"{r0.outer_diameter_px:.1f} px")
                        m2.metric(tr("halo_m_net_px", lang), f"{r0.net_inhibition_area_px:.1f} px²")
                else:
                    st.metric(tr("halo_m_count", lang), tr("halo_count_unit", lang, n=len(results)))
                    st.dataframe(translate_dataframe(records_to_dataframe(zone_rows), lang), use_container_width=True)

                if st.button(tr("add_single_rec", lang), type="primary", key="halo_add_rec", use_container_width=True):
                    _add_task_records(
                        task_key,
                        zone_rows,
                        [img_name] * len(zone_rows),
                        [annotated] * len(zone_rows),
                    )
                    ws["single_dirty"] = False
                    st.success(tr("added_many_ok", lang, n=len(zone_rows), title=page_label(task_key, lang)))
        return

    # Batch mode
    with col_left:
        if submitted:
            if not batch_files:
                st.warning(tr("need_one_image", lang))
            else:
                rows: List[Dict] = []
                gallery: List[Tuple[str, np.ndarray]] = []
                prog = st.progress(0.0)
                for idx, (fname, fbytes) in enumerate(batch_files):
                    img = load_image_from_bytes(fbytes)
                    cal_b = ScaleCalibration(mode="uncalibrated", unit="mm", units_per_pixel=None)
                    if batch_cfg["auto_dish"]:
                        dish = detect_petri_dish(img)
                        if dish is not None:
                            cal_b = calibrate_from_dish(dish, dish_diameter_mm=batch_cfg["dish_mm"])
                    cal_desc = _format_calibration_desc(cal_b, lang)
                    if params["use_yolo"]:
                        res_list = halo_meter.analyze_halo_yolo(
                            img,
                            calibration=cal_b,
                            source_type=params["src_type"],
                            known_center_diameter_mm=params["known_diam"],
                            conf=params["yolo_conf"],
                            iou=params["yolo_iou"],
                            include_zero_halos=True,
                        )
                        annotated = draw_multi_halo_overlay(
                            img, res_list, dish_circle=cal_b.dish_circle, summary_text=f"{fname}: {len(res_list)} source(s)"
                        )
                        for zi, r in enumerate(res_list, start=1):
                            z_name = f"{fname}#{zi}" if len(res_list) > 1 else fname
                            rec = r.to_record(z_name)
                            rec["比例尺設定"] = cal_desc
                            rec["當次參數設定"] = params_desc
                            rows.append(rec)
                            gallery.append((fname, annotated))
                    else:
                        r = halo_meter.analyze_halo(
                            img,
                            calibration=cal_b,
                            source_type=params["src_type"],
                            known_center_diameter_mm=params["known_diam"],
                            n_rays=params["n_rays"],
                            smooth_sigma=params["smooth_sigma"],
                            polarity=params["polarity"],
                            boundary_threshold=params["bthresh"],
                            texture_weight=params["tex_w"],
                        )
                        annotated = draw_halo_overlay(
                            img,
                            center=r.center,
                            center_contour=r.center_contour,
                            center_circle=r.center_circle,
                            outer_polygon=r.outer_polygon,
                            dish_circle=r.dish_circle,
                            summary_text=(
                                f"{fname}: {r.outer_diameter_mm:.2f} mm"
                                if r.outer_diameter_mm is not None
                                else f"{fname}: {r.outer_diameter_px:.1f} px"
                            ),
                        )
                        rec = r.to_record(fname)
                        rec["比例尺設定"] = cal_desc
                        rec["當次參數設定"] = params_desc
                        rows.append(rec)
                        gallery.append((fname, annotated))
                    prog.progress((idx + 1) / len(batch_files))

                ws["batch_result"] = {"rows": rows, "gallery": gallery}
                ws["batch_dirty"] = True

        _show_batch_results_panel(task_key, zip_prefix="halo_batch")


def _render_mycelium_page() -> None:
    lang = get_lang()
    task_key = "mycelium"
    st.header(page_label(task_key, lang))
    st.caption(tr("myc_caption", lang))

    ws = st.session_state["workspaces"][task_key]
    mopts = ["single", "batch"]
    _sanitize_widget_state("myc_mode_radio", mopts, ws.get("mode", "single"))
    work_mode = st.radio(
        tr("analysis_mode", lang),
        mopts,
        index=0 if ws.get("mode", "single") == "single" else 1,
        format_func=lambda m: tr(f"mode_{m}", lang),
        horizontal=True,
        key="myc_mode_radio",
    )
    ws["mode"] = work_mode

    col_left, col_right = st.columns([2.2, 1], gap="large")

    with col_left:
        if ws["mode"] == "single":
            raw_img, img_name = _handle_single_uploader(task_key, tr("myc_up_single", lang))
            cal = (
                _calibration_widget(raw_img, task_key=task_key, allow_dish=True, default_mode="dish_auto", default_unit="mm")
                if raw_img is not None
                else None
            )
        else:
            batch_files, batch_cfg = _render_batch_uploader_and_results(
                task_key,
                tr("myc_up_batch", lang),
                lambda: {
                    "dish_mm": st.number_input(tr("batch_dish_mm", lang), 10.0, 300.0, 90.0, 5.0, key="myc_b_mm"),
                    "auto_dish": st.checkbox(tr("batch_auto_dish_scale", lang), value=True, key="myc_b_auto"),
                },
            )

    def _myc_params_form() -> Dict:
        sensitivity = st.slider(
            tr("myc_sens", lang),
            0.0,
            1.0,
            0.55,
            0.05,
            key="myc_p_sens",
            help=tr("myc_sens_help", lang),
        )
        keep_largest = st.checkbox(
            tr("myc_largest", lang),
            value=True,
            key="myc_p_largest",
            help=tr("myc_largest_help", lang),
        )
        use_ctrl = st.checkbox(
            tr("myc_usectrl", lang),
            value=False,
            key="myc_p_usectrl",
            help=tr("myc_usectrl_help", lang),
        )
        ctrl_diam = (
            st.number_input(
                tr("myc_ctrl", lang),
                1.0,
                200.0,
                65.0,
                0.5,
                key="myc_p_ctrl",
                help=tr("myc_ctrl_help", lang),
            )
            if use_ctrl
            else None
        )
        plug_diam = (
            st.number_input(
                tr("myc_plug", lang),
                0.0,
                20.0,
                0.0,
                0.5,
                key="myc_p_plug",
                help=tr("myc_plug_help", lang),
            )
            if use_ctrl
            else 0.0
        )
        return {
            "sensitivity": sensitivity,
            "keep_largest": keep_largest,
            "ctrl_diam": ctrl_diam,
            "plug_diam": plug_diam,
        }

    with col_right:
        submitted, params = _render_right_sticky_panel(task_key, _myc_params_form)

    params_desc = (
        f"sensitivity={params['sensitivity']:.2f}, largest_only={'ON' if params['keep_largest'] else 'OFF'}"
        + (f", ctrl={params['ctrl_diam']}mm, plug={params['plug_diam']}mm" if params["ctrl_diam"] else "")
        if lang == "en"
        else f"靈敏度={params['sensitivity']:.2f}, 僅最大塊={'是' if params['keep_largest'] else '否'}"
        + (f", 對照組={params['ctrl_diam']}mm, 接種塊={params['plug_diam']}mm" if params["ctrl_diam"] else "")
    )

    if ws["mode"] == "single":
        with col_left:
            if raw_img is None:
                st.info(tr("myc_empty_info", lang))
                return

            if submitted:
                res = mycelium_growth.analyze_mycelium(
                    raw_img,
                    calibration=cal,
                    sensitivity=params["sensitivity"],
                    control_diameter_mm=params["ctrl_diam"],
                    plug_diameter_mm=params["plug_diam"],
                    keep_largest_only=params["keep_largest"],
                )
                summary = (
                    f"Eq. Diam: {res.eq_diameter_mm:.2f} mm | Area: {res.area_mm2:.1f} mm2"
                    if res.eq_diameter_mm is not None
                    else f"Eq. Diam: {res.eq_diameter_px:.1f} px"
                )
                annotated = draw_mycelium_overlay(
                    raw_img,
                    mask=res.mask,
                    contour=res.contour,
                    eq_circle=res.eq_circle,
                    dish_circle=res.dish_circle,
                    roi_rect=res.roi_rect,
                    summary_text=summary,
                )
                ws["single_result"] = {
                    "res": res,
                    "annotated": annotated,
                    "cal_desc": _format_calibration_desc(cal, lang),
                    "params_desc": params_desc,
                    "is_calibrated": cal.is_calibrated,
                }
                ws["single_dirty"] = True

            sres = ws.get("single_result")
            if sres is None:
                _render_single_image_viewer(ws, task_key, None, "")
                st.info(tr("prompt_click_run", lang))
                return

            res: mycelium_growth.MyceliumResult = sres["res"]
            annotated: np.ndarray = sres["annotated"]
            _render_single_image_viewer(ws, task_key, annotated, tr("myc_legend", lang))

            with st.container(border=True):
                if sres["is_calibrated"] and res.eq_diameter_mm is not None:
                    c1, c2, c3 = st.columns(3)
                    c1.metric(tr("myc_m_eqd", lang), f"{res.eq_diameter_mm:.2f} mm")
                    c2.metric(tr("myc_m_area", lang), f"{res.area_mm2:.2f} mm²")
                    c3.metric(
                        tr("myc_m_inh", lang),
                        f"{res.inhibition_rate_pct:.2f} %" if res.inhibition_rate_pct is not None else tr("myc_no_ctrl", lang),
                    )
                else:
                    c1, c2 = st.columns(2)
                    c1.metric(tr("myc_m_eqd_px", lang), f"{res.eq_diameter_px:.1f} px")
                    c2.metric(tr("myc_m_area_px", lang), f"{res.area_px:.1f} px²")

                b1, b2 = st.columns([2.2, 1.3])
                sample_id = b1.text_input(tr("sample_group", lang), value=img_name, key="myc_sample_id")
                b2.write("")
                if b2.button(tr("add_single_rec", lang), type="primary", key="myc_add_rec", use_container_width=True):
                    rec = res.to_record(sample_id)
                    rec["比例尺設定"] = sres["cal_desc"]
                    rec["當次參數設定"] = sres["params_desc"]
                    _add_task_records(task_key, [rec], [img_name], [annotated])
                    ws["single_dirty"] = False
                    st.success(tr("added_single_ok", lang, sid=sample_id))
        return

    with col_left:
        if submitted:
            if not batch_files:
                st.warning(tr("need_one_image", lang))
            else:
                rows: List[Dict] = []
                gallery: List[Tuple[str, np.ndarray]] = []
                prog = st.progress(0.0)
                for idx, (fname, fbytes) in enumerate(batch_files):
                    img = load_image_from_bytes(fbytes)
                    cal_b = ScaleCalibration(mode="uncalibrated", unit="mm", units_per_pixel=None)
                    if batch_cfg["auto_dish"]:
                        dish = detect_petri_dish(img)
                        if dish is not None:
                            cal_b = calibrate_from_dish(dish, dish_diameter_mm=batch_cfg["dish_mm"])
                    res = mycelium_growth.analyze_mycelium(
                        img,
                        calibration=cal_b,
                        sensitivity=params["sensitivity"],
                        control_diameter_mm=params["ctrl_diam"],
                        plug_diameter_mm=params["plug_diam"],
                        keep_largest_only=params["keep_largest"],
                    )
                    annotated = draw_mycelium_overlay(
                        img,
                        mask=res.mask,
                        contour=res.contour,
                        eq_circle=res.eq_circle,
                        dish_circle=res.dish_circle,
                        summary_text=(
                            f"{fname}: {res.eq_diameter_mm:.2f} mm"
                            if res.eq_diameter_mm is not None
                            else f"{fname}: {res.eq_diameter_px:.1f} px"
                        ),
                    )
                    rec = res.to_record(fname)
                    rec["比例尺設定"] = _format_calibration_desc(cal_b, lang)
                    rec["當次參數設定"] = params_desc
                    rows.append(rec)
                    gallery.append((fname, annotated))
                    prog.progress((idx + 1) / len(batch_files))

                ws["batch_result"] = {"rows": rows, "gallery": gallery}
                ws["batch_dirty"] = True

        _show_batch_results_panel(task_key, zip_prefix="mycelium_batch")


def _render_lesion_page() -> None:
    lang = get_lang()
    task_key = "lesion"
    st.header(page_label(task_key, lang))
    st.caption(tr("les_caption", lang))

    ws = st.session_state["workspaces"][task_key]
    leaf_weight = lesion_profiler.find_leaf_weight()

    c_eng, c_mode = st.columns([1.2, 1])
    with c_eng:
        leaf_engines = ["yolo", "bg"] if leaf_weight is not None else ["bg"]
        _sanitize_widget_state("les_engine", leaf_engines, leaf_engines[0])
        leaf_eng = st.radio(
            tr("les_eng_label", lang),
            leaf_engines,
            format_func=lambda e: tr(f"les_eng_{e}", lang),
            horizontal=True,
            key="les_engine",
        )
    with c_mode:
        mopts = ["single", "batch"]
        _sanitize_widget_state("les_mode_radio", mopts, ws.get("mode", "single"))
        work_mode = st.radio(
            tr("analysis_mode", lang),
            mopts,
            index=0 if ws.get("mode", "single") == "single" else 1,
            format_func=lambda m: tr(f"mode_{m}", lang),
            horizontal=True,
            key="les_mode_radio",
        )
    ws["mode"] = work_mode
    use_yolo_leaf = leaf_eng == "yolo"

    col_left, col_right = st.columns([2.2, 1], gap="large")

    with col_left:
        cur_cfg: lesion_profiler.DSIGradeThresholds = st.session_state["dsi_thresholds"]
        with st.expander(
            tr(
                "les_dsi_exp",
                lang,
                g0=cur_cfg.g0_max,
                g1=cur_cfg.g1_max,
                g2=cur_cfg.g2_max,
                g3=cur_cfg.g3_max,
                g4=cur_cfg.g4_max,
            ),
            expanded=False,
        ):
            st.caption(tr("les_dsi_cap", lang))
            c0, c1, c2, c3, c4 = st.columns(5)
            g0 = c0.number_input(tr("les_g_limit", lang, g=0), 0.0, 100.0, float(cur_cfg.g0_max), 0.5, key="les_dsi_g0")
            g1 = c1.number_input(tr("les_g_limit", lang, g=1), 0.0, 100.0, float(cur_cfg.g1_max), 1.0, key="les_dsi_g1")
            g2 = c2.number_input(tr("les_g_limit", lang, g=2), 0.0, 100.0, float(cur_cfg.g2_max), 1.0, key="les_dsi_g2")
            g3 = c3.number_input(tr("les_g_limit", lang, g=3), 0.0, 100.0, float(cur_cfg.g3_max), 1.0, key="les_dsi_g3")
            g4 = c4.number_input(tr("les_g_limit", lang, g=4), 0.0, 100.0, float(cur_cfg.g4_max), 1.0, key="les_dsi_g4")

            edited_cfg = lesion_profiler.DSIGradeThresholds(g0, g1, g2, g3, g4)
            if edited_cfg.validate():
                st.session_state["dsi_thresholds"] = edited_cfg
                st.success(tr("les_dsi_ok", lang, g0=g0, g1=g1, g2=g2, g3=g3, g4=g4))
            else:
                st.error(tr("les_dsi_err", lang))

        new_cfg: lesion_profiler.DSIGradeThresholds = st.session_state["dsi_thresholds"]

        if ws["mode"] == "single":
            raw_img, img_name = _handle_single_uploader(task_key, tr("les_up_single", lang))
            cal = (
                _calibration_widget(raw_img, task_key=task_key, allow_dish=False, default_mode="two_point", default_unit="mm")
                if raw_img is not None
                else None
            )
        else:
            batch_files, _ = _render_batch_uploader_and_results(task_key, tr("les_up_batch", lang))
            shared_cal = st.session_state.get("shared_calibration")
            if shared_cal is not None and shared_cal.is_calibrated:
                st.success(tr("shared_cal_batch", lang, scale=shared_cal.units_per_pixel, unit=shared_cal.unit))

    def _les_params_form() -> Dict:
        if use_yolo_leaf:
            yolo_conf = st.slider(
                tr("les_yconf", lang),
                0.10,
                0.90,
                0.35,
                0.05,
                key="les_p_yconf",
                help=tr("les_yconf_help", lang),
            )
            bg_l_min, bg_s_max = 195, 45
        else:
            yolo_conf = 0.35
            bg_l_min = st.slider(
                tr("les_bgl", lang),
                140,
                245,
                195,
                5,
                key="les_p_bgl",
                help=tr("les_bgl_help", lang),
            )
            bg_s_max = st.slider(
                tr("les_bgs", lang),
                10,
                90,
                45,
                5,
                key="les_p_bgs",
                help=tr("les_bgs_help", lang),
            )

        keep_largest = st.checkbox(
            tr("les_largest", lang),
            value=True,
            key="les_p_largest",
            help=tr("les_largest_help", lang),
        )
        st.markdown(tr("les_chl_sec", lang))
        chl_h_max = st.slider(
            tr("les_chl_h", lang),
            18,
            45,
            33,
            1,
            key="les_p_chl_h",
            help=tr("les_chl_h_help", lang),
        )
        chl_b_min = st.slider(
            tr("les_chl_b", lang),
            120,
            190,
            140,
            2,
            key="les_p_chl_b",
            help=tr("les_chl_b_help", lang),
        )
        st.markdown(tr("les_nec_sec", lang))
        nec_l_max = st.slider(
            tr("les_nec_l", lang),
            30,
            160,
            92,
            2,
            key="les_p_nec_l",
            help=tr("les_nec_l_help", lang),
        )
        nec_s_max = st.slider(
            tr("les_nec_s", lang),
            0,
            90,
            45,
            5,
            key="les_p_nec_s",
            help=tr("les_nec_s_help", lang),
        )
        nec_a_min = st.slider(
            tr("les_nec_a", lang),
            120,
            165,
            131,
            1,
            key="les_p_nec_a",
            help=tr("les_nec_a_help", lang),
        )
        show_healthy = st.checkbox(
            tr("les_hlth", lang),
            value=False,
            key="les_p_hlth",
            help=tr("les_hlth_help", lang),
        )
        return {
            "yolo_conf": yolo_conf,
            "bg_l_min": bg_l_min,
            "bg_s_max": bg_s_max,
            "keep_largest": keep_largest,
            "chl_h_max": chl_h_max,
            "chl_b_min": chl_b_min,
            "nec_l_max": nec_l_max,
            "nec_s_max": nec_s_max,
            "nec_a_min": nec_a_min,
            "show_healthy": show_healthy,
        }

    with col_right:
        submitted, params = _render_right_sticky_panel(task_key, _les_params_form)

    color_params = lesion_profiler.LesionColorParams(
        bg_L_min=params["bg_l_min"],
        bg_S_max=params["bg_s_max"],
        keep_largest_leaf=params["keep_largest"],
        necrosis_L_max=params["nec_l_max"],
        necrosis_S_max=params["nec_s_max"],
        necrosis_a_min=params["nec_a_min"],
        chlorosis_H_max=params["chl_h_max"],
        chlorosis_b_min=params["chl_b_min"],
    )
    params_desc = (
        f"leaf={'AI(conf=' + str(params['yolo_conf']) + ')' if use_yolo_leaf else 'SolidBG'}, "
        f"Chl(H≤{params['chl_h_max']}, b*≥{params['chl_b_min']}), "
        f"Nec(L*≤{params['nec_l_max']}, S≤{params['nec_s_max']}, a*≥{params['nec_a_min']}), "
        f"DSI=[{new_cfg.g0_max:g},{new_cfg.g1_max:g},{new_cfg.g2_max:g},{new_cfg.g3_max:g},{new_cfg.g4_max:g}]"
        if lang == "en"
        else f"切葉={'AI(conf=' + str(params['yolo_conf']) + ')' if use_yolo_leaf else '純背景去背'}, "
        f"黃化(H≤{params['chl_h_max']}, b*≥{params['chl_b_min']}), "
        f"壞疽(L*≤{params['nec_l_max']}, S≤{params['nec_s_max']}, a*≥{params['nec_a_min']}), "
        f"DSI門檻=[{new_cfg.g0_max:g},{new_cfg.g1_max:g},{new_cfg.g2_max:g},{new_cfg.g3_max:g},{new_cfg.g4_max:g}]"
    )

    if ws["mode"] == "single":
        with col_left:
            if raw_img is None:
                st.info(tr("les_empty_info", lang))
                return

            if submitted:
                res = lesion_profiler.analyze_lesion(
                    raw_img,
                    calibration=cal,
                    color_params=color_params,
                    dsi_thresholds=new_cfg,
                    use_yolo_leaf=use_yolo_leaf,
                    yolo_conf=params["yolo_conf"],
                )
                summary = f"Disease: {res.disease_pct:.1f}% (Grade {res.severity_grade}) | Chl: {res.chlorosis_pct:.1f}% | Nec: {res.necrosis_pct:.1f}%"
                annotated = draw_lesion_overlay(
                    raw_img,
                    res.class_map,
                    leaf_contour=res.leaf_contour,
                    summary_text=summary,
                    show_healthy_tint=params["show_healthy"],
                )
                ws["single_result"] = {
                    "res": res,
                    "annotated": annotated,
                    "cal_desc": _format_calibration_desc(cal, lang),
                    "params_desc": params_desc,
                }
                ws["single_dirty"] = True

            sres = ws.get("single_result")
            if sres is None:
                _render_single_image_viewer(ws, task_key, None, "")
                st.info(tr("prompt_click_run_no_cal", lang))
                return

            res: lesion_profiler.LesionResult = sres["res"]
            annotated: np.ndarray = sres["annotated"]
            _render_single_image_viewer(ws, task_key, annotated, tr("les_legend", lang))

            with st.container(border=True):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric(tr("les_m_tot", lang), f"{res.disease_pct:.2f} %")
                c2.metric(tr("les_m_grade", lang), tr("les_grade_val", lang, g=res.severity_grade))
                c3.metric(tr("les_m_chl", lang), f"{res.chlorosis_pct:.2f} %")
                c4.metric(tr("les_m_nec", lang), f"{res.necrosis_pct:.2f} %")
                if res.leaf_area_mm2 is not None:
                    st.caption(
                        tr(
                            "les_area_cap",
                            lang,
                            leaf=res.leaf_area_mm2,
                            chl=res.chlorosis_area_mm2,
                            nec=res.necrosis_area_mm2,
                        )
                    )

                b1, b2 = st.columns([2.2, 1.3])
                sample_id = b1.text_input(tr("sample_group", lang), value=img_name, key="les_sample_id")
                b2.write("")
                if b2.button(tr("add_single_rec", lang), type="primary", key="les_add_rec", use_container_width=True):
                    rec = res.to_record(sample_id)
                    rec["比例尺設定"] = sres["cal_desc"]
                    rec["當次參數設定"] = sres["params_desc"]
                    _add_task_records(task_key, [rec], [img_name], [annotated])
                    ws["single_dirty"] = False
                    st.success(tr("added_single_ok", lang, sid=sample_id))
        return

    with col_left:
        if submitted:
            if not batch_files:
                st.warning(tr("need_one_image", lang))
            else:
                shared_cal = st.session_state.get("shared_calibration")
                cal_desc = _format_calibration_desc(shared_cal, lang)
                rows: List[Dict] = []
                grades: List[int] = []
                gallery: List[Tuple[str, np.ndarray]] = []
                prog = st.progress(0.0)
                for idx, (fname, fbytes) in enumerate(batch_files):
                    img = load_image_from_bytes(fbytes)
                    res = lesion_profiler.analyze_lesion(
                        img,
                        calibration=shared_cal,
                        color_params=color_params,
                        dsi_thresholds=new_cfg,
                        use_yolo_leaf=use_yolo_leaf,
                        yolo_conf=params["yolo_conf"],
                    )
                    annotated = draw_lesion_overlay(
                        img,
                        res.class_map,
                        leaf_contour=res.leaf_contour,
                        summary_text=f"{fname}: {res.disease_pct:.1f}% (G{res.severity_grade})",
                        show_healthy_tint=params["show_healthy"],
                    )
                    rec = res.to_record(fname)
                    rec["比例尺設定"] = cal_desc
                    rec["當次參數設定"] = params_desc
                    rows.append(rec)
                    grades.append(res.severity_grade)
                    gallery.append((fname, annotated))
                    prog.progress((idx + 1) / len(batch_files))

                batch_dsi = lesion_profiler.compute_dsi(grades)
                ws["batch_result"] = {
                    "rows": rows,
                    "gallery": gallery,
                    "extra_metric": (tr("les_batch_dsi", lang), f"{batch_dsi:.2f} %"),
                }
                ws["batch_dirty"] = True

        _show_batch_results_panel(task_key, zip_prefix="lesion_batch")


def _render_callose_page() -> None:
    lang = get_lang()
    task_key = "callose"
    st.header(page_label(task_key, lang))
    st.caption(tr("cal_caption", lang))

    ws = st.session_state["workspaces"][task_key]
    mopts = ["single", "batch"]
    _sanitize_widget_state("cal_mode_radio", mopts, ws.get("mode", "single"))
    work_mode = st.radio(
        tr("analysis_mode", lang),
        mopts,
        index=0 if ws.get("mode", "single") == "single" else 1,
        format_func=lambda m: tr(f"mode_{m}", lang),
        horizontal=True,
        key="cal_mode_radio",
    )
    ws["mode"] = work_mode

    col_left, col_right = st.columns([2.2, 1], gap="large")

    with col_left:
        if ws["mode"] == "single":
            raw_img, img_name = _handle_single_uploader(task_key, tr("cal_up_single", lang))
            cal = (
                _calibration_widget(raw_img, task_key=task_key, allow_dish=False, default_mode="two_point", default_unit="μm")
                if raw_img is not None
                else None
            )
        else:
            batch_files, _ = _render_batch_uploader_and_results(task_key, tr("cal_up_batch", lang))
            shared_cal = st.session_state.get("shared_calibration")
            if shared_cal is not None and shared_cal.is_calibrated:
                st.success(tr("shared_cal_batch", lang, scale=shared_cal.units_per_pixel, unit=shared_cal.unit))

    def _callose_params_form() -> Dict:
        channel = st.selectbox(
            tr("cal_chan", lang),
            ["green", "gray", "max"],
            index=0,
            key="cal_p_chan",
            help=tr("cal_chan_help", lang),
        )
        tophat_r = st.slider(
            tr("cal_r", lang),
            3,
            25,
            9,
            1,
            key="cal_p_r",
            help=tr("cal_r_help", lang),
        )
        min_sigma = st.slider(
            tr("cal_mins", lang),
            1.0,
            5.0,
            1.5,
            0.25,
            key="cal_p_mins",
            help=tr("cal_mins_help", lang),
        )
        max_sigma = st.slider(
            tr("cal_maxs", lang),
            3.0,
            15.0,
            6.0,
            0.5,
            key="cal_p_maxs",
            help=tr("cal_maxs_help", lang),
        )
        log_thresh = st.slider(
            tr("cal_th", lang),
            0.01,
            0.25,
            0.06,
            0.005,
            key="cal_p_th",
            help=tr("cal_th_help", lang),
        )
        max_aspect = st.slider(
            tr("cal_asp", lang),
            1.5,
            4.5,
            2.4,
            0.1,
            key="cal_p_asp",
            help=tr("cal_asp_help", lang),
        )
        return {
            "channel": channel,
            "tophat_r": tophat_r,
            "min_sigma": min_sigma,
            "max_sigma": max_sigma,
            "log_thresh": log_thresh,
            "max_aspect": max_aspect,
        }

    with col_right:
        submitted, params = _render_right_sticky_panel(task_key, _callose_params_form)

    params_desc = (
        f"ch={params['channel']}, TopHat={params['tophat_r']}px, "
        f"Sigma={params['min_sigma']}~{params['max_sigma']}, "
        f"LoG={params['log_thresh']:.3f}, aspect≤{params['max_aspect']}"
        if lang == "en"
        else f"通道={params['channel']}, TopHat={params['tophat_r']}px, "
        f"Sigma={params['min_sigma']}~{params['max_sigma']}, "
        f"LoG門檻={params['log_thresh']:.3f}, 長寬比≤{params['max_aspect']}"
    )

    if ws["mode"] == "single":
        with col_left:
            if raw_img is None:
                st.info(tr("cal_empty_info", lang))
                return

            if submitted:
                res = callose_counter.analyze_callose(
                    raw_img,
                    calibration=cal,
                    channel=params["channel"],
                    tophat_radius=params["tophat_r"],
                    min_sigma=params["min_sigma"],
                    max_sigma=params["max_sigma"],
                    log_threshold=params["log_thresh"],
                    max_aspect_ratio=params["max_aspect"],
                )
                summary = f"Foci: {res.count} (Vein filtered: {res.rejected_vein_count})"
                annotated = draw_callose_overlay(raw_img, res.blobs, summary_text=summary)
                ws["single_result"] = {
                    "res": res,
                    "annotated": annotated,
                    "cal_desc": _format_calibration_desc(cal, lang),
                    "params_desc": params_desc,
                    "is_calibrated": cal.is_calibrated,
                }
                ws["single_dirty"] = True

            sres = ws.get("single_result")
            if sres is None:
                _render_single_image_viewer(ws, task_key, None, "")
                st.info(tr("prompt_click_run", lang))
                return

            res: callose_counter.CalloseResult = sres["res"]
            annotated: np.ndarray = sres["annotated"]
            show_tophat = st.checkbox(tr("cal_show_tophat", lang), value=False, key="cal_show_th")
            if show_tophat:
                th_rgb = cv2.cvtColor(res.tophat_map, cv2.COLOR_GRAY2RGB)
                disp, _ = resize_for_display(th_rgb, max_width=760)
                st.image(disp, caption=tr("cal_tophat_cap", lang))
            else:
                _render_single_image_viewer(ws, task_key, annotated, tr("cal_legend", lang))

            with st.container(border=True):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric(tr("cal_m_count", lang), tr("cal_count_unit", lang, n=res.count))
                c2.metric(tr("cal_m_vein", lang), tr("cal_vein_unit", lang, n=res.rejected_vein_count))
                if sres["is_calibrated"] and res.density_per_mm2 is not None:
                    c3.metric(tr("cal_m_density", lang), f"{res.density_per_mm2:.1f} /mm²")
                    c4.metric(tr("cal_m_diam", lang), f"{res.mean_diameter_um:.2f} μm")
                else:
                    c3.metric(tr("cal_m_diam_px", lang), f"{res.mean_diameter_px:.2f} px")
                    c4.metric(tr("cal_m_cal_status", lang), tr("uncalibrated_short", lang))

                b1, b2 = st.columns([2.2, 1.3])
                sample_id = b1.text_input(tr("sample_fov", lang), value=img_name, key="cal_sample_id")
                b2.write("")
                if b2.button(tr("add_single_rec", lang), type="primary", key="cal_add_rec", use_container_width=True):
                    rec = res.to_record(sample_id)
                    rec["比例尺設定"] = sres["cal_desc"]
                    rec["當次參數設定"] = sres["params_desc"]
                    _add_task_records(task_key, [rec], [img_name], [annotated])
                    ws["single_dirty"] = False
                    st.success(tr("added_single_ok", lang, sid=sample_id))
        return

    with col_left:
        if submitted:
            if not batch_files:
                st.warning(tr("need_one_image", lang))
            else:
                shared_cal = st.session_state.get("shared_calibration")
                cal_desc = _format_calibration_desc(shared_cal, lang)
                rows: List[Dict] = []
                gallery: List[Tuple[str, np.ndarray]] = []
                prog = st.progress(0.0)
                for idx, (fname, fbytes) in enumerate(batch_files):
                    img = load_image_from_bytes(fbytes)
                    res = callose_counter.analyze_callose(
                        img,
                        calibration=shared_cal,
                        channel=params["channel"],
                        tophat_radius=params["tophat_r"],
                        min_sigma=params["min_sigma"],
                        max_sigma=params["max_sigma"],
                        log_threshold=params["log_thresh"],
                        max_aspect_ratio=params["max_aspect"],
                    )
                    annotated = draw_callose_overlay(img, res.blobs, summary_text=f"{fname}: {res.count} foci")
                    rec = res.to_record(fname)
                    rec["比例尺設定"] = cal_desc
                    rec["當次參數設定"] = params_desc
                    rows.append(rec)
                    gallery.append((fname, annotated))
                    prog.progress((idx + 1) / len(batch_files))

                ws["batch_result"] = {"rows": rows, "gallery": gallery}
                ws["batch_dirty"] = True

        _show_batch_results_panel(task_key, zip_prefix="callose_batch")


def _render_stomata_page() -> None:
    lang = get_lang()
    task_key = "stomata"
    st.header(page_label(task_key, lang))
    st.caption(tr("sto_caption", lang))

    if not stomata_analyzer.WEIGHT_PATH.exists():
        st.warning(tr("sto_missing_weight", lang) if lang == "en" else stomata_analyzer.get_status()["message"])
        return

    ws = st.session_state["workspaces"][task_key]
    mopts = ["single", "batch"]
    _sanitize_widget_state("sto_mode_radio", mopts, ws.get("mode", "single"))
    work_mode = st.radio(
        tr("analysis_mode", lang),
        mopts,
        index=0 if ws.get("mode", "single") == "single" else 1,
        format_func=lambda m: tr(f"mode_{m}", lang),
        horizontal=True,
        key="sto_mode_radio",
    )
    ws["mode"] = work_mode

    col_left, col_right = st.columns([2.2, 1], gap="large")

    with col_left:
        if ws["mode"] == "single":
            raw_img, img_name = _handle_single_uploader(task_key, tr("sto_up_single", lang))
            cal = (
                _calibration_widget(raw_img, task_key=task_key, allow_dish=False, default_mode="two_point", default_unit="μm")
                if raw_img is not None
                else None
            )
        else:
            batch_files, _ = _render_batch_uploader_and_results(task_key, tr("sto_up_batch", lang))
            shared_cal = st.session_state.get("shared_calibration")
            if shared_cal is not None and shared_cal.is_calibrated:
                st.success(tr("shared_cal_batch", lang, scale=shared_cal.units_per_pixel, unit=shared_cal.unit))

    def _sto_params_form() -> Dict:
        conf = st.slider(
            tr("sto_conf", lang),
            0.05,
            0.95,
            0.35,
            0.05,
            key="sto_p_conf",
            help=tr("sto_conf_help", lang),
        )
        iou = st.slider(
            tr("iou_label", lang),
            0.10,
            0.90,
            0.45,
            0.05,
            key="sto_p_iou",
            help=tr("sto_iou_help", lang),
        )
        kpt_conf = st.slider(
            tr("sto_kpt", lang),
            0.0,
            0.8,
            0.20,
            0.05,
            key="sto_p_kpt",
            help=tr("sto_kpt_help", lang),
        )
        ax_opts = ["01_23", "auto", "02_13"]
        _sanitize_widget_state("sto_p_axis", ax_opts, "01_23")
        axis_mode = st.selectbox(
            tr("sto_axis", lang),
            ax_opts,
            format_func=lambda a: tr(f"sto_axis_{a}", lang),
            key="sto_p_axis",
            help=tr("sto_axis_help", lang),
        )
        lbl_opts = ["index", "none", "full"]
        _sanitize_widget_state("sto_p_lbl", lbl_opts, "index")
        label_mode = st.selectbox(
            tr("sto_lbl", lang),
            lbl_opts,
            index=0,
            format_func=lambda m: tr(f"sto_lbl_{m}", lang),
            key="sto_p_lbl",
            help=tr("sto_lbl_help", lang),
        )
        show_boxes = st.checkbox(
            tr("sto_boxes", lang),
            value=False,
            key="sto_p_box",
            help=tr("sto_boxes_help", lang),
        )
        imgsz = st.selectbox(
            tr("sto_imgsz", lang),
            [640, 960, 1024, 1280],
            index=2,
            key="sto_p_imgsz",
            help=tr("sto_imgsz_help", lang),
        )
        return {
            "conf": conf,
            "iou": iou,
            "kpt_conf": kpt_conf,
            "axis_mode": axis_mode,
            "label_mode": label_mode,
            "show_boxes": show_boxes,
            "imgsz": int(imgsz),
        }

    with col_right:
        submitted, params = _render_right_sticky_panel(task_key, _sto_params_form)

    params_desc = (
        f"conf={params['conf']:.2f}, iou={params['iou']:.2f}, "
        f"kpt_conf≥{params['kpt_conf']:.2f}, axis={params['axis_mode']}, imgsz={params['imgsz']}"
        if lang == "en"
        else f"conf={params['conf']:.2f}, iou={params['iou']:.2f}, "
        f"kpt_conf≥{params['kpt_conf']:.2f}, 配對={params['axis_mode']}, imgsz={params['imgsz']}"
    )

    if ws["mode"] == "single":
        with col_left:
            if raw_img is None:
                st.info(tr("sto_empty_info", lang))
                return

            if submitted:
                res = stomata_analyzer.analyze_stomata(
                    raw_img,
                    calibration=cal,
                    conf=params["conf"],
                    iou=params["iou"],
                    kpt_conf_thresh=params["kpt_conf"],
                    axis_mode=params["axis_mode"],
                    imgsz=params["imgsz"],
                )
                summary = f"Stomata: {res.count} | Mean W/L: {res.mean_aperture_ratio:.3f}"
                annotated = draw_stomata_overlay(
                    raw_img,
                    res.measurements,
                    summary_text=summary,
                    label_mode=params["label_mode"],
                    show_boxes=params["show_boxes"],
                )
                ws["single_result"] = {
                    "res": res,
                    "annotated": annotated,
                    "cal_desc": _format_calibration_desc(cal, lang),
                    "params_desc": params_desc,
                    "is_calibrated": cal.is_calibrated,
                }
                ws["single_dirty"] = True

            sres = ws.get("single_result")
            if sres is None:
                _render_single_image_viewer(ws, task_key, None, "")
                st.info(tr("prompt_click_run_no_cal", lang))
                return

            res: stomata_analyzer.StomataResult = sres["res"]
            annotated: np.ndarray = sres["annotated"]
            _render_single_image_viewer(ws, task_key, annotated, tr("sto_legend", lang))

            with st.container(border=True):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric(tr("sto_m_count", lang), tr("sto_count_unit", lang, n=res.count))
                c2.metric(tr("sto_m_wl", lang), f"{res.mean_aperture_ratio:.3f}")
                if sres["is_calibrated"] and res.mean_length_um is not None:
                    c3.metric(tr("sto_m_lum", lang), f"{res.mean_length_um:.2f}")
                    c4.metric(tr("sto_m_wum", lang), f"{res.mean_width_um:.2f}")
                else:
                    c3.metric(tr("sto_m_lpx", lang), f"{res.mean_length_px:.1f}")
                    c4.metric(tr("sto_m_wpx", lang), f"{res.mean_width_px:.1f}")

                b1, b2 = st.columns([2.2, 1.3])
                sample_id = b1.text_input(tr("sample_group", lang), value=img_name, key="sto_sample_id")
                b2.write("")
                if b2.button(tr("add_single_rec", lang), type="primary", key="sto_add_rec", use_container_width=True):
                    rec = res.to_record(sample_id)
                    rec["比例尺設定"] = sres["cal_desc"]
                    rec["當次參數設定"] = sres["params_desc"]
                    _add_task_records(task_key, [rec], [img_name], [annotated])
                    ws["single_dirty"] = False
                    st.success(tr("added_single_ok", lang, sid=sample_id))

                if res.count > 0:
                    with st.expander(tr("sto_zoom_exp", lang), expanded=True):
                        idx_opts = list(range(len(res.measurements)))
                        _sanitize_widget_state("sto_zoom_pick", idx_opts, 0)
                        picked_idx = st.selectbox(
                            tr("sto_zoom_pick", lang),
                            idx_opts,
                            format_func=lambda idx: f"#{res.measurements[idx].index} (W/L={res.measurements[idx].aperture_ratio:.2f})",
                            key="sto_zoom_pick",
                        )
                        m_sel = res.measurements[picked_idx]
                        orig_z, ann_z = crop_stoma_zoom_pair(raw_img, m_sel, out_size=260)
                        zc1, zc2, zc3 = st.columns([1, 1, 1.1])
                        zc1.image(orig_z, caption=tr("sto_zoom_orig", lang, idx=m_sel.index))
                        zc2.image(ann_z, caption=tr("sto_zoom_ann", lang, idx=m_sel.index))
                        with zc3:
                            st.markdown(tr("sto_zoom_title", lang, idx=m_sel.index))
                            st.write(f"- {tr('sto_zoom_conf', lang)}: `{m_sel.conf:.3f}`")
                            if m_sel.length_um is not None:
                                st.write(f"- {tr('sto_zoom_l', lang)}: `{m_sel.length_um:.2f} μm` (`{m_sel.length_px:.1f} px`)")
                                st.write(f"- {tr('sto_zoom_w', lang)}: `{m_sel.width_um:.2f} μm` (`{m_sel.width_px:.1f} px`)")
                            else:
                                st.write(f"- {tr('sto_zoom_l', lang)}: `{m_sel.length_px:.1f} px`")
                                st.write(f"- {tr('sto_zoom_w', lang)}: `{m_sel.width_px:.1f} px`")
                            st.write(f"- {tr('sto_zoom_wl', lang)}: `{m_sel.aperture_ratio:.3f}`")

                    with st.expander(tr("sto_detail_exp", lang), expanded=False):
                        detail_df = translate_dataframe(res.to_detail_dataframe(sample_id), lang)
                        st.dataframe(detail_df, use_container_width=True)
                        st.download_button(
                            tr("sto_dl_det_csv", lang),
                            export_csv_bytes(detail_df),
                            file_name=f"{sample_id}_stomata_details.csv",
                            mime="text/csv",
                        )
        return

    with col_left:
        if submitted:
            if not batch_files:
                st.warning(tr("need_one_image", lang))
            else:
                shared_cal = st.session_state.get("shared_calibration")
                cal_desc = _format_calibration_desc(shared_cal, lang)
                rows: List[Dict] = []
                detail_frames: List[pd.DataFrame] = []
                gallery: List[Tuple[str, np.ndarray]] = []
                prog = st.progress(0.0)
                for idx, (fname, fbytes) in enumerate(batch_files):
                    img = load_image_from_bytes(fbytes)
                    res = stomata_analyzer.analyze_stomata(
                        img,
                        calibration=shared_cal,
                        conf=params["conf"],
                        iou=params["iou"],
                        kpt_conf_thresh=params["kpt_conf"],
                        axis_mode=params["axis_mode"],
                        imgsz=params["imgsz"],
                    )
                    annotated = draw_stomata_overlay(
                        img,
                        res.measurements,
                        summary_text=f"{fname}: {res.count} | W/L {res.mean_aperture_ratio:.2f}",
                        label_mode=params["label_mode"],
                        show_boxes=params["show_boxes"],
                    )
                    rec = res.to_record(fname)
                    rec["比例尺設定"] = cal_desc
                    rec["當次參數設定"] = params_desc
                    rows.append(rec)
                    if res.count > 0:
                        detail_frames.append(res.to_detail_dataframe(fname))
                    gallery.append((fname, annotated))
                    prog.progress((idx + 1) / len(batch_files))

                ws["batch_result"] = {
                    "rows": rows,
                    "gallery": gallery,
                    "detail_frames": detail_frames,
                }
                ws["batch_dirty"] = True

        _show_batch_results_panel(task_key, zip_prefix="stomata_batch")
        bres = ws.get("batch_result")
        if bres and bres.get("detail_frames"):
            all_det = translate_dataframe(pd.concat(bres["detail_frames"], ignore_index=True), lang)
            st.download_button(
                tr("sto_dl_batch_det_xls", lang),
                export_excel_bytes(all_det, sheet_name="Stomata_Details"),
                file_name="stomata_batch_details.xlsx",
                key="sto_batch_det_dl",
            )


def _render_records_page() -> None:
    lang = get_lang()
    st.header(page_label("records", lang))
    total = _total_record_count()

    if total == 0:
        st.info(tr("rec_empty", lang))
        return

    # Top global export & clear bar
    with st.container(border=True):
        c_stat, c_xlsx, c_zip, c_clr = st.columns([1.2, 1.3, 1.3, 1])
        c_stat.metric(tr("rec_total_metric", lang), tr("cum_unit", lang, n=total))

        sheets: Dict[str, pd.DataFrame] = {}
        all_zip_images: List[Tuple[str, bytes]] = []
        for tk in TASK_ORDER:
            recs = st.session_state["records_by_task"][tk]
            if recs:
                sheets[page_label(tk, lang)] = translate_dataframe(records_to_dataframe(recs), lang)
                all_zip_images.extend(_build_task_zip_images(tk))

        with c_xlsx:
            st.write("")
            st.download_button(
                tr("rec_dl_all_xls", lang),
                export_multisheet_excel_bytes(sheets),
                file_name="plantpatho_all_records.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        with c_zip:
            st.write("")
            st.download_button(
                tr("rec_dl_all_zip", lang),
                export_multi_task_zip(sheets, all_zip_images, prefix="plantpatho_all_records"),
                file_name="plantpatho_all_bundle.zip",
                mime="application/zip",
                use_container_width=True,
            )
        with c_clr:
            st.write("")
            if st.button(tr("rec_clear_all", lang), use_container_width=True, key="rec_clear_all"):
                st.session_state["pending_dialog"] = {"type": "clear_all_confirm"}
                st.rerun()

    st.divider()

    # Per-task separated scrollable sections
    del_col = tr("rec_del_col", lang)
    del_hdr = tr("rec_del_col_hdr", lang)
    for tk in TASK_ORDER:
        recs = st.session_state["records_by_task"][tk]
        if not recs:
            continue

        title = page_label(tk, lang)
        with st.container(border=True):
            st.subheader(tr("rec_sec_title", lang, title=title, n=len(recs)))
            df_raw = records_to_dataframe(recs)
            df_display_data = translate_dataframe(df_raw, lang)
            df_display = df_display_data.copy()
            df_display.insert(0, del_col, False)

            table_h = min(320, max(140, 46 + 35 * len(df_display)))
            edited = st.data_editor(
                df_display,
                height=table_h,
                use_container_width=True,
                hide_index=True,
                key=f"rec_editor_{tk}_{lang}",
                column_config={
                    del_col: st.column_config.CheckboxColumn(del_hdr, default=False, width="small"),
                },
            )

            # Sync edits to sample name / cell edits back to canonical schema
            edited_clean = edited.drop(columns=[del_col])
            if not edited_clean.equals(df_display_data):
                canonical_df = reverse_translate_records_df(edited_clean, lang)
                normalized_df = canonical_df.astype(object).where(pd.notnull(canonical_df), None)
                st.session_state["records_by_task"][tk] = normalized_df.to_dict(orient="records")
                _sync_cache()

            checked_indices = [int(i) for i, flag in enumerate(edited[del_col].tolist()) if bool(flag)]

            b_del, b_csv, b_xls, b_zip = st.columns(4)
            with b_del:
                if st.button(
                    tr("rec_del_btn", lang, n=len(checked_indices)),
                    disabled=len(checked_indices) == 0,
                    key=f"rec_del_{tk}",
                    use_container_width=True,
                ):
                    st.session_state["pending_dialog"] = {
                        "type": "delete_rows_confirm",
                        "task_key": tk,
                        "indices": checked_indices,
                    }
                    st.rerun()
            with b_csv:
                st.download_button(
                    tr("rec_dl_csv", lang),
                    export_csv_bytes(edited_clean),
                    file_name=f"{tk}_records.csv",
                    mime="text/csv",
                    key=f"rec_csv_{tk}",
                    use_container_width=True,
                )
            with b_xls:
                st.download_button(
                    tr("rec_dl_xls", lang),
                    export_excel_bytes(edited_clean, sheet_name=title),
                    file_name=f"{tk}_records.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"rec_xls_{tk}",
                    use_container_width=True,
                )
            with b_zip:
                task_imgs = _build_task_zip_images(tk)
                st.download_button(
                    tr("rec_dl_zip", lang),
                    export_bundle_zip(edited_clean, task_imgs, prefix=f"{tk}_records"),
                    file_name=f"{tk}_bundle.zip",
                    mime="application/zip",
                    key=f"rec_zip_{tk}",
                    use_container_width=True,
                )


def _weight_status_items(lang: str) -> List[Tuple[str, str, bool]]:
    """Return `(task_label, filename, exists)` tuples for the 4 trained YOLO weights."""
    leaf_w = lesion_profiler.find_leaf_weight()
    specs = [
        ("cfu", cfu_counter.WEIGHT_PATH, cfu_counter.WEIGHT_PATH.exists()),
        ("halo", halo_meter.WEIGHT_PATH, halo_meter.WEIGHT_PATH.exists()),
        ("lesion", leaf_w or lesion_profiler.LEAF_WEIGHT_PATH, leaf_w is not None),
        ("stomata", stomata_analyzer.WEIGHT_PATH, stomata_analyzer.WEIGHT_PATH.exists()),
    ]
    return [(page_label(tk, lang), str(path), ok) for tk, path, ok in specs]


def _render_home_page() -> None:
    lang = get_lang()
    st.header(tr("home_title", lang))
    st.caption(tr("home_subtitle", lang, version=APP_VERSION))
    st.markdown(tr("home_intro", lang))

    # 1. 4-Step Standard Workflow (SOP)
    with st.container(border=True):
        st.subheader(tr("home_sop_title", lang))
        s1, s2, s3, s4 = st.columns(4)
        for col, idx in ((s1, 1), (s2, 2), (s3, 3), (s4, 4)):
            with col:
                st.markdown(f"**{tr(f'home_sop_{idx}_t', lang)}**")
                st.caption(tr(f"home_sop_{idx}_d", lang))

    # 2. 6 Analysis Capability Cards with quick navigation buttons
    st.subheader(tr("home_tasks_title", lang))
    card_specs = [
        ("cfu", "home_card_cfu_meta", "home_card_cfu_desc"),
        ("halo", "home_card_halo_meta", "home_card_halo_desc"),
        ("mycelium", "home_card_myc_meta", "home_card_myc_desc"),
        ("lesion", "home_card_les_meta", "home_card_les_desc"),
        ("callose", "home_card_cal_meta", "home_card_cal_desc"),
        ("stomata", "home_card_sto_meta", "home_card_sto_desc"),
    ]
    for row_start in range(0, len(card_specs), 3):
        cols = st.columns(3)
        for col, (tk, meta_k, desc_k) in zip(cols, card_specs[row_start : row_start + 3]):
            with col:
                with st.container(border=True, height=295, vertical_alignment="distribute"):
                    with st.container():
                        st.markdown(f"**{page_label(tk, lang)}**")
                        st.caption(tr(meta_k, lang))
                        st.write(tr(desc_k, lang))
                    if st.button(tr("home_open_btn", lang), key=f"home_goto_{tk}", use_container_width=True):
                        st.session_state["active_page"] = tk
                        st.rerun()

    # 3. Photography & Preparation Guidelines
    with st.container(border=True):
        st.subheader(tr("home_photo_title", lang))
        p1, p2, p3 = st.columns(3)
        with p1:
            st.markdown(f"**{tr('home_photo_dish_t', lang)}**")
            st.markdown(tr("home_photo_dish_b", lang))
        with p2:
            st.markdown(f"**{tr('home_photo_leaf_t', lang)}**")
            st.markdown(tr("home_photo_leaf_b", lang))
        with p3:
            st.markdown(f"**{tr('home_photo_micro_t', lang)}**")
            st.markdown(tr("home_photo_micro_b", lang))

    # 4. Data Security + Version / Weights / Copyright
    c_priv, c_about = st.columns(2)
    with c_priv:
        with st.container(border=True, height="stretch"):
            st.subheader(tr("home_privacy_title", lang))
            st.markdown(tr("home_privacy_body", lang))
    with c_about:
        with st.container(border=True, height="stretch"):
            st.subheader(tr("home_about_title", lang))
            st.markdown(tr("set_about_meta", lang, version=APP_VERSION, author=APP_AUTHOR))
            for lbl, wpath, ok in _weight_status_items(lang):
                badge = f"✅ {tr('home_weights_ready', lang)}" if ok else f"⚠️ {tr('home_weights_missing', lang)}"
                st.caption(f"- **{lbl}** (`{wpath}`): {badge}")
            st.info(tr("home_disclaimer", lang))


def _render_settings_page() -> None:
    lang = get_lang()
    st.header(tr("set_header", lang))
    st.caption(tr("set_caption", lang))

    with st.container(border=True):
        st.subheader(tr("set_lang_sub", lang))
        st.caption(tr("set_lang_cap", lang))
        lang_opts = ["zh", "en"]
        _sanitize_widget_state("settings_lang_radio", lang_opts, lang)
        lang_choice = st.radio(
            tr("set_lang_radio", lang),
            lang_opts,
            index=0 if lang == "zh" else 1,
            format_func=lambda l: "繁體中文 (Traditional Chinese)" if l == "zh" else "English",
            horizontal=True,
            key="settings_lang_radio",
        )
        if lang_choice != st.session_state["lang"]:
            st.session_state["lang"] = lang_choice
            st.rerun()

    with st.container(border=True):
        st.subheader(tr("set_theme_sub", lang))
        st.caption(tr("set_theme_cap", lang))
        theme_opts = ["light", "dark"]
        _sanitize_widget_state("settings_theme_radio", theme_opts, "dark" if st.session_state["dark_mode"] else "light")
        theme_choice = st.radio(
            tr("set_theme_radio", lang),
            theme_opts,
            index=1 if st.session_state["dark_mode"] else 0,
            format_func=lambda t: tr(f"theme_{t}", lang),
            horizontal=True,
            key="settings_theme_radio",
        )
        new_dark = theme_choice == "dark"
        if new_dark != st.session_state["dark_mode"]:
            st.session_state["dark_mode"] = new_dark
            st.rerun()

    with st.container(border=True):
        st.subheader(tr("set_cache_sub", lang))
        cnt = cached_record_count()
        st.write(tr("set_cache_cnt", lang, cnt=cnt))
        if st.button(tr("set_cache_clear", lang), disabled=cnt == 0, key="set_clear_cache"):
            clear_records_cache()
            st.success(tr("set_cache_cleared", lang))
            st.rerun()

    with st.container(border=True):
        st.subheader(tr("set_about_sub", lang))
        st.markdown(tr("set_about_meta", lang, version=APP_VERSION, author=APP_AUTHOR))
        st.markdown(f"**{tr('set_weights_sub', lang)}**")
        for lbl, wpath, ok in _weight_status_items(lang):
            badge = f"✅ {tr('home_weights_ready', lang)}" if ok else f"⚠️ {tr('home_weights_missing', lang)}"
            st.caption(f"- **{lbl}** (`{wpath}`): {badge}")


def main() -> None:
    _init_session_state()
    lang = get_lang()

    with st.sidebar:
        st.title("🌿 PlantPatho-Vision")
        st.caption(tr("app_subtitle", lang))

        st.divider()
        st.markdown(f"**{tr('nav_title', lang)}**")
        cur_page = st.session_state["active_page"]
        nav_order = ["home", *TASK_ORDER, "records", "settings"]
        for pkey in nav_order:
            label = page_label(pkey, lang)
            if pkey == "home":
                label = f"🏠 {label}"
            elif pkey == "records":
                label = f"📊 {label} ({_total_record_count()})"
            elif pkey == "settings":
                label = f"⚙️ {label}"
            elif _is_page_dirty(pkey):
                label = f"{label} ●"

            btn_type = "primary" if cur_page == pkey else "secondary"
            if st.button(label, key=f"nav_{pkey}", type=btn_type, use_container_width=True):
                if pkey != cur_page:
                    if _is_page_dirty(cur_page):
                        st.session_state["pending_dialog"] = {
                            "type": "nav_confirm",
                            "from_page": cur_page,
                            "to_page": pkey,
                        }
                    else:
                        st.session_state["active_page"] = pkey
                    st.rerun()

        st.divider()
        st.caption(tr("sb_privacy_badge", lang))
        st.caption(f"PlantPatho-Vision `{APP_VERSION}`\n\n© 2026 {APP_AUTHOR} · MIT License")
        st.caption(tr("sb_research_only", lang))

    inject_theme_css(dark_mode=st.session_state["dark_mode"])

    # Auto-backup recovery prompt if fresh session detects local cache
    if (
        _total_record_count() == 0
        and not st.session_state["cache_banner_dismissed"]
        and has_cached_records()
    ):
        cnt = cached_record_count()
        with st.container(border=True):
            c_msg, c_rest, c_drop = st.columns([3, 1, 1])
            c_msg.info(tr("cache_detected", lang, cnt=cnt))
            if c_rest.button(tr("cache_restore", lang), type="primary", use_container_width=True):
                r_map, g_map = load_records_cache()
                for tk in TASK_ORDER:
                    st.session_state["records_by_task"][tk] = r_map.get(tk, [])
                    st.session_state["gallery_by_task"][tk] = g_map.get(tk, [])
                st.session_state["cache_banner_dismissed"] = True
                st.rerun()
            if c_drop.button(tr("cache_discard", lang), use_container_width=True):
                clear_records_cache()
                st.session_state["cache_banner_dismissed"] = True
                st.rerun()

    # Pop and show any pending confirmation dialog cleanly
    dialog_payload = st.session_state.pop("pending_dialog", None)
    if dialog_payload is not None:
        _show_confirm_dialog(dialog_payload)

    page = st.session_state["active_page"]
    if page == "home":
        _render_home_page()
    elif page == "cfu":
        _render_cfu_page()
    elif page == "halo":
        _render_halo_page()
    elif page == "mycelium":
        _render_mycelium_page()
    elif page == "lesion":
        _render_lesion_page()
    elif page == "callose":
        _render_callose_page()
    elif page == "stomata":
        _render_stomata_page()
    elif page == "settings":
        _render_settings_page()
    else:
        _render_records_page()


if __name__ == "__main__":
    main()
