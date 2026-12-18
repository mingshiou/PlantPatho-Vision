# AGENTS.md — PlantPatho-Vision Working Guide

Guidance for AI coding agents working in `/Users/mingshiou/Desktop/PlantPatho-Vision`.

## Project Identity & Runtime Constraints
- **Product**: `PlantPatho-Vision` (`v1.0.0`, `© 2026 MingShiou`, MIT License in `LICENSE`) — local offline Streamlit web app for plant pathology & microbial image phenotyping.
- **Privacy & Offline Guarantee**: All image processing and YOLO inference execute strictly locally. `.streamlit/config.toml` sets `[browser] gatherUsageStats = false`; preserve this setting and never introduce external network calls or telemetry during runtime.
- **Authoritative Spec**: User-facing feature specs and directory overview live in `PlantPatho-Vision.md`; keep it synchronized when adding, removing, or changing user-visible capabilities.

## Environment & Verification Commands
- **Virtualenv**: `.venv/` (Python 3.9+, dependencies in `requirements.txt` and `requirements-dl.txt`; one-click launchers `run.command` / `run.bat`).
- **Run App**:
  ```bash
  .venv/bin/streamlit run app.py --server.headless false
  ```
- **Run Test Suite** (run after every code/i18n edit):
  ```bash
  .venv/bin/python -m pytest -v tests/
  ```
- **Import & Streamlit UI Smoke Check** (run after UI/routing/i18n edits):
  ```bash
  .venv/bin/python -c "import app; print('app import ok')"
  ```
  Plus `streamlit.testing.v1.AppTest` navigation across `home`, all 6 task pages, `records`, and `settings` in both `zh` and `en`.

## Architecture & Module Map
- `app.py`: Streamlit entry point (`APP_VERSION = "v1.0.0"`, `APP_AUTHOR = "MingShiou"`).
  - Pages (`active_page` defaults to `"home"`): `"home"` (Overview, 4-step SOP, 6 quick-launch cards, photography guidelines, privacy & weights status), 6 task pages (`cfu`, `halo`, `mycelium`, `lesion`, `callose`, `stomata`), `"records"`, and `"settings"`.
  - Sidebar footer displays the local offline badge, version, copyright/license, and Research Use Only notice.
- `modules/`: Pure analysis & calibration logic (keep UI-agnostic; return typed `@dataclass` results with `.to_record(sample_name)`):
  - `calibration.py`: `ScaleCalibration` (`dish_auto`, `two_point`, `manual`, `uncalibrated`), `detect_petri_dish`, `build_dish_inner_mask`.
  - `yolo_loader.py`: Cached Ultralytics YOLO loader (`load_yolo_model`, `find_class_id`).
  - `cfu_counter.py`: YOLOv8n (`weights/cfu_yolov8n.pt`), outside-dish filtering, `>2.5×` median merged-cluster count estimation.
  - `halo_meter.py`: Dual-engine inhibition zone meter (`weights/halo_yolov8n_seg.pt` measuring every detected `source`, recording `0 mm²` if no `halo`, plus OpenCV fallback supporting `disc`, `well`, `colony`).
  - `mycelium_growth.py`: Training-free clean-agar CIELAB $\Delta E$ + polarity-gated Top-Hat/Black-Hat filament enhancement + `margin_ratio=0.83` + `_apply_rim_radial_gap_guard` + inhibition rate with optional agar-plug subtraction.
  - `lesion_profiler.py`: Leaf extraction (`find_leaf_weight()` -> `weights/leaf_yolov8n_seg.pt` / `lesion_yolov8n_seg.pt`, or solid white/black background auto-extraction) + HSV/CIELAB (`Healthy` / `Chlorosis` / `Necrosis`) + custom 0–5 `DSIGradeThresholds` + `compute_dsi()`. Note: `lesion_profiler` exposes `find_leaf_weight()` and `LEAF_WEIGHT_PATH`, not `WEIGHT_PATH`.
  - `callose_counter.py`: White Top-Hat background/vein removal + LoG blob detection + aspect-ratio vein filtering.
  - `stomata_analyzer.py`: YOLOv8n-pose (`weights/stomata_pose.pt`, default `imgsz=1024`), order-independent 4-keypoint axis pairing (`01_23`, `auto`, `02_13`), `to_detail_dataframe()`.
- `utils/`:
  - `i18n.py`: Bilingual (`"zh"` default / `"en"`) UI strings (`TRANSLATIONS`, `PAGE_LABELS_I18N`), `tr()`, `page_label()`, `translate_dataframe()`, `reverse_translate_records_df()`.
  - `ui_theme.py`: `inject_theme_css(dark_mode=...)` (Light scientific / Dark eye-care forest green) and sticky right-panel CSS (`.ppv-sticky-marker`).
  - `session_cache.py`: Local `.cache/session_records/` JSON + PNG backup (`save_records_cache`, `load_records_cache`, `clear_records_cache`).
  - `exporter.py`: `make_annotated_filename()` (`<stem>_<TaskSuffix>.png`), UTF-8-SIG CSV, multi-sheet Excel, ZIP bundles.
  - `visualizer.py`: High-contrast overlays and `crop_stoma_zoom_pair()`.
  - `image_io.py`, `demo_samples.py`: Image loading/resizing/PNG encoding and synthetic test helpers.
- `scripts/reorder_stomata_pose_labels.py`: Label preprocessing utility for 4-keypoint stomata YOLO-pose datasets.
- `weights/`: Trained `.pt` weights (`cfu_yolov8n.pt`, `halo_yolov8n_seg.pt`, `leaf_yolov8n_seg.pt`, `stomata_pose.pt`).
- `tests/`: Automated unit & integration tests (`test_phase1.py`, `test_ui_helpers.py`, `test_yolo_modules.py`).

## Critical Invariants (Do Not Break)
1. **Canonical Record Schema & Bilingual Parity**:
   - `modules/*.py` `to_record()`, `st.session_state["records_by_task"]`, and `.cache/session_records/` always store **canonical Chinese keys and categorical values**.
   - Translate tables and sheet names **only at display/export time** via `translate_dataframe(df, lang)`, and reverse-map `st.data_editor` edits via `reverse_translate_records_df(edited, lang)` before saving back to `session_state`/cache so switching languages never splits columns.
   - Keep `TRANSLATIONS["zh"]` and `TRANSLATIONS["en"]`, `PAGE_LABELS_I18N["zh"]` and `["en"]`, and `COL_EN_MAP` / `VAL_EN_MAP` in exact parity (`test_i18n_keys_and_page_labels_complete` enforces key parity).
2. **Language-Safe Widget State**:
   - Never pass localized display strings as raw `options` for stateful `st.radio` / `st.selectbox`. Use canonical option codes (e.g. `["single", "batch"]`, `["overlay", "original"]`, `["zh", "en"]`, `["light", "dark"]`) paired with `format_func` and `_sanitize_widget_state(key, valid_options, default)` so switching languages never invalidates widget state.
   - Keep the mtime-based `importlib.reload(_i18n_mod)` guard at the top of `app.py` so Streamlit hot-reloads pick up `utils/i18n.py` changes cleanly.
3. **Explicit Apply & Data-Loss Guards**:
   - Task parameters stay inside `_render_right_sticky_panel`'s `st.form` (apply on submit, never rerun heavy inference on slider drag).
   - Guard dirty workspace navigation, image overwrite/removal, row deletion, and clear-all actions with `@st.dialog` confirmations (`_show_confirm_dialog_zh` / `_show_confirm_dialog_en`).
   - Always call `.validate()` before updating `st.session_state["dsi_thresholds"]`.
4. **Test & File Safety**:
   - `pytest` runs without touching user `.cache/` (`tmp_path` + `monkeypatch` in tests). Preserve clean separation between `tests/` fixtures and live `.cache/` or `weights/`.
