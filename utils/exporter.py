"""CSV, multi-sheet Excel, and annotated image ZIP export utilities."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Set, Tuple

import pandas as pd

TASK_ZIP_SUFFIXES: Dict[str, str] = {
    "cfu": "CFU",
    "halo": "Halo",
    "mycelium": "Mycelium",
    "lesion": "Lesion",
    "callose": "Callose",
    "stomata": "Stomata",
}


def make_annotated_filename(
    orig_name: str,
    task_key: str,
    used_names: Optional[Set[str]] = None,
) -> str:
    """Format annotated PNG filename as `<original_stem>_<TaskSuffix>.png`, deduplicating safely."""
    base = orig_name.split("#")[0].strip() or "image"
    stem = Path(base).stem or "image"
    suffix = TASK_ZIP_SUFFIXES.get(task_key, task_key.upper())
    candidate = f"{stem}_{suffix}.png"
    if used_names is None:
        return candidate
    if candidate not in used_names:
        used_names.add(candidate)
        return candidate
    idx = 2
    while True:
        alt = f"{stem}_{idx}_{suffix}.png"
        if alt not in used_names:
            used_names.add(alt)
            return alt
        idx += 1


def records_to_dataframe(records: Sequence[Dict]) -> pd.DataFrame:
    """Convert accumulated measurement records into a clean pandas DataFrame."""
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(list(records))


def export_csv_bytes(df: pd.DataFrame) -> bytes:
    """Export DataFrame to UTF-8-SIG CSV bytes (Excel-friendly for Traditional Chinese)."""
    return df.to_csv(index=False).encode("utf-8-sig")


def _autofit_sheet(ws) -> None:
    for col_cells in ws.columns:
        max_len = 0
        col_letter = col_cells[0].column_letter
        for cell in col_cells:
            val = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(val))
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 48)


def export_excel_bytes(df: pd.DataFrame, sheet_name: str = "Results") -> bytes:
    """Export DataFrame to an Excel .xlsx workbook in memory."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
        _autofit_sheet(writer.sheets[sheet_name[:31]])
    return buf.getvalue()


def export_multisheet_excel_bytes(sheets: Dict[str, pd.DataFrame]) -> bytes:
    """Export multiple task DataFrames into one Excel workbook with separate sheets."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        written = 0
        for sheet_name, df in sheets.items():
            if df.empty:
                continue
            safe_name = sheet_name[:31]
            df.to_excel(writer, index=False, sheet_name=safe_name)
            _autofit_sheet(writer.sheets[safe_name])
            written += 1
        if written == 0:
            pd.DataFrame().to_excel(writer, index=False, sheet_name="Empty")
    return buf.getvalue()


def export_bundle_zip(
    df: pd.DataFrame,
    annotated_images: Sequence[Tuple[str, bytes]],
    prefix: str = "plantpatho_results",
) -> bytes:
    """Bundle single-task CSV, Excel, and annotated PNG images into a ZIP archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        if not df.empty:
            zf.writestr(f"{prefix}.csv", export_csv_bytes(df))
            zf.writestr(f"{prefix}.xlsx", export_excel_bytes(df))
        for filename, img_bytes in annotated_images:
            zf.writestr(f"annotated/{filename}", img_bytes)
    return buf.getvalue()


def export_multi_task_zip(
    sheets: Dict[str, pd.DataFrame],
    annotated_images: Iterable[Tuple[str, bytes]],
    prefix: str = "plantpatho_records",
) -> bytes:
    """Bundle multi-sheet Excel, per-task CSVs, and annotated PNG images into one ZIP."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        non_empty = {k: v for k, v in sheets.items() if not v.empty}
        if non_empty:
            zf.writestr(f"{prefix}.xlsx", export_multisheet_excel_bytes(non_empty))
            for name, df in non_empty.items():
                zf.writestr(f"csv/{name}.csv", export_csv_bytes(df))
        for filename, img_bytes in annotated_images:
            zf.writestr(f"annotated/{filename}", img_bytes)
    return buf.getvalue()
