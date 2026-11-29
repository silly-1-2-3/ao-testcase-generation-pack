"""Deprecated shim: xlsx export logic lives in web/xlsx_export.py (single source)."""
import sys
from pathlib import Path

_WEB_DIR = str(Path(__file__).resolve().parent.parent / "web")
if _WEB_DIR not in sys.path:
    sys.path.insert(0, _WEB_DIR)

from xlsx_export import build_ao_workbook, build_simple_workbook  # noqa: E402,F401
