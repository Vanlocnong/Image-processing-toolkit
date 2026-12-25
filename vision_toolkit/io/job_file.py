"""Nhìn vào file .json để biết nó là loại job nào (buổi 15), không cần người dùng nhớ mở bằng menu nào.

Mỗi file tự khai loại của mình ở trường "format". Tên file không đáng tin: người dùng đặt tên tùy ý.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..calibration.pixel_to_mm import FORMAT as CALIBRATION_FORMAT
from ..core.pipeline import FORMAT as PIPELINE_FORMAT
from .tool_file import FORMAT as TOOL_FORMAT

TOOL, PIPELINE, CALIBRATION = "tool", "pipeline", "calibration"


def job_kind(path: str | Path) -> str:
    """"tool" (một Tool + ROI) hoặc "pipeline" / "calibration" (px → mm). File khác: ValueError nói rõ vì sao."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"File JSON hỏng ở dòng {exc.lineno}, cột {exc.colno}: {exc.msg}") from None
    except UnicodeDecodeError:
        raise ValueError("File không phải JSON dạng chữ UTF-8") from None
    fmt = d.get("format") if isinstance(d, dict) else None
    if fmt == TOOL_FORMAT:
        return TOOL
    if fmt == PIPELINE_FORMAT:
        return PIPELINE
    if fmt == CALIBRATION_FORMAT:
        return CALIBRATION
    raise ValueError(f"Không phải file của Vision Toolkit (format = {fmt!r}, cần {TOOL_FORMAT!r} hoặc {PIPELINE_FORMAT!r})")
