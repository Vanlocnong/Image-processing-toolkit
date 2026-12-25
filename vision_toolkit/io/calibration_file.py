"""Lưu / nạp hiệu chuẩn pixel → mm ra file JSON (buổi 18). Cùng cách làm với io/tool_file.py.

File riêng để một camera hiệu chuẩn một lần, dùng cho nhiều job. Khi gắn vào Pipeline thì job giữ một BẢN SAO: hiệu chuẩn lại camera
không âm thầm làm đổi số đo của job cũ.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..calibration.pixel_to_mm import Calibration


def save_calibration(path, calib: Calibration) -> Path:
    path = Path(path)
    path.write_text(json.dumps(calib.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_calibration(path) -> Calibration:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"File JSON hỏng ở dòng {exc.lineno}, cột {exc.colno}: {exc.msg}") from None
    return Calibration.from_dict(d)
