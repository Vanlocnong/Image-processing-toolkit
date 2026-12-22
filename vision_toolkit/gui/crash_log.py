"""Bắt lỗi không lường trước: ghi traceback ra file và báo bằng hộp thoại (buổi 13).

Bản .exe kiểu cửa sổ không có console, nên sys.stderr là None: traceback của Python biến mất, người dùng chỉ
thấy "bấm mà không có gì xảy ra". Python gọi sys.excepthook cho mọi exception không ai bắt; PySide6 cũng gọi nó
khi một slot (hàm nối với nút bấm) văng lỗi. Thay hàm này là bắt được cả hai.
"""
from __future__ import annotations

import datetime
import sys
import traceback
from pathlib import Path

MAX_BYTES = 1_000_000


def write_log(path: Path, text: str) -> bool:
    """Ghi nối vào file log. Không bao giờ văng lỗi: hàm này chạy khi đã có lỗi rồi."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if path.exists() and path.stat().st_size > MAX_BYTES else "a"   # quá 1 MB thì ghi lại từ đầu
        with open(path, mode, encoding="utf-8") as f:
            f.write(text)
        return True
    except OSError:
        return False


def install(path: Path, version: str, show_dialog: bool = True) -> None:
    showing = False

    def hook(exc_type, exc, tb):
        nonlocal showing
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        saved = write_log(path, f"\n===== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} · {version} =====\n{text}")
        if sys.stderr is not None:
            sys.stderr.write(text)
        # Lỗi khi vẽ (paintEvent) lặp lại nhiều lần mỗi giây: chỉ một hộp thoại cùng lúc.
        if not show_dialog or showing:
            return
        from PySide6.QtWidgets import QApplication, QMessageBox
        if QApplication.instance() is None:
            return
        showing = True
        try:
            where = f"Chi tiết đã ghi vào:\n{path}" if saved else "Không ghi được file log."
            QMessageBox.critical(None, "Vision Toolkit gặp lỗi", f"{exc_type.__name__}: {exc}\n\n{where}")
        finally:
            showing = False

    sys.excepthook = hook
