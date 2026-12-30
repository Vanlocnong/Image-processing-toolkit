"""Khung "Bộ chữ" của tool Ocr (buổi 24): gõ dòng chữ trong ROI, bấm Dạy, xem các mẫu đã có.

Khung chỉ giữ và hiện bộ chữ. Tách ký tự và tạo mẫu là việc của OcrTool.teach, do viewer gọi vì cần ảnh và ROI.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QVBoxLayout

from ..core.text_rule import DIGITS, UPPER
from ..tools.ocr import Glyph, conflicts

# Chữ này mà chưa dạy thì bị đọc thành chữ kia, điểm vẫn trên 0.94: không ngưỡng nào chặn được (đo ở buổi 24, 14 / 36 ký tự). Chỉ có dạy đủ hoặc đặt mẫu chuỗi
LOOKALIKE = {"2": "Z", "Z": "2", "5": "S", "S": "5", "8": "B", "B": "8", "0": "O", "D": "O", "Q": "O", "G": "O", "O": "0", "F": "P", "H": "N", "N": "H", "M": "H", "K": "X", "X": "K"}
CELL_W, CELL_H, COLUMNS, ROWS_SHOWN = 34, 48, 9, 3


class FontBox(QGroupBox):
    teach_requested = Signal(str)
    changed = Signal(object)                 # bộ chữ mới sau khi bỏ bớt ký tự

    def __init__(self, parent=None):
        super().__init__("Bộ chữ", parent)
        self.font_: tuple[Glyph, ...] = ()
        self.text = QLineEdit()
        self.text.setPlaceholderText("Gõ đúng dòng chữ đang nằm trong ROI")
        self.text.returnPressed.connect(self._teach)
        self.teach_btn = QPushButton("Dạy từ ROI")
        self.teach_btn.clicked.connect(self._teach)
        self.forget_btn = QPushButton("Bỏ các ký tự này")
        self.forget_btn.setToolTip("Bỏ mọi mẫu của những ký tự đang gõ ở ô trên (vd. lúc trước dạy nhầm tên)")
        self.forget_btn.clicked.connect(self.forget)
        self.clear_btn = QPushButton("Xóa hết")
        self.clear_btn.clicked.connect(self.clear)
        self.strip = QLabel()
        self.strip.setToolTip("Mỗi ô là một mẫu đã dạy. Chữ nhỏ bên dưới là tên của mẫu: hai thứ phải là cùng một ký tự")
        self.strip_area = QScrollArea()             # dạy đủ 36 ký tự × 3 mẫu là 12 hàng: cuộn trong khung, không đẩy Tham số và Run xuống dưới
        self.strip_area.setWidget(self.strip)
        self.strip_area.setFrameShape(QScrollArea.Shape.NoFrame)
        self.strip_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.info = QLabel()
        self.info.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.teach_btn, 1)
        row.addWidget(self.forget_btn)
        row.addWidget(self.clear_btn)
        lay = QVBoxLayout(self)
        lay.addWidget(self.text)
        lay.addLayout(row)
        lay.addWidget(self.strip_area)
        lay.addWidget(self.info)
        self.show_font(())

    def _teach(self):
        self.teach_requested.emit(self.text.text())

    def forget(self):
        gone = set("".join(self.text.text().split()))
        left = tuple(g for g in self.font_ if g.char not in gone)
        if len(left) == len(self.font_):
            self.show_problem("Gõ vào ô trên những ký tự đã dạy mà bạn muốn bỏ")
            return
        self.changed.emit(left)

    def clear(self):
        if self.font_ and QMessageBox.question(self, "Xóa bộ chữ", f"Xóa cả {len(self.font_)} mẫu đã dạy?") == QMessageBox.StandardButton.Yes:
            self.changed.emit(())

    def show_problem(self, text: str):
        self.info.setStyleSheet("color: #e05050")
        self.info.setText(text)

    def show_font(self, font: tuple[Glyph, ...]):
        self.font_ = tuple(font)
        self.info.setStyleSheet("")
        self.info.setText(describe(self.font_))
        self.forget_btn.setEnabled(bool(font))
        self.clear_btn.setEnabled(bool(font))
        self.strip_area.setVisible(bool(font))
        if font:
            self.strip.setPixmap(font_pixmap(sorted(self.font_, key=lambda g: g.char)))
            self.strip.adjustSize()
            self.strip_area.setFixedHeight(min(self.strip.height(), ROWS_SHOWN * CELL_H))


def describe(font: tuple[Glyph, ...]) -> str:
    """Đã dạy gì, còn thiếu gì, cặp nào khó phân biệt. Thiếu ký tự là lỗi nguy hiểm nhất: chưa dạy B thì B trên hàng có thể bị đọc thành 8."""
    if not font:
        return "Chưa dạy ký tự nào. Run để xem cách tách chữ, rồi gõ dòng chữ đó và bấm Dạy từ ROI."
    have = {g.char for g in font}
    lines = [f"{len(have)} ký tự, {len(font)} mẫu."]
    for name, group in (("số", DIGITS), ("chữ cái", UPPER)):
        missing = [c for c in group if c not in have]
        if have & set(group) and missing:
            lines.append(f"Chưa dạy {name}: {' '.join(missing)}")
    risky = [f"{c} thành {LOOKALIKE[c]}" for c in LOOKALIKE if c not in have and LOOKALIKE[c] in have]
    if risky:
        lines.append(f"CHÚ Ý, chưa dạy nên có thể đọc nhầm: {', '.join(risky)}. Dạy thêm, hoặc đặt Mẫu chuỗi")
    pairs = conflicts(font)
    if pairs:
        lines.append("Dễ nhầm: " + ", ".join(f"{a}/{b}" for a, b, _ in pairs[:6]))
    return "\n".join(lines)


def font_pixmap(font: list[Glyph]) -> QPixmap:
    """Các mẫu xếp thành lưới, tên ký tự ở dưới từng mẫu."""
    rows = (len(font) + COLUMNS - 1) // COLUMNS
    out = QPixmap(QSize(COLUMNS * CELL_W, rows * CELL_H))
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.setFont(QFont("Consolas", 9))
    for i, g in enumerate(font):
        x, y = i % COLUMNS * CELL_W, i // COLUMNS * CELL_H
        img = np.ascontiguousarray(255 - g.image)
        p.drawImage(x + 1, y + 1, QImage(img.data, img.shape[1], img.shape[0], img.shape[1], QImage.Format.Format_Grayscale8).copy())
        p.setPen(QColor("#5B8DEF"))
        p.drawText(QRect(x, y + 33, CELL_W, 14), Qt.AlignmentFlag.AlignCenter, g.char)
    p.end()
    return out
