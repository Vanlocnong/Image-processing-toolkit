"""Đồ thị nhỏ profile + gradient của Caliper, tự vẽ bằng QPainter (không cần matplotlib)."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

PROFILE_COLOR = QColor(210, 210, 210)
GRADIENT_COLOR = QColor(90, 160, 255)


class ProfilePlot(QWidget):
    """Trục ngang = pos (cùng đơn vị với kết quả Caliper). Profile và gradient mỗi đường tự co giãn
    theo trục dọc riêng; vạch dọc = vị trí cạnh (xanh lá tối→sáng, đỏ sáng→tối)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.profile = self.gradient = None
        self.origin = 0.0
        self.edges: list[dict] = []

    def set_data(self, values: dict | None):
        if values and "profile" in values and "gradient" in values:
            self.profile = np.asarray(values["profile"], float)
            self.gradient = np.asarray(values["gradient"], float)
            self.origin = float(values.get("origin", 0.0))
            self.edges = list(values.get("edges", []))
        else:
            self.profile = self.gradient = None
            self.edges = []
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(30, 30, 30))
        p.setFont(QFont("Consolas", 8))
        if self.profile is None or len(self.profile) < 2:
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Profile / gradient hiện ở đây sau khi chạy Caliper")
            return
        area = QRectF(self.rect()).adjusted(8, 18, -8, -18)
        n = len(self.profile)
        x_of = lambda i: area.left() + (i / (n - 1)) * area.width()

        def curve(data, color):
            lo, hi = float(data.min()), float(data.max())
            span = hi - lo or 1.0
            y_of = lambda v: area.bottom() - (v - lo) / span * area.height()
            p.setPen(QPen(color, 1.3))
            p.drawPolyline(QPolygonF([QPointF(x_of(i), y_of(v)) for i, v in enumerate(data)]))
            return y_of

        curve(self.profile, PROFILE_COLOR)
        y_g = curve(self.gradient, GRADIENT_COLOR)
        p.setPen(QPen(QColor(90, 160, 255, 90), 1, Qt.PenStyle.DotLine))
        p.drawLine(QPointF(area.left(), y_g(0)), QPointF(area.right(), y_g(0)))   # gradient = 0

        for e in self.edges:
            x = x_of(e["pos"] - self.origin)
            green = e["polarity"] == "dark_to_light"
            p.setPen(QPen(QColor(60, 200, 80) if green else QColor(230, 60, 60), 1.2))
            p.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
            p.drawText(QPointF(x + 3, area.top() + 10), f"{e['pos']:.2f}")

        p.setPen(QColor(160, 160, 160))
        p.drawText(QPointF(8, 12), "profile")
        p.setPen(GRADIENT_COLOR)
        p.drawText(QPointF(60, 12), "gradient")
        p.setPen(QColor(140, 140, 140))
        p.drawText(QPointF(area.left(), self.height() - 4), f"pos {self.origin:.1f}")
        end = f"{self.origin + n - 1:.1f}"
        p.drawText(QPointF(area.right() - 7 * len(end), self.height() - 4), end)
