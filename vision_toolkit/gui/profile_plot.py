"""Đồ thị nhỏ tự vẽ bằng QPainter (không cần matplotlib).

Ba chế độ, chọn theo values của kết quả:
    có "profile" + "gradient"   Caliper / Finder: profile và gradient dọc hướng quét, vạch = cạnh
    có "histogram"              Histogram / Blob: histogram mức xám trong ROI, vạch = ngưỡng Blob,
                                dải tô = vùng mềm [t − s/2, t + s/2] khi softness > 0
    có "sfr" + "freq"           MTF/SFR: đường SFR theo tần số, vạch = MTF50, Nyquist, tần số đang đọc
"""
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
        self.hist = None
        self.threshold = None
        self.softness = 0.0
        self.sfr: dict | None = None

    def set_data(self, values: dict | None):
        if values and "profile" in values and "gradient" in values:
            self.profile = np.asarray(values["profile"], float)
            self.gradient = np.asarray(values["gradient"], float)
            self.origin = float(values.get("origin", 0.0))
            self.edges = list(values.get("edges", []))
        else:
            self.profile = self.gradient = None
            self.edges = []
        h = values.get("histogram") if values else None
        self.hist = np.asarray(h, float) if h is not None and self.profile is None else None
        self.threshold = values.get("threshold") if values else None
        self.softness = float(values.get("softness", 0.0)) if values else 0.0
        self.sfr = values if values and "sfr" in values and "freq" in values else None
        self.update()

    def _paint_sfr(self, p: QPainter):
        """SFR 0..1 cy/px. Bên phải Nyquist tô nền tối hơn: cảm biến không ghi đúng được chi tiết ở đó."""
        v = self.sfr
        area = QRectF(self.rect()).adjusted(34, 20, -10, -20)
        top = max(1.05, float(v["sfr"][v["freq"] <= 0.5].max()) * 1.05)
        x_of = lambda f: area.left() + f * area.width()
        y_of = lambda m: area.bottom() - min(max(m, 0.0), top) / top * area.height()
        p.fillRect(QRectF(x_of(0.5), area.top(), area.width() / 2, area.height()), QColor(16, 16, 16))
        for m in (0, 0.5, 1):
            p.setPen(QPen(QColor(80, 80, 80), 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(area.left(), y_of(m)), QPointF(area.right(), y_of(m)))
            p.setPen(QColor(150, 150, 150))
            p.drawText(QPointF(6, y_of(m) + 4), f"{m:g}")
        for f in (0, 0.25, 0.5, 0.75, 1):
            text = f"{f:g}"
            w = p.fontMetrics().horizontalAdvance(text)
            p.drawText(QPointF(min(x_of(f) - w / 2, self.width() - w - 4), self.height() - 5), text)
        p.setPen(QPen(PROFILE_COLOR, 1.6))
        p.drawPolyline(QPolygonF([QPointF(x_of(f), y_of(m)) for f, m in zip(v["freq"], v["sfr"])]))
        p.setPen(QPen(GRADIENT_COLOR, 1.2, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(x_of(v["at_freq"]), area.bottom()), QPointF(x_of(v["at_freq"]), y_of(v["mtf_f"])))
        amber = QColor(255, 200, 60)
        if v["mtf50"] is not None:
            p.setPen(QPen(amber, 1.4))
            p.drawLine(QPointF(x_of(v["mtf50"]), area.bottom()), QPointF(x_of(v["mtf50"]), y_of(0.5)))
        # Chú thích nằm trên cùng, ngoài vùng vẽ: không bao giờ đè lên đường cong
        x = 8.0
        for text, color in (("SFR theo cy/px", QColor(160, 160, 160)),
                            ("MTF50 —" if v["mtf50"] is None else f"MTF50 = {v['mtf50']:.3f}", amber),
                            (f"MTF({v['at_freq']:g}) = {v['mtf_f']:.3f}", GRADIENT_COLOR),
                            ("nền tối: quá Nyquist", QColor(130, 130, 130))):
            p.setPen(color)
            p.drawText(QPointF(x, 13), text)
            x += p.fontMetrics().horizontalAdvance(text) + 18

    def _paint_histogram(self, p: QPainter):
        """Cột dọc theo √(số pixel): đỉnh nền to gấp trăm lần vật nhỏ vẫn còn thấy được đỉnh của vật."""
        area = QRectF(self.rect()).adjusted(8, 18, -8, -18)
        n = len(self.hist)
        x_of = lambda v: area.left() + (v + 0.5) / n * area.width()
        h = np.sqrt(self.hist)
        top = float(h.max()) or 1.0
        if self.threshold is not None and self.softness > 0:
            lo, hi = self.threshold - self.softness / 2, self.threshold + self.softness / 2
            p.fillRect(QRectF(x_of(lo), area.top(), x_of(hi) - x_of(lo), area.height()), QColor(255, 200, 60, 40))
        p.setPen(QPen(PROFILE_COLOR, 1))
        for i, v in enumerate(h):
            if v > 0:
                x = x_of(i)
                p.drawLine(QPointF(x, area.bottom()), QPointF(x, area.bottom() - v / top * area.height()))
        if self.threshold is not None:
            x = x_of(self.threshold + 0.5)                  # ngưỡng t: pixel > t là vật ⇒ vạch giữa t và t + 1
            p.setPen(QPen(QColor(255, 200, 60), 1.5))
            p.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
            p.drawText(QPointF(x + 3, area.top() + 10), f"t = {self.threshold:g}")
        p.setPen(QColor(160, 160, 160))
        p.drawText(QPointF(8, 12), "histogram (trục dọc √số pixel)")
        p.setPen(QColor(140, 140, 140))
        p.drawText(QPointF(area.left(), self.height() - 4), "0")
        p.drawText(QPointF(area.right() - 20, self.height() - 4), f"{n - 1}")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(30, 30, 30))
        p.setFont(QFont("Consolas", 8))
        if self.hist is not None and self.hist.sum() > 0:
            self._paint_histogram(p)
            return
        if self.sfr is not None:
            self._paint_sfr(p)
            return
        if self.profile is None or len(self.profile) < 2:
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Profile (Caliper), histogram (Histogram, Blob) hoặc SFR (MtfSfr) hiện ở đây sau khi chạy")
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
