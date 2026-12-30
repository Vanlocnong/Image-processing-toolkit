"""Bản đồ UI: chụp một phần cửa sổ, khoanh và đánh số từng chỗ, rồi ghi bảng giải thích đúng theo các số đó.

Luật của dự án (28/12/2026): UI có gì mới thì phải có trong bản đồ này và trong báo cáo của buổi.
Vị trí khung lấy thẳng từ widget đang hiện (không gõ tọa độ tay), nên UI đổi chỗ thì chụp lại là khung vẫn đúng.
Số nằm ở lề trái / phải của ảnh, không bao giờ đè lên chữ trong cửa sổ.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

MARK = QColor("#D0006F")        # không trùng xanh / đỏ của ĐẠT / KHÔNG ĐẠT, cũng không trùng màu dây
MARGIN, SCALE, R = 40, 2, 10


@dataclass
class Mark:
    rect: QRect                 # vùng được khoanh, tọa độ của widget được chụp
    what: str                   # tên trên UI
    does: str                   # làm gì, bấm vào thì sao
    side: str = "right"         # số nằm ở lề nào: right, left, top
    pad: int = 0                # nới khung ra ngoài, để khung không đè lên chữ của một dòng chữ sát mép


@dataclass
class UiMap:
    out: Path
    title: str
    rel: str = ""                                   # đường dẫn ảnh ghi trong Markdown
    lines: list[str] = field(default_factory=list)
    count: int = 0
    pictures: int = 0

    def add(self, name: str, title: str, how: str, widget: QWidget, marks: list[Mark], crop: QRect | None = None,
            letters: bool = False):
        """Chụp widget (hoặc phần crop), đánh số tiếp theo số đang có, thêm một mục vào bản đồ. letters: ảnh tổng quan, đánh A, B, C và không tính vào số."""
        crop = crop or widget.rect()
        self.pictures += 1
        name = f"{self.pictures:02d}_{name}"           # tên file theo đúng thứ tự trong báo cáo
        tags = [chr(65 + i) if letters else str(self.count + 1 + i) for i in range(len(marks))]
        self._draw(name, widget, marks, crop, tags)
        self.count += 0 if letters else len(marks)
        self.lines += [f"### {title}", "", f"Mở ra: {how}", "", f"![{title}]({self.rel}{name}.png)", "",
                       "| Số | Trên màn hình | Để làm gì |", "|---|---|---|"]
        self.lines += [f"| {tag} | {m.what} | {m.does} |" for tag, m in zip(tags, marks)] + [""]

    def _draw(self, name, widget, marks, crop, tags):
        left = MARGIN if any(m.side == "left" for m in marks) else 8
        right = MARGIN if any(m.side == "right" for m in marks) else 8
        top = 30 if any(m.side == "top" for m in marks) else 8
        pm = QPixmap((crop.width() + left + right) * SCALE, (crop.height() + top + 8) * SCALE)
        pm.setDevicePixelRatio(SCALE)
        pm.fill(QColor("white"))
        shot = QPixmap(widget.size() * SCALE)
        shot.setDevicePixelRatio(SCALE)
        QWidget.render(widget, shot)          # khung ảnh (QGraphicsView) có hàm render riêng, không chụp thanh cuộn và nhãn
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.drawPixmap(QPoint(left, top), shot, QRect(crop.topLeft() * SCALE, crop.size() * SCALE))
        p.translate(left - crop.x(), top - crop.y())
        font = QFont(p.font())
        font.setPixelSize(13)
        font.setBold(True)
        p.setFont(font)
        for tag, m in zip(tags, marks):
            r = QRectF(m.rect.intersected(crop)).adjusted(1 - m.pad, 1 - m.pad, m.pad - 1, m.pad - 1)
            if m.side == "top":
                start, end = QPointF(r.center().x(), r.top()), QPointF(r.center().x(), crop.y() - top + R + 2)
            else:
                x = crop.right() + 1 + right / 2 if m.side == "right" else crop.x() - left / 2
                start, end = QPointF(r.right() if m.side == "right" else r.left(), r.center().y()), QPointF(x, r.center().y())
            p.setPen(QPen(MARK, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r, 4, 4)
            p.drawLine(start, end)
            dot = QRectF(end.x() - R, end.y() - R, 2 * R, 2 * R)
            p.setBrush(MARK)
            p.drawEllipse(dot)
            p.setPen(QColor("white"))
            p.drawText(dot, Qt.AlignmentFlag.AlignCenter, tag)
        p.end()
        pm.save(str(self.out / f"{name}.png"))

    def write(self, file: Path):
        file.write_text("\n".join([f"## {self.title}", "", *self.lines]), encoding="utf-8")


def where(child: QWidget, parent: QWidget, rect: QRect | None = None) -> QRect:
    """Khung của child (hoặc một phần của nó) trong tọa độ của parent."""
    r = rect or child.rect()
    return QRect(child.mapTo(parent, r.topLeft()), r.size())
