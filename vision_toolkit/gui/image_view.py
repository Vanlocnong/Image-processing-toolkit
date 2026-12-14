"""ImageView — vùng hiển thị ảnh: zoom, kéo ảnh, vẽ/sửa ROI bằng chuột, vẽ kết quả của Tool.

Ba hệ tọa độ:

    màn hình (viewport, px màn hình)  ──mapToScene──▶  scene  ==  tọa độ ảnh (x, y)

Ảnh được đặt lệch (−0.5, −0.5) trong scene. Lý do: pixmap vẽ pixel i phủ đoạn [i, i+1) nên tâm ở i + 0.5,
còn toolkit quy ước tâm pixel là số nguyên (pixel 150 phủ 149.5 → 150.5). Dời ảnh nửa pixel thì
tọa độ scene trùng đúng tọa độ ảnh của Tool: cạnh Caliper ở x = 150.306 hiện đúng chỗ 150.306,
không cần cộng trừ 0.5 ở bất kỳ đâu khác.

File này chỉ lo phần Qt (sự kiện chuột, vẽ). Hình học ROI nằm ở roi_edit.py, thuật toán ở tools/.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView

from ..core.tool import Graphic
from . import roi_edit as re_
from .qt_image import gray_to_qimage, to_display_u8

HANDLE_PX = 7          # cạnh hình vuông tay nắm, px màn hình
HIT_PX = 8             # bán kính bắt chuột quanh tay nắm, px màn hình
ROTATE_PX = 28         # tay nắm xoay cách cạnh +u bao nhiêu px màn hình
GRID_MIN_ZOOM = 8.0    # từ mức zoom này trở lên vẽ lưới pixel
ROI_COLOR = QColor(0, 170, 255)


class ImageView(QGraphicsView):
    roi_changed = Signal(object)      # RoiShape | None — trong lúc kéo (liên tục)
    roi_committed = Signal(object)    # RoiShape | None — thả chuột / đặt bằng code
    cursor_moved = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setOffset(-0.5, -0.5)
        # Không làm mịn khi phóng to: muốn thấy từng pixel là một ô vuông.
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.FastTransformation)
        self.scene().addItem(self._pixmap_item)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setMouseTracking(True)
        self.setBackgroundBrush(QColor(40, 40, 40))
        # drawForeground vẽ cả ROI lẫn kết quả; cập nhật toàn bộ viewport cho đơn giản.
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)

        self.image: np.ndarray | None = None
        self.roi: re_.RoiShape | None = None
        self.roi_kind = re_.RECT
        self.graphics: list[Graphic] = []
        self.scan_axis: str | None = None   # "x"/"y": vẽ mũi tên chiều quét của Tool; None = không vẽ
        self._drag = None              # (handle, roi lúc bấm, điểm bấm) hoặc ("create", None, điểm bấm)
        self._pan = None               # điểm bấm chuột giữa/phải (px màn hình)

    # ------------------------------------------------------------------ dữ liệu

    def set_image(self, image: np.ndarray):
        self.image = image
        self._pixmap_item.setPixmap(QPixmap.fromImage(gray_to_qimage(to_display_u8(image))))
        h, w = image.shape
        self.scene().setSceneRect(QRectF(-0.5, -0.5, w, h).adjusted(-w, -h, w, h))
        self.graphics = []
        self.fit()

    def set_roi(self, roi: re_.RoiShape | None, emit: bool = True):
        self.roi = roi
        if roi is not None:
            self.roi_kind = roi.kind
        self.viewport().update()
        if emit:
            self.roi_committed.emit(roi)

    def set_graphics(self, graphics: list[Graphic]):
        self.graphics = list(graphics)
        self.viewport().update()

    # ------------------------------------------------------------------ zoom

    def zoom(self) -> float:
        """Số px màn hình cho 1 px ảnh."""
        return self.transform().m11()

    def fit(self):
        if self.image is None:
            return
        h, w = self.image.shape
        self.fitInView(QRectF(-0.5, -0.5, w, h), Qt.AspectRatioMode.KeepAspectRatio)

    def set_zoom(self, z: float):
        z = min(max(z, 0.05), 64.0)
        self.scale(z / self.zoom(), z / self.zoom())

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120
        self.set_zoom(self.zoom() * 1.25 ** steps)

    # ------------------------------------------------------------------ chuột

    def _image_pos(self, event) -> tuple[float, float]:
        p = self.mapToScene(event.position().toPoint())
        return p.x(), p.y()

    def _px(self, screen_px: float) -> float:
        """Đổi một khoảng px màn hình ra px ảnh ở mức zoom hiện tại."""
        return screen_px / self.zoom()

    def _hit(self, x, y):
        if self.roi is None:
            return None
        return re_.hit_test(self.roi, x, y, self._px(HIT_PX), self._px(ROTATE_PX))

    def mousePressEvent(self, event):
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._pan = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() != Qt.MouseButton.LeftButton or self.image is None:
            return
        p = self._image_pos(event)
        handle = self._hit(*p)
        self._drag = (handle, self.roi, p) if handle is not None else ("create", None, p)

    def mouseMoveEvent(self, event):
        if self._pan is not None:
            d = event.position() - self._pan
            self._pan = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(d.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(d.y()))
            return
        p = self._image_pos(event)
        self.cursor_moved.emit(*p)
        if self._drag is None:
            self._update_cursor(self._hit(*p))
            return
        handle, start, p0 = self._drag
        if handle == "create":
            if math.hypot(p[0] - p0[0], p[1] - p0[1]) * self.zoom() < 4:
                return                       # rung tay khi click, chưa tính là kéo
            new = re_.from_drag(self.roi_kind, p0, p)
        else:
            new = re_.drag(start, handle, p0, p)
        if new != self.roi:
            self.roi = new
            self.viewport().update()
            self.roi_changed.emit(new)

    def mouseReleaseEvent(self, event):
        if self._pan is not None:
            self._pan = None
            self.unsetCursor()
            return
        if self._drag is not None:
            self._drag = None
            self.roi_committed.emit(self.roi)

    def _update_cursor(self, handle):
        C = Qt.CursorShape
        if handle is None:
            self.setCursor(C.CrossCursor)
        elif handle == re_.MOVE:
            self.setCursor(C.SizeAllCursor)
        elif handle in (re_.ROTATE, re_.ARC_START, re_.ARC_END):
            self.setCursor(C.PointingHandCursor)
        elif handle in (re_.R_INNER, re_.R_OUTER):
            self.setCursor(C.SizeAllCursor)
        else:
            self.setCursor(C.SizeAllCursor if 0 not in handle else
                           (C.SizeHorCursor if handle[1] == 0 else C.SizeVerCursor))

    # ------------------------------------------------------------------ vẽ

    def drawForeground(self, painter: QPainter, rect: QRectF):
        """painter đang ở tọa độ scene = tọa độ ảnh. Bút 'cosmetic' giữ nét 1 px màn hình dù zoom bao nhiêu."""
        if self.image is None:
            return
        if self.zoom() >= GRID_MIN_ZOOM:
            self._draw_pixel_grid(painter, rect)
        # Thứ tự vẽ = thứ tự chồng lớp: khung ROI dưới cùng, kết quả đè lên, tay nắm trên cùng để luôn bấm được.
        if self.roi is not None:
            self._draw_roi(painter, self.roi)
        for g in self.graphics:
            self._draw_graphic(painter, g)
        if self.roi is not None:
            self._draw_handles(painter, self.roi)

    @staticmethod
    def _pen(color: QColor, width: float = 1.5, style=Qt.PenStyle.SolidLine) -> QPen:
        pen = QPen(color, width, style)
        pen.setCosmetic(True)
        return pen

    def _draw_pixel_grid(self, painter, rect):
        """Đường ranh giới pixel ở x.5: thấy rõ cạnh subpixel nằm ở đâu trong pixel."""
        h, w = self.image.shape
        x0, x1 = max(math.floor(rect.left()), 0), min(math.ceil(rect.right()), w)
        y0, y1 = max(math.floor(rect.top()), 0), min(math.ceil(rect.bottom()), h)
        painter.setPen(self._pen(QColor(255, 255, 255, 40), 1))
        for x in range(x0, x1 + 1):
            painter.drawLine(QPointF(x - 0.5, y0 - 0.5), QPointF(x - 0.5, y1 - 0.5))
        for y in range(y0, y1 + 1):
            painter.drawLine(QPointF(x0 - 0.5, y - 0.5), QPointF(x1 - 0.5, y - 0.5))

    def _draw_graphic(self, painter, g: Graphic):
        color = QColor(*g.color)
        painter.setPen(self._pen(color, 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        pts = [QPointF(x, y) for x, y in g.points]
        if g.kind == "polygon":
            painter.drawPolygon(QPolygonF(pts))
        elif g.kind == "polyline":
            painter.drawPolyline(QPolygonF(pts))
        elif g.kind == "cross":
            r = self._px(5)
            for p in pts:
                painter.drawLine(p - QPointF(r, 0), p + QPointF(r, 0))
                painter.drawLine(p - QPointF(0, r), p + QPointF(0, r))
        elif g.kind == "xmark":
            r = self._px(4)
            for p in pts:
                painter.drawLine(p - QPointF(r, r), p + QPointF(r, r))
                painter.drawLine(p - QPointF(r, -r), p + QPointF(r, -r))
        if g.label and pts:
            self._draw_label(painter, pts[0], g.label, color)

    def _draw_label(self, painter, at: QPointF, text: str, color: QColor):
        """Chữ vẽ theo px màn hình (không phóng to theo ảnh)."""
        screen = self.mapFromScene(at)
        painter.save()
        painter.resetTransform()       # từ đây là tọa độ viewport
        painter.setFont(QFont("Consolas", 9))
        painter.setPen(QColor(0, 0, 0, 200))
        painter.drawText(QPointF(screen.x() + 5, screen.y() - 3), text)
        painter.setPen(color)
        painter.drawText(QPointF(screen.x() + 4, screen.y() - 4), text)
        painter.restore()

    def _draw_annulus(self, painter, roi: re_.AnnulusShape):
        """Hai cung + hai bán kính đóng hai đầu (nếu không đủ vòng). Mũi tên chiều quét trên tia giữa cung:
        "outward" từ vòng trong ra vòng ngoài, "inward" ngược lại (scan_axis do viewer đặt theo tham số scan)."""
        painter.setPen(self._pen(ROI_COLOR, 1.5, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for r in (roi.r_inner, roi.r_outer):
            painter.drawPolyline(QPolygonF([QPointF(*p) for p in roi.outline(r)]))
        if not roi.is_full:
            for a in (roi.start, roi.start + roi.span):
                painter.drawLine(QPointF(*roi.point(roi.r_inner, a)), QPointF(*roi.point(roi.r_outer, a)))
        painter.drawLine(QPointF(roi.cx - self._px(5), roi.cy), QPointF(roi.cx + self._px(5), roi.cy))
        painter.drawLine(QPointF(roi.cx, roi.cy - self._px(5)), QPointF(roi.cx, roi.cy + self._px(5)))
        if self.scan_axis in ("outward", "inward"):
            mid = roi.start + roi.span / 2 + (12 if roi.is_full else 0)   # lệch khỏi tay nắm bán kính
            r0, r1 = (roi.r_inner, roi.r_outer) if self.scan_axis == "outward" else (roi.r_outer, roi.r_inner)
            a = math.radians(mid)
            u = QPointF(math.cos(a), math.sin(a))          # dọc tia
            n = QPointF(-u.y(), u.x())                     # ngang tia
            tip = QPointF(*roi.point(r1, mid))
            head = min(self._px(9), abs(r1 - r0))
            back = tip - u * head * (1 if r1 > r0 else -1)
            painter.setPen(self._pen(ROI_COLOR, 1.5))
            painter.drawLine(QPointF(*roi.point(r0, mid)), tip)
            painter.drawPolyline(QPolygonF([back + n * head / 2, tip, back - n * head / 2]))

    def _draw_roi(self, painter, roi: re_.RoiShape):
        if roi.kind == re_.ANNULUS:
            self._draw_annulus(painter, roi)
            return
        painter.setPen(self._pen(ROI_COLOR, 1.5, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolygon(QPolygonF([QPointF(*c) for c in roi.corners()]))

        # Mũi tên chiều quét từ tâm: "x" = trục +u, "y" = trục +v (với Rect: +x, +y của ảnh).
        if self.scan_axis in ("x", "y"):
            along_u = self.scan_axis == "x"
            half = roi.width / 2 if along_u else roi.height / 2

            def at(d, side):           # điểm cách tâm d theo chiều quét, lệch side sang ngang
                return QPointF(*(roi.to_image(d, side) if along_u else roi.to_image(side, d)))
            head = min(self._px(9), half)
            tip = at(half, 0)
            painter.setPen(self._pen(ROI_COLOR, 1.5))
            painter.drawLine(QPointF(roi.cx, roi.cy), tip)
            painter.drawPolyline(QPolygonF([at(half - head, -head / 2), tip, at(half - head, head / 2)]))

    def _draw_handles(self, painter, roi: re_.RoiShape):
        handles = re_.handle_positions(roi, self._px(ROTATE_PX))
        s = self._px(HANDLE_PX)
        painter.setPen(self._pen(ROI_COLOR, 1.5))
        painter.setBrush(QBrush(QColor(255, 255, 255)))
        for name, (hx, hy) in handles.items():
            if name == re_.ROTATE:
                painter.drawLine(QPointF(*roi.to_image(roi.width / 2, 0)), QPointF(hx, hy))
                painter.drawEllipse(QPointF(hx, hy), s * 0.7, s * 0.7)
            elif name in (re_.ARC_START, re_.ARC_END):          # tay nắm góc: tròn, như tay nắm xoay
                painter.drawEllipse(QPointF(hx, hy), s * 0.7, s * 0.7)
            else:
                painter.drawRect(QRectF(hx - s / 2, hy - s / 2, s, s))
