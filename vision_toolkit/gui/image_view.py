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
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView

from ..core.tool import Graphic
from . import label_layout
from . import roi_edit as re_
from .qt_image import gray_to_qimage, to_display_u8

HANDLE_PX = 7          # cạnh hình vuông tay nắm, px màn hình
HIT_PX = 8             # bán kính bắt chuột quanh tay nắm, px màn hình
ROTATE_PX = 28         # tay nắm xoay cách cạnh +u bao nhiêu px màn hình
GRID_MIN_ZOOM = 8.0    # từ mức zoom này trở lên vẽ lưới pixel
ROI_COLOR = QColor(0, 170, 255)

# Nhãn trên ảnh: chữ trắng trên nền tối nên đọc được cả trên vùng sáng lẫn vùng tối của ảnh xám.
# Segoe UI có sẵn trên Windows, chữ số rộng bằng nhau nên các số thẳng cột; các tên sau là phương án dự phòng.
LABEL_FONTS = ["Segoe UI", "Noto Sans", "DejaVu Sans"]
LABEL_PT = 10
NOTE_Y = 8
LABEL_MODES = {"gon": "Gọn (tên bước + số chính)", "day_du": "Đầy đủ (mọi chi tiết)", "tat": "Tắt"}
COLOR_LABEL_PLAIN = QColor(150, 175, 200)   # chưa so dung sai
COLOR_LABEL_OK = QColor(70, 200, 110)
COLOR_LABEL_NG = QColor(255, 90, 80)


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
        self.label_mode = "gon"
        self.notice = ""               # dòng cảnh báo ở góc trên trái, vd. bước lỗi không có chỗ nào trên ảnh để ghi
        self.focus_step = ""           # bước đang chọn trong bảng Pipeline: nhãn hiện đầy đủ, viền trắng
        self.placed_labels: list = []  # [(chữ, QRectF)] của lần vẽ gần nhất, px màn hình
        self.hidden_labels = 0         # số nhãn không còn chỗ đặt ở mức zoom hiện tại
        self._label_memory: dict = {}  # vị trí đã chọn lần trước, để nhãn không nhảy khi kéo ảnh
        self.scan_axis: str | None = None   # "x"/"y": vẽ mũi tên chiều quét của Tool; None = không vẽ
        self._drag = None              # (handle, roi lúc bấm, điểm bấm) hoặc ("create", None, điểm bấm)
        self._pan = None               # điểm bấm chuột giữa/phải (px màn hình)

    # ------------------------------------------------------------------ dữ liệu

    def set_image(self, image: np.ndarray, keep_view: bool = False):
        """keep_view: ảnh cùng cỡ thay chỗ ảnh đang hiện (Bayer → xám), giữ nguyên mức phóng to và chỗ đang nhìn."""
        keep_view = keep_view and self.image is not None and self.image.shape == image.shape
        self.image = image
        self._pixmap_item.setPixmap(QPixmap.fromImage(gray_to_qimage(to_display_u8(image))))
        h, w = image.shape
        self.scene().setSceneRect(QRectF(-0.5, -0.5, w, h).adjusted(-w, -h, w, h))
        self.graphics, self.notice = [], ""
        if not keep_view:
            self.fit()

    def set_roi(self, roi: re_.RoiShape | None, emit: bool = True):
        self.roi = roi
        if roi is not None:
            self.roi_kind = roi.kind
        self.viewport().update()
        if emit:
            self.roi_committed.emit(roi)

    def set_graphics(self, graphics: list[Graphic], notice: str = ""):
        self.graphics = list(graphics)
        self.notice = notice
        self._label_memory = {}
        self.viewport().update()

    def set_label_mode(self, mode: str):
        if mode not in LABEL_MODES:
            raise ValueError(f"Chế độ nhãn {mode!r} không có. Chọn: {list(LABEL_MODES)}")
        self.label_mode = mode
        self._label_memory = {}
        self.viewport().update()

    def set_focus_step(self, name: str):
        self.focus_step = name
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
        self._draw_labels(painter)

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

    # --- nhãn chữ ---------------------------------------------------------------------------------

    def _label_texts(self) -> list[tuple[Graphic, list[tuple[str, str]]]]:
        """Chọn chữ cho từng nhãn: [(graphic, [(loại dòng, chữ)])], loại = "title" | "main" | "detail" | "note"."""
        out, titled = [], set()
        for g in self.graphics:
            focus = bool(g.step) and g.step == self.focus_step
            full = self.label_mode == "day_du" or focus
            if not g.label or not g.points or (g.detail and not full):
                continue
            lines = []
            if g.step and not g.detail and g.step not in titled:
                titled.add(g.step)
                lines.append(("title", g.step))
            first, *rest = g.label.split("\n")
            if first.strip():
                lines.append(("main", first))
            if full:
                lines += [("detail", t) for t in rest if t.strip()]
            lines += [("note", t) for t in g.note.split("\n") if t]
            if lines:
                out.append((g, lines))
        return out

    def _draw_labels(self, painter):
        """Vẽ mọi nhãn sau cùng, theo px màn hình. label_layout chọn chỗ sao cho không nhãn nào đè nhãn nào."""
        self.placed_labels, self.hidden_labels = [], 0
        if self.label_mode == "tat" or not (self.graphics or self.notice):
            return
        to_screen = self.viewportTransform()
        k, dx, dy = to_screen.m11(), to_screen.dx(), to_screen.dy()

        def dense(g):
            pts = np.asarray(g.points, float).reshape(-1, 2) * k + (dx, dy)
            if g.kind in ("cross", "xmark"):
                return pts
            if g.kind == "polygon":
                pts = np.vstack([pts, pts[:1]])
            return label_layout.densify(pts, bounds=(self.viewport().width(), self.viewport().height()))

        cache = {id(g): dense(g) for g in self.graphics}
        obstacles = list(cache.values())
        if self.roi is not None:
            handles = re_.handle_positions(self.roi, self._px(ROTATE_PX)).values()
            obstacles += [np.asarray(list(handles), float).reshape(-1, 2) * k + (dx, dy)] * 3

        fonts = {}
        for kind, weight in (("title", QFont.Weight.Bold), ("main", QFont.Weight.Normal),
                             ("detail", QFont.Weight.Normal), ("note", QFont.Weight.Bold)):
            f = QFont()
            f.setFamilies(LABEL_FONTS)
            f.setPointSizeF(LABEL_PT - 1 if kind == "detail" else LABEL_PT)
            f.setWeight(weight)
            fonts[kind] = f
        metrics = {kind: QFontMetricsF(f) for kind, f in fonts.items()}

        entries = self._label_texts()
        items = []
        for i, (g, lines) in enumerate(entries):
            w = max(metrics[t].horizontalAdvance(s) for t, s in lines) + 18
            h = sum(metrics[t].height() for t, _ in lines) + 6
            focus = bool(g.step) and g.step == self.focus_step
            # ưu tiên chỗ đẹp: bước đang chọn, rồi KHÔNG ĐẠT, rồi nhãn có tên bước, rồi phần còn lại
            rank = 0 if focus else 1 if g.ok is False else 2 if lines[0][0] == "title" else 3
            items.append(label_layout.Item(i, (w, h), cache[id(g)], rank))
        size = (self.viewport().width(), self.viewport().height())
        # Hai dòng thông báo ở góc trái cũng là chỗ đã có chữ: nhãn không được đè lên.
        taken = [self._note_rect(self.notice, NOTE_Y, metrics).getRect()] if self.notice else []
        placed = label_layout.place(items, size, obstacles, self._label_memory, taken)
        if any(it.key not in placed and it.visible(size) for it in items):     # sẽ có dòng "còn N nhãn ẩn"
            taken = taken + [self._note_rect("0" * 48, size[1] - 32, metrics).getRect()]
            placed = label_layout.place(items, size, obstacles, self._label_memory, taken)
        self._label_memory = {key: p.slot for key, p in placed.items()}
        self.hidden_labels = sum(1 for it in items if it.visible(size)) - len(placed)

        painter.save()
        painter.resetTransform()       # từ đây là tọa độ viewport
        for i, p in placed.items():    # đường dẫn vẽ trước để nằm dưới mọi khung chữ
            if p.leader is not None:
                (x0, y0), (x1, y1) = p.leader
                painter.setPen(QPen(QColor(0, 0, 0, 170), 3))
                painter.drawLine(QPointF(x0, y0), QPointF(x1, y1))
                painter.setPen(QPen(self._label_color(entries[i][0]), 1.3))
                painter.drawLine(QPointF(x0, y0), QPointF(x1, y1))
        for i, p in placed.items():
            g, lines = entries[i]
            self._draw_card(painter, QRectF(*p.rect), g, lines, fonts, metrics)
            self.placed_labels.append(("\n".join(t for _, t in lines), QRectF(*p.rect)))
        if self.hidden_labels > 0:
            text = f"{self.hidden_labels} nhãn chưa có chỗ hiện, phóng to để xem"
            self._draw_note(painter, text, size[1] - 32, QColor(255, 210, 110), fonts, metrics)
        if self.notice:
            self._draw_note(painter, self.notice, NOTE_Y, QColor(255, 150, 140), fonts, metrics)
        painter.restore()

    @staticmethod
    def _note_rect(text, y, metrics) -> QRectF:
        return QRectF(8, y, metrics["note"].horizontalAdvance(text) + 16, metrics["note"].height() + 6)

    def _draw_note(self, painter, text, y, color, fonts, metrics):
        r = self._note_rect(text, y, metrics)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(20, 22, 26, 250))
        painter.drawRoundedRect(r, 3, 3)
        painter.setFont(fonts["note"])
        painter.setPen(color)
        painter.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

    @staticmethod
    def _label_color(g: Graphic) -> QColor:
        """Lục/đỏ CHỈ dùng cho đạt/không đạt. Không lấy màu nét vẽ: trục x của Fixture màu đỏ sẽ trông như báo lỗi."""
        return COLOR_LABEL_PLAIN if g.ok is None else COLOR_LABEL_OK if g.ok else COLOR_LABEL_NG

    def _draw_card(self, painter, r: QRectF, g: Graphic, lines, fonts, metrics):
        focus = bool(g.step) and g.step == self.focus_step
        painter.setPen(QPen(QColor(255, 255, 255), 1.5) if focus else
                       QPen(COLOR_LABEL_NG, 1.2) if g.ok is False else Qt.PenStyle.NoPen)
        painter.setBrush(QColor(20, 22, 26, 250))
        painter.drawRoundedRect(r, 3, 3)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._label_color(g))
        painter.drawRect(QRectF(r.left() + 2, r.top() + 3, 3, r.height() - 6))
        y = r.top() + 3
        text_color = {"title": QColor(255, 255, 255), "main": QColor(240, 240, 240),
                      "detail": QColor(190, 196, 204), "note": QColor(255, 150, 140)}
        for kind, text in lines:
            painter.setFont(fonts[kind])
            painter.setPen(text_color[kind])
            painter.drawText(QPointF(r.left() + 10, y + metrics[kind].ascent()), text)
            y += metrics[kind].height()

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
