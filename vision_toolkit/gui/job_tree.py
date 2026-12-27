"""Cây tool của job: mỗi bước là một nút, dưới nút là đầu vào / đầu ra, dây nối vẽ bên phải (buổi 20, chỉ xem).

    core/terminals.job_graph(pipeline) ──▶ Graph(nodes, links) ──▶ JobTree.show_job
    PipelineResult ──▶ giá trị cạnh từng đầu ra + chấm trạng thái

Widget không tự suy luận dây: có dây nào, hợp kiểu hay không là việc của core. Ở đây chỉ có chuyện xếp chỗ.

Xếp dây (assign_lanes): mọi dây đi ra từ cùng một đầu ra dùng chung MỘT đường dọc. Hai đường dọc chỉ được nằm cùng làn khi khoảng
hàng của chúng không chạm nhau, nếu không sẽ trông như một dây. Đường ngắn được chọn làn trước nên nằm sát chữ, dây ảnh (đi gần hết cây)
nằm ngoài cùng. Mọi làn nằm bên phải dòng chữ dài nhất đang hiện, nên dây không bao giờ đè lên chữ.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QStyle, QStyledItemDelegate, QStyleOptionViewItem, QTreeWidget,
                               QTreeWidgetItem)

from ..core.pipeline import PipelineResult
from ..core.terminals import (BOOL, IMAGE, NUMBER, TRANSFORM, TYPE_LABELS, Graph, Link, Node, Terminal, job_graph, read_output)
from ..core.fixture import offset_from_train

NODE, TERM, IS_INPUT = (Qt.ItemDataRole.UserRole + i for i in range(3))
ROW_H, ARROW_W, GAP, LANE_W = 21, 22, 10, 9

LIGHT = {"in": "#8B1A8B", "out": "#00796B", "wire": "#2447D8", "bad": "#C0392B", "ok": "#2E9E4F", "dim": "#6B7280"}
DARK = {"in": "#E08BE0", "out": "#4FD1BE", "wire": "#8AA4FF", "bad": "#FF7B6B", "ok": "#4CC870", "dim": "#A0A7B4"}


def assign_lanes(spans: list[tuple[int, int, bool]]) -> list[int]:
    """spans = (hàng trên, hàng dưới, là dây ảnh) của từng đường dọc → số làn, 0 = sát chữ nhất."""
    lanes: list[list[tuple[int, int]]] = []
    out = [0] * len(spans)
    for i in sorted(range(len(spans)), key=lambda i: (spans[i][2], spans[i][1] - spans[i][0], spans[i][0])):
        a, b, _ = spans[i]
        k = next((k for k, used in enumerate(lanes) if all(b < c or a > d for c, d in used)), None)
        if k is None:
            k = len(lanes)
            lanes.append([])
        lanes[k].append((a, b))
        out[i] = k
    return out


def format_value(value, term: Terminal) -> str:
    """Giá trị đầu ra viết gọn cho cây. Không có giá trị thì "—", không bao giờ để trống hay ghi 0."""
    if term.type == IMAGE:
        return ""
    if value is None:
        return "—"
    if term.type == BOOL:
        return "ĐẠT" if value else "KHÔNG ĐẠT"
    if term.type == NUMBER:
        if not hasattr(value, "__float__"):
            return str(value)
        text = str(value) if isinstance(value, int) else f"{value:.3f}"
        text = "0.000" if text == "-0.000" else text
        return text + ("" if not term.unit else term.unit if term.unit == "°" else f" {term.unit}")
    if term.type == "point":
        return f"({value.tx:.2f}, {value.ty:.2f})"
    return f"({value.tx:.2f}, {value.ty:.2f})  {value.angle_deg:.2f}°"


@dataclass
class _Net:
    """Mọi dây ra từ cùng một đầu ra: một đường dọc, nhiều nhánh."""
    links: list[Link]
    lane: int = 0


class _RowDelegate(QStyledItemDelegate):
    """Vẽ một dòng. Chữ và giá trị khác màu trên cùng một dòng nên không dùng được cách vẽ mặc định của Qt."""

    def sizeHint(self, option, index):
        return QSize(self.parent().content_width(), max(ROW_H, option.fontMetrics.height() + 5))

    def paint(self, p: QPainter, option, index):
        tree: JobTree = self.parent()
        opt = QStyleOptionViewItem(option)
        opt.text = ""
        tree.style().drawPrimitive(QStyle.PrimitiveElement.PE_PanelItemViewItem, opt, p, tree)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        x, r = option.rect.x(), option.rect
        for text, color, bold in tree.row_parts(tree.itemFromIndex(index)):
            if text in ("<-", "->"):
                _arrow(p, QPointF(x + 3, r.center().y() + 0.5), text == "->", QColor(color))
                x += ARROW_W
                continue
            if text == "dot":
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(color))
                p.drawEllipse(QPointF(x + 5, r.center().y() + 1), 4.5, 4.5)
                x += 14
                continue
            f = tree.row_font(bold)
            p.setFont(f)
            p.setPen(option.palette.highlightedText().color() if selected else QColor(color))
            w = QFontMetrics(f).horizontalAdvance(text)
            p.drawText(QRect(x, r.y(), w + 4, r.height()), Qt.AlignmentFlag.AlignVCenter, text)
            x += w + GAP
        p.restore()


def _faded(c: QColor, base: QColor, keep: float = 0.4) -> QColor:
    """Pha sẵn với màu nền thay vì vẽ trong suốt: nhiều nhánh chồng lên cùng một đường dọc thì nét trong suốt cộng dồn thành đậm."""
    return QColor(*(round(keep * a + (1 - keep) * b) for a, b in zip(c.getRgb()[:3], base.getRgb()[:3])))


def _arrow(p: QPainter, at: QPointF, right: bool, color: QColor):
    p.setPen(QPen(color, 2.4))
    a, b = (at, at + QPointF(14, 0)) if right else (at + QPointF(14, 0), at)
    s = -5 if right else 5
    p.drawLine(a, b)
    p.drawPolyline(QPolygonF([b + QPointF(s, -4), b, b + QPointF(s, 4)]))


class JobTree(QTreeWidget):
    step_selected = Signal(str)          # tên bước ("" = nút Ảnh vào / Hiệu chuẩn)
    step_activated = Signal(str)         # bấm đúp

    def __init__(self, parent=None):
        super().__init__(parent)
        self.graph: Graph | None = None
        self.nets: list[_Net] = []
        self.wired_only = False
        self._pipeline = None
        self._result: PipelineResult | None = None
        self._rows: list[QTreeWidgetItem] = []       # các dòng đang hiện, từ trên xuống
        self._text_w = 0
        self.setHeaderHidden(True)
        self.setIndentation(18)
        self.setUniformRowHeights(True)
        self.setExpandsOnDoubleClick(False)          # bấm đúp để sửa dung sai, không phải để gập
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.setItemDelegate(_RowDelegate(self))
        self.itemExpanded.connect(lambda _: self._relayout())
        self.itemCollapsed.connect(lambda _: self._relayout())
        self.currentItemChanged.connect(self._current_changed)
        self.itemDoubleClicked.connect(lambda it, _: self.step_activated.emit(it.data(0, NODE).key))

    # ------------------------------------------------------------------ dữ liệu

    def show_job(self, pipeline, result: PipelineResult | None):
        """Gọi sau mỗi lần chạy. Job không đổi thì chỉ thay số, giữ nguyên chỗ cuộn, nút đang gập, dòng đang chọn."""
        self._pipeline, self._result = pipeline, result
        graph = job_graph(pipeline) if pipeline is not None and pipeline.steps else None
        if graph != self.graph:
            self.graph = graph
            self._rebuild()
        self._update_tips()
        self._relayout()

    def set_wired_only(self, on: bool):
        self.wired_only = on
        self._rebuild()
        self._update_tips()
        self._relayout()

    def _rebuild(self):
        cur = self.currentItem()
        keep = (cur.data(0, NODE).key, cur.data(0, TERM), cur.data(0, IS_INPUT)) if cur is not None else None
        closed = {it.data(0, NODE).key for it in self._node_items() if not it.isExpanded()}
        self.blockSignals(True)
        self.clear()
        for node in self.graph.nodes if self.graph else ():
            top = self._item(self, node, None, False)
            for term, is_input in [(t, True) for t in node.inputs] + [(t, False) for t in node.outputs]:
                if not self.wired_only or self.links_of(node.key, term, is_input):
                    self._item(top, node, term, is_input)
            top.setExpanded(node.key not in closed)
        if keep is not None:
            for it in self._all_items():
                if (it.data(0, NODE).key, it.data(0, TERM), it.data(0, IS_INPUT)) == keep:
                    self.setCurrentItem(it)
        self.blockSignals(False)

    @staticmethod
    def _item(parent, node: Node, term: Terminal | None, is_input: bool) -> QTreeWidgetItem:
        it = QTreeWidgetItem(parent, [term.text if term else node.title])
        it.setData(0, NODE, node)
        it.setData(0, TERM, term)
        it.setData(0, IS_INPUT, is_input)
        return it

    def _node_items(self) -> list[QTreeWidgetItem]:
        return [self.topLevelItem(i) for i in range(self.topLevelItemCount())]

    def _all_items(self) -> list[QTreeWidgetItem]:
        return [x for top in self._node_items() for x in [top, *(top.child(i) for i in range(top.childCount()))]]

    def links_of(self, key: str, term: Terminal | None = None, is_input: bool = False) -> list[Link]:
        """Dây chạm vào một đầu nối, hoặc mọi dây của một bước (term = None)."""
        if self.graph is None:
            return []
        if term is None:
            return [k for k in self.graph.links if key in (k.src, k.dst)]
        if is_input:
            return [k for k in self.graph.links if (k.dst, k.dst_in) == (key, term.name)]
        return [k for k in self.graph.links if (k.src, k.src_out) == (key, term.name)]

    # ------------------------------------------------------------------ nội dung một dòng

    def colors(self) -> dict:
        return DARK if self.palette().base().color().lightness() < 128 else LIGHT

    def row_font(self, bold: bool) -> QFont:
        f = QFont(self.font())
        f.setBold(bold)
        return f

    def _step(self, node: Node):
        return self._result.steps.get(node.key) if self._result is not None else None

    def row_parts(self, it: QTreeWidgetItem) -> list[tuple[str, str, bool]]:
        """Các mảnh của một dòng: (chữ, màu, đậm). "<-" / "->" / "dot" là ký hiệu vẽ, không phải chữ."""
        c = self.colors()
        node, term, is_input = it.data(0, NODE), it.data(0, TERM), it.data(0, IS_INPUT)
        st = self._step(node)
        if term is None:
            parts = [(node.title, self.palette().text().color().name(), True)]
            if node.tool_name:
                parts.append((node.tool_name, c["dim"], False))
            if st is not None:
                color = c["ok"] if st.status == "OK" else c["dim"] if st.skipped else c["bad"]
                parts.append(("dot", color, False))
                if st.status != "OK":                       # không chỉ dựa vào màu
                    parts.append((st.status, color, False))
            return parts
        if is_input:
            link = self.graph.into(node.key, term.name)
            parts = [("<-", c["in"], False), (term.text, c["in"], False)]
            if link is None:
                parts.append(("đứng yên theo ảnh", c["dim"], False) if term.optional else ("chưa nối", c["bad"], False))
            elif not link.ok:
                parts.append(("sai kiểu", c["bad"], False))
            return parts
        parts = [("->", c["out"], False), (term.text, c["out"], False)]
        text = self.value_text(node, term)
        if text:
            parts.append((text, c["bad"] if text == "KHÔNG ĐẠT" else c["dim"], False))
        return parts

    def value_text(self, node: Node, term: Terminal) -> str:
        st = self._step(node)
        if st is None:
            return ""
        value = read_output(st, term)
        if term.type == TRANSFORM and value is not None:
            offset = offset_from_train(value, self._pipeline.step(node.key).fixture.train_pose)
            dx, dy, da = (round(v, 2) + 0.0 for v in offset)          # + 0.0: tránh hiện "-0.00"
            return f"({dx:+.2f}, {dy:+.2f})  {da:+.2f}°"
        return format_value(value, term)

    def _row_width(self, it: QTreeWidgetItem) -> int:
        w = 0
        for text, _, bold in self.row_parts(it):
            w += ARROW_W if text in ("<-", "->") else 14 if text == "dot" else \
                QFontMetrics(self.row_font(bold)).horizontalAdvance(text) + GAP
        return w

    def _update_tips(self):
        for it in self._all_items():
            node, term, is_input = it.data(0, NODE), it.data(0, TERM), it.data(0, IS_INPUT)
            st = self._step(node)
            if term is None:
                it.setToolTip(0, st.result.message if st is not None else "")
                continue
            lines = [term.tip, f"Kiểu: {TYPE_LABELS[term.type]}"]
            if is_input:
                link = self.graph.into(node.key, term.name)
                if link is None:
                    lines.append("Không nối" if term.optional else "Chưa nối: bước này sẽ báo lỗi khi chạy")
                elif link.ok:
                    lines.append(f"Lấy từ: {self.link_source_text(link)}")
                else:
                    lines.append(f"{link.src} không có đầu ra hợp kiểu: bước này sẽ báo lỗi khi chạy")
            else:
                lines.append(f"Tên trong file job: {term.name}")
                used = [k.dst for k in self.links_of(node.key, term)]
                lines.append("Nối tới: " + ", ".join(dict.fromkeys(used)) if used else "Chưa nối tới bước nào")
            it.setToolTip(0, "\n".join(x for x in lines if x))

    def link_source_text(self, link: Link) -> str:
        node = self.graph.node(link.src)
        out = node.output(link.src_out)
        return f"{node.title} ▸ {out.text if out else link.src_out}"

    # ------------------------------------------------------------------ chọn

    def _current_changed(self, it, _old=None):
        if it is not None:
            node = it.data(0, NODE)
            self.step_selected.emit("" if node.kind == "source" else node.key)
        self.viewport().update()

    def select_step(self, name: str):
        """Chọn theo bảng, không phát tín hiệu ngược lại. Đang chọn một đầu nối của đúng bước đó thì để yên."""
        cur = self.currentItem()
        if cur is not None and cur.data(0, NODE).key == name:
            return
        for it in self._node_items():
            if it.data(0, NODE).key == name:
                self.blockSignals(True)
                self.setCurrentItem(it)
                self.blockSignals(False)
                self.viewport().update()

    def highlighted(self) -> set[Link] | None:
        """Dây của dòng đang chọn. None = không chọn gì, mọi dây như nhau."""
        it = self.currentItem()
        if it is None or not it.isSelected():
            return None
        return set(self.links_of(it.data(0, NODE).key, it.data(0, TERM), it.data(0, IS_INPUT)))

    # ------------------------------------------------------------------ xếp chỗ + vẽ dây

    def content_width(self) -> int:
        return self._text_w + (max((n.lane for n in self.nets), default=-1) + 1) * LANE_W + 2 * GAP

    def _anchor(self, key: str, name: str, is_input: bool) -> QTreeWidgetItem:
        """Dòng để gắn đầu dây. Bước đang gập (hoặc dây sai kiểu, không có đầu ra): gắn vào dòng tên bước."""
        top = next(it for it in self._node_items() if it.data(0, NODE).key == key)
        if top.isExpanded():
            for i in range(top.childCount()):
                ch = top.child(i)
                if ch.data(0, TERM).name == name and ch.data(0, IS_INPUT) == is_input:
                    return ch
        return top

    def _relayout(self):
        self._rows = []
        for top in self._node_items():
            self._rows.append(top)
            if top.isExpanded():
                self._rows += [top.child(i) for i in range(top.childCount())]
        row = {id(it): i for i, it in enumerate(self._rows)}
        groups: dict[tuple[str, str], list[Link]] = {}
        for k in self.graph.links if self.graph else ():
            groups.setdefault((k.src, k.src_out), []).append(k)
        self.nets = [_Net(links) for links in groups.values()]
        spans = []
        for n in self.nets:
            at = [row[id(self._anchor(n.links[0].src, n.links[0].src_out, False))]]
            at += [row[id(self._anchor(k.dst, k.dst_in, True))] for k in n.links]
            spans.append((min(at), max(at), n.links[0].type == IMAGE))
        for n, lane in zip(self.nets, assign_lanes(spans)):
            n.lane = lane
        # chữ của dòng con thụt vào thêm một nấc so với dòng tên bước
        self._text_w = max((self._row_width(it) + (self.indentation() if it.parent() else 0) for it in self._rows), default=0)
        self.setColumnWidth(0, self.content_width() + self.indentation())
        self.doItemsLayout()
        self.viewport().update()

    def _port(self, it: QTreeWidgetItem, is_input: bool) -> QPointF:
        """Đầu dây ngay sau chữ. Dòng tên bước có thể vừa nhận vừa phát: vào nửa trên, ra nửa dưới để không nhập làm một."""
        r = self.visualItemRect(it)
        dy = 0.0 if it.data(0, TERM) is not None else (-4.0 if is_input else 4.0)
        return QPointF(r.x() + self._row_width(it) + 2, r.center().y() + 0.5 + dy)

    def lane_x(self, lane: int) -> float:
        top = self.topLevelItem(0)
        return self.visualItemRect(top).x() + self._text_w + GAP + lane * LANE_W + 0.5

    def paths(self) -> list[tuple[Link, QPolygonF]]:
        """Đường gấp khúc của từng dây, tọa độ khung nhìn: ra khỏi chữ → làn dọc → về đầu vào."""
        out = []
        for n in self.nets:
            x = self.lane_x(n.lane)
            for k in n.links:
                a = self._port(self._anchor(k.src, k.src_out, False), False)
                b = self._port(self._anchor(k.dst, k.dst_in, True), True)
                out.append((k, QPolygonF([a, QPointF(x, a.y()), QPointF(x, b.y()), b])))
        return out

    def paintEvent(self, e):
        super().paintEvent(e)
        if not self.nets or self.topLevelItemCount() == 0:
            return
        c, chosen = self.colors(), self.highlighted()
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        # dây đang chọn vẽ sau cùng để nằm trên
        for link, line in sorted(self.paths(), key=lambda x: chosen is not None and x[0] in chosen):
            color = QColor(c["wire"] if link.ok else c["bad"])
            strong = chosen is not None and link in chosen
            if chosen and not strong:
                color = _faded(color, self.palette().base().color())
            width = (2.6 if link.type == IMAGE else 1.5) + (1.0 if strong else 0.0)
            pen = QPen(color, width)
            pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
            if not link.ok:
                pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawPolyline(line)
            pen.setStyle(Qt.PenStyle.SolidLine)
            p.setPen(pen)
            tip = line[3]
            p.drawPolyline(QPolygonF([tip + QPointF(6, -4), tip, tip + QPointF(6, 4)]))
        p.end()
