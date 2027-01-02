"""Cây tool của job: mỗi bước là một nút, dưới nút là đầu vào / đầu ra, dây nối vẽ bên phải (buổi 20; sửa được từ buổi 21).

    core/terminals.job_graph(pipeline) ──▶ Graph(nodes, links) ──▶ JobTree.show_job
    PipelineResult ──▶ giá trị cạnh từng đầu ra + chấm trạng thái

Widget không tự suy luận dây: có dây nào, hợp kiểu hay không là việc của core. Ở đây chỉ có chuyện xếp chỗ.

Xếp dây (assign_lanes): mọi dây đi ra từ cùng một đầu ra dùng chung MỘT đường dọc. Hai đường dọc chỉ được nằm cùng làn khi khoảng
hàng của chúng không chạm nhau, nếu không sẽ trông như một dây. Đường ngắn được chọn làn trước nên nằm sát chữ, dây ảnh (đi gần hết cây)
nằm ngoài cùng. Mọi làn nằm bên phải dòng chữ dài nhất đang hiện, nên dây không bao giờ đè lên chữ.

Sửa job (buổi 21): cây chỉ PHÁT YÊU CẦU (connect_requested, move_requested...), viewer mới là chỗ sửa Pipeline rồi gọi lại show_job.
Được hay không thì hỏi core/job_edit.py, nên lời giải thích lúc đang kéo và lúc thả luôn là một.

    kéo từ dòng đầu ra  → thả vào dòng đầu vào     nối dây (kéo ngược lại cũng được)
    kéo từ dòng tên bước → thả giữa hai bước        đổi thứ tự
    kéo một số → thả vào TÊN một bước tool          cho tham số của tool đó nhận số này (buổi 22; viewer mở hộp thoại đặt giới hạn)
    kéo một số → thả vào TÊN một bước Script        thêm một đầu vào cho code (buổi 23)
    kéo một số → thả vào [Outputs]                  báo số đó ra ngoài

Tham số chỉ hiện trên cây khi đã có dây: Blob có 11 tham số, hiện hết thì cây dài gấp ba mà hầu hết không bao giờ nối.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QHeaderView, QMenu, QStyle, QStyledItemDelegate, QStyleOptionViewItem, QTreeWidget,
                               QToolTip, QTreeWidgetItem)

from ..core.job_edit import connect_error, move_error, move_range, output_error, param_error, script_input_error
from ..core.links import fmt, linkable_params
from ..core.pipeline import PipelineResult, ToolStep
from ..core.terminals import (BOOL, IMAGE, NUMBER, OUTPUT_IN, OUTPUTS_NODE, PARAM_IN, ROI_IN, SCRIPT_IN, TEXT, TRANSFORM, TYPE_LABELS, Graph, Link, Node, Terminal, job_graph, read_output)
from ..core.fixture import offset_from_train
from ..core.text_rule import short

NODE, TERM, IS_INPUT = (Qt.ItemDataRole.UserRole + i for i in range(3))
STEP_KINDS = ("tool", "geometry", "fixture", "gauge", "script")       # còn lại: "source" (Ảnh vào, Hiệu chuẩn) và "outputs", không phải bước chạy
NEW = "+"                                      # thả vào dòng tên để tạo đầu nối mới, chứ không phải vào một đầu nối có sẵn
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
    if term.type == TEXT:
        return short(value, 28) or "—"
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


@dataclass
class _Drag:
    """Một lần kéo đang diễn ra. Mọi câu trả lời "nối được không" tính sẵn lúc bắt đầu kéo, di chuột chỉ tra bảng."""
    kind: str                                    # "wire" | "step"
    key: str                                     # bước bắt đầu kéo
    term: str = ""                               # đầu nối bắt đầu kéo (kind = "wire")
    from_input: bool = False                     # kéo ngược: từ đầu vào tới đầu ra
    errors: dict[tuple[str, str], str] = field(default_factory=dict)   # (bước, đầu nối) phía bên kia → vì sao không được, "" = được
    heads: dict[str, str] = field(default_factory=dict)                # thả vào dòng tên để tạo đầu nối mới: khóa nút → vì sao không được
    pos: QPoint = field(default_factory=QPoint)
    target: tuple[str, str] | int | None = None  # đầu nối, hoặc vị trí mới của bước
    message: str = ""                            # vì sao thả ở đây không được


class JobTree(QTreeWidget):
    step_selected = Signal(str)          # tên bước ("" = nút Ảnh vào / Hiệu chuẩn)
    step_activated = Signal(str)         # bấm đúp
    connect_requested = Signal(str, str, str, str)      # bước nguồn, đầu ra, bước nhận, đầu vào
    disconnect_requested = Signal(str, str)             # bước nhận, đầu vào
    move_requested = Signal(str, int)
    param_requested = Signal(str, str, str, str)        # bước nguồn, đầu ra, bước nhận, tham số; rỗng = để người dùng chọn trong hộp thoại
    script_input_requested = Signal(str, str, str)      # bước nguồn, đầu ra, bước Script: thêm đầu vào mới
    script_input_rename_requested = Signal(str, str)    # bước Script, tên đầu vào
    code_requested = Signal(str)                        # mở tab Code của bước
    output_requested = Signal(str, str)                 # bước, đầu ra: thêm vào [Outputs]
    output_rename_requested = Signal(str)
    output_move_requested = Signal(str, int)
    edit_requested = Signal(str)                        # sửa tham số và ROI của bước tool, hoặc cách dựng của bước dựng hình
    remove_requested = Signal(str)
    rename_requested = Signal(str)
    drag_hint = Signal(str)                             # đang kéo: lý do chỗ này không thả được, "" = hết vướng
    refused = Signal(str)                               # thả ở chỗ không được: lý do

    def __init__(self, parent=None):
        super().__init__(parent)
        self.graph: Graph | None = None
        self.nets: list[_Net] = []
        self.wired_only = False
        self._pipeline = None
        self._result: PipelineResult | None = None
        self._rows: list[QTreeWidgetItem] = []       # các dòng đang hiện, từ trên xuống
        self._text_w = 0
        self._press: tuple[QPoint, QTreeWidgetItem] | None = None
        self._drag: _Drag | None = None
        self.add_menu: QMenu | None = None           # menu "Thêm bước" của viewer, gắn vào menu chuột phải
        self._scroll_timer = QTimer(self, interval=30)
        self._scroll_timer.timeout.connect(self._auto_scroll)
        self._expand_timer = QTimer(self, interval=450, singleShot=True)
        self._expand_timer.timeout.connect(self._expand_under_mouse)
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
        self.itemDoubleClicked.connect(self._double_clicked)

    def _double_clicked(self, it, _column=0):
        key, name, _ = self._id(it)
        if name and name.startswith(PARAM_IN):
            self.param_requested.emit("", "", key, name.removeprefix(PARAM_IN))
        elif name and name.startswith(OUTPUT_IN):
            self.output_rename_requested.emit(name.removeprefix(OUTPUT_IN))
        elif name and name.startswith(SCRIPT_IN):
            self.script_input_rename_requested.emit(key, name.removeprefix(SCRIPT_IN))
        elif it.data(0, NODE).kind in STEP_KINDS:
            self.step_activated.emit(key)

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
        keep = self._id(cur) if cur is not None else None
        closed = {it.data(0, NODE).key for it in self._node_items() if not it.isExpanded()}
        self.blockSignals(True)
        self.clear()
        for node in self.graph.nodes if self.graph else ():
            top = self._item(self, node, None, False)
            for term, is_input in [(t, True) for t in node.inputs] + [(t, False) for t in node.outputs]:
                needed = is_input and not term.optional        # chưa nối mà cần nối: ẩn đi là giấu mất chỗ đang lỗi
                if not self.wired_only or needed or self.links_of(node.key, term, is_input):
                    self._item(top, node, term, is_input)
            top.setExpanded(node.key not in closed)
        if keep is not None:
            for it in self._all_items():
                if self._id(it) == keep:
                    self.setCurrentItem(it)
        self.blockSignals(False)

    @staticmethod
    def _item(parent, node: Node, term: Terminal | None, is_input: bool) -> QTreeWidgetItem:
        it = QTreeWidgetItem(parent, [term.text if term else node.title])
        it.setData(0, NODE, node)
        it.setData(0, TERM, term)
        it.setData(0, IS_INPUT, is_input)
        return it

    @staticmethod
    def _id(it: QTreeWidgetItem) -> tuple[str, str | None, bool]:
        term = it.data(0, TERM)
        return it.data(0, NODE).key, term.name if term else None, bool(it.data(0, IS_INPUT))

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
            if node.key == OUTPUTS_NODE and not node.inputs:
                parts.append(("kéo số cần báo ra vào đây", c["dim"], False))
            if node.kind == "script" and not node.inputs:
                parts.append(("kéo số cần dùng vào đây", c["dim"], False))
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
            elif term.name.startswith(PARAM_IN):
                got = st.received.get(term.name.removeprefix(PARAM_IN)) if st is not None else None
                if got is not None:
                    parts.append((fmt(got.value) + ("" if got.ok else f"  ngoài {fmt(got.low)} … {fmt(got.high)}"),
                                  c["dim"] if got.ok else c["bad"], False))
            elif term.name.startswith(OUTPUT_IN) and self._result is not None:
                text = format_value(self._result.outputs.get(term.name.removeprefix(OUTPUT_IN)), term)
                parts.append((text, c["bad"] if text == "KHÔNG ĐẠT" else c["dim"], False))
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
                    if term.name == ROI_IN.name and not term.optional:
                        lines.append("Kéo dây từ một Fixture, hoặc bấm chuột phải để cho đứng yên theo ảnh")
                elif link.ok:
                    lines.append(f"Lấy từ: {self.link_source_text(link)}")
                    if term.name.startswith(PARAM_IN):
                        k = next(k for k in self._pipeline.step(node.key).links if PARAM_IN + k.param == term.name)
                        lines.append(f"= {k.formula()}, giới hạn {fmt(k.low)} … {fmt(k.high)}")
                        lines.append("Bấm đúp để sửa. Ra ngoài giới hạn thì bước này báo LỖI")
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
            self.step_selected.emit(node.key if node.kind in STEP_KINDS else "")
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
        self._paint_wires()
        if self._drag is not None:
            self._paint_drag(self._drag)

    def _paint_wires(self):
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

    # ------------------------------------------------------------------ kéo thả (buổi 21)

    def _row_at(self, y: int) -> QTreeWidgetItem | None:
        """Dòng ở độ cao y, kể cả khi chuột nằm bên phải phần chữ (vùng dây) hoặc ngoài mép khung."""
        return self.itemAt(QPoint(1, y))

    def mousePressEvent(self, e):
        super().mousePressEvent(e)
        it = self._row_at(e.position().toPoint().y())
        left = e.button() == Qt.MouseButton.LeftButton
        self._press = (e.position().toPoint(), it) if left and it is not None else None

    def mouseMoveEvent(self, e):
        pos = e.position().toPoint()
        if self._drag is not None:
            self._drag_to(pos)
        elif self._press is not None and e.buttons() & Qt.MouseButton.LeftButton:
            # không chuyển cho Qt: mặc định của Qt là rê chuột thì đổi dòng đang chọn
            if (pos - self._press[0]).manhattanLength() >= QApplication.startDragDistance():
                self._begin_drag(self._press[1])
                if self._drag is not None:
                    self._drag_to(pos)
        else:
            super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        drag, self._press = self._drag, None
        if drag is None:
            super().mouseReleaseEvent(e)
            return
        self._drag_to(e.position().toPoint())
        self._end_drag()
        self._drop(drag)

    def _begin_drag(self, it: QTreeWidgetItem):
        self._press = None
        if self._pipeline is None or it.treeWidget() is not self:
            return
        key, name, is_input = self._id(it)
        if name is not None:
            self._drag = _Drag("wire", key, name, is_input, self.wire_errors(key, name, is_input), {} if is_input else self.head_errors(key, name))
        elif it.data(0, NODE).kind in STEP_KINDS:
            self._drag = _Drag("step", key)
        else:
            return
        self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
        self._scroll_timer.start()

    def _end_drag(self):
        self._drag = None
        self._scroll_timer.stop()
        self._expand_timer.stop()
        self.viewport().unsetCursor()
        QToolTip.hideText()
        self.viewport().update()

    def wire_errors(self, key: str, name: str, is_input: bool) -> dict[tuple[str, str], str]:
        """Từ đầu nối này kéo sang từng đầu nối phía bên kia: "" = nối được, còn lại là lý do."""
        out = {}
        for node in self.graph.nodes:
            for t in node.outputs if is_input else node.inputs:
                a, b = ((node.key, t.name), (key, name)) if is_input else ((key, name), (node.key, t.name))
                out[node.key, t.name] = connect_error(self._pipeline, *a, *b)
        return out

    def head_errors(self, key: str, name: str) -> dict[str, str]:
        """Thả đầu ra này vào dòng tên của một nút để tạo đầu vào MỚI: tham số của một tool, hoặc một dòng trong [Outputs]."""
        type_ = self.graph.node(key).output(name).type
        out = {}
        if type_ == NUMBER:
            out = {n.key: param_error(self._pipeline, key, name, n.key) for n in self.graph.nodes if n.kind in ("tool", "geometry")}
            out |= {n.key: script_input_error(self._pipeline, key, name, n.key) for n in self.graph.nodes if n.kind == "script"}
        if type_ in (NUMBER, BOOL, TEXT):
            out[OUTPUTS_NODE] = output_error(self._pipeline, key, name)
        return out

    def _drag_to(self, pos: QPoint):
        d = self._drag
        d.pos, said = pos, d.message
        if d.kind == "step":
            d.target, d.message = self._step_target(pos.y())
        else:
            it = self._row_at(pos.y())
            d.target, d.message = self._wire_target(it)
            closed = it is not None and it.childCount() and not it.isExpanded()
            if not closed:
                self._expand_timer.stop()
            elif not self._expand_timer.isActive():
                self._expand_timer.start()
        if d.message != said:
            self.drag_hint.emit(d.message)
        if d.message:
            QToolTip.showText(self.viewport().mapToGlobal(pos + QPoint(14, 14)), d.message, self.viewport())
        else:
            QToolTip.hideText()
        self.viewport().update()

    def _wire_target(self, it: QTreeWidgetItem | None) -> tuple[tuple[str, str] | None, str]:
        """(đầu nối nhận, lý do không được). Thả vào dòng tên bước thì tự chọn, nếu chỉ có đúng một chỗ hợp."""
        d = self._drag
        if it is None or self._id(it) == (d.key, d.term, d.from_input):
            return None, ""
        key, name, is_input = self._id(it)
        want = "đầu ra (mũi tên xanh)" if d.from_input else "đầu vào (mũi tên tím)"
        # Thả lên một dòng [Outputs] đang có dây cũng là THÊM: thay nguồn của cột người khác đang dùng là việc phải cố ý (chuột phải, hoặc kéo ngược)
        if key == OUTPUTS_NODE and not d.from_input and (name is None or self.graph.into(key, name) is not None):
            name = None
        if name is None and key in d.heads:
            return (None, d.heads[key]) if d.heads[key] else ((key, NEW), "")
        if name is None:
            fits = [k for k, why in d.errors.items() if k[0] == key and not why]
            if len(fits) == 1:
                return fits[0], ""
            return None, f"{key} có {len(fits)} chỗ nối được: thả vào đúng dòng {want}" if fits else \
                f"{it.data(0, NODE).title} không có {want} nào nối được với đầu này"
        if is_input == d.from_input:
            return None, f"Thả vào một {want}"
        why = d.errors.get((key, name), "")
        return (None, why) if why else ((key, name), "")

    def _step_target(self, y: int) -> tuple[int | None, str]:
        """Vị trí mới của bước đang kéo, tính theo số khối bước nằm phía trên con trỏ."""
        d, names = self._drag, self._pipeline.names()
        above = sum(1 for n, (top, bottom) in self._blocks().items() if (top + bottom) / 2 < y)
        now = names.index(d.key)
        index = above - 1 if above > now else above
        return index, "" if index == now else move_error(self._pipeline, d.key, index)

    def _blocks(self) -> dict[str, tuple[float, float]]:
        """Tên bước → (mép trên, mép dưới) của cả khối: dòng tên và các đầu nối đang hiện."""
        out = {}
        for top in self._node_items():
            if top.data(0, NODE).kind not in STEP_KINDS:
                continue
            r = self.visualItemRect(top)
            last = top.child(top.childCount() - 1) if top.isExpanded() and top.childCount() else top
            out[top.data(0, NODE).key] = (r.top(), self.visualItemRect(last).bottom() + 1)
        return out

    def _drop(self, d: _Drag):
        if d.message:
            self.refused.emit(d.message)
        elif d.kind == "step":
            if d.target != self._pipeline.names().index(d.key):
                self.move_requested.emit(d.key, d.target)
        elif d.target is not None:
            here, there = (d.key, d.term), d.target
            self._request_wire(*(there + here if d.from_input else here + there))

    def _request_wire(self, src: str, src_out: str, dst: str, dst_in: str):
        """Dây vào tham số cần thêm giới hạn nên đi đường khác với dây thường."""
        if dst_in == NEW and dst == OUTPUTS_NODE:
            self.output_requested.emit(src, src_out)
        elif dst_in == NEW and self.graph.node(dst).kind == "script":
            self.script_input_requested.emit(src, src_out, dst)
        elif dst_in == NEW:
            self.param_requested.emit(src, src_out, dst, "")
        elif dst_in.startswith(PARAM_IN):
            self.param_requested.emit(src, src_out, dst, dst_in.removeprefix(PARAM_IN))
        else:
            self.connect_requested.emit(src, src_out, dst, dst_in)

    def _auto_scroll(self):
        """Dây hay phải kéo qua nhiều màn hình: giữ chuột sát mép trên / dưới thì cây tự cuộn."""
        y, h, edge = self._drag.pos.y(), self.viewport().height(), 26
        push = min(y - edge, 0) + max(y - (h - edge), 0)
        if push:
            bar, before = self.verticalScrollBar(), self.verticalScrollBar().value()
            bar.setValue(before + max(-30, min(30, push)))
            if bar.value() != before:
                self._drag_to(self._drag.pos)

    def _expand_under_mouse(self):
        it = self._row_at(self._drag.pos.y()) if self._drag is not None else None
        if it is not None and not it.isExpanded():
            it.setExpanded(True)
            self._drag_to(self._drag.pos)

    def _paint_drag(self, d: _Drag):
        c, w = self.colors(), self.viewport().width()
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        def tint(it, color, alpha):
            r, q = self.visualItemRect(it), QColor(color)
            q.setAlpha(alpha)
            p.fillRect(QRect(0, r.y(), w, r.height()), q)
        if d.kind == "step":
            blocks, names = self._blocks(), self._pipeline.names()
            lo, hi = move_range(self._pipeline, d.key)
            zone, q = (blocks[names[lo]][0], blocks[names[hi]][1]), QColor(c["ok"])
            q.setAlpha(34)
            p.fillRect(QRect(0, int(zone[0]), w, int(zone[1] - zone[0])), q)
            now = names.index(d.key)
            if d.target is not None and d.target != now:
                n = names[d.target]
                y = blocks[n][1] if d.target > now else blocks[n][0]
                p.setPen(QPen(QColor(c["bad"] if d.message else c["wire"]), 3))
                p.drawLine(QPointF(0, y), QPointF(w, y))
        else:
            start = None
            for it in self._rows:
                key, name, is_input = self._id(it)
                if (key, name, is_input) == (d.key, d.term, d.from_input):
                    start = it
                elif name is None and not d.heads.get(key, "?"):
                    tint(it, c["ok"], 95 if d.target == (key, NEW) else 45)
                elif name is not None and is_input != d.from_input and not d.errors.get((key, name), "?"):
                    tint(it, c["ok"], 95 if d.target == (key, name) else 45)
            if start is not None:
                p.setPen(QPen(QColor(c["bad"] if d.message else c["wire"]), 2.4))
                p.drawLine(self._port(start, d.from_input), QPointF(d.pos))
                p.setBrush(QColor(c["bad"] if d.message else c["wire"]))
                p.drawEllipse(QPointF(d.pos), 4, 4)
        p.end()

    # ------------------------------------------------------------------ bàn phím + menu chuột phải

    def event(self, e):
        # Phím Delete của cả cửa sổ là "Xóa ROI". Đang đứng trong cây thì Delete là xóa bước / bỏ dây.
        if e.type() == QEvent.Type.ShortcutOverride and e.key() == Qt.Key.Key_Delete:
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        key, it = e.key(), self.currentItem()
        if self._drag is not None and key == Qt.Key.Key_Escape:
            self._end_drag()
            return
        if it is not None and self._drag is None and self._output_key(e, *self._id(it)[:2]):
            return
        if it is None or it.data(0, NODE).kind not in STEP_KINDS or self._drag is not None:
            super().keyPressEvent(e)
            return
        step, name, is_input = self._id(it)
        alt = bool(e.modifiers() & Qt.KeyboardModifier.AltModifier)
        if key == Qt.Key.Key_Delete:
            if name is None:
                self.remove_requested.emit(step)
            elif is_input and (name.startswith((PARAM_IN, SCRIPT_IN)) or self.links_of(step, it.data(0, TERM), True)):
                self.disconnect_requested.emit(step, name)
        elif key == Qt.Key.Key_F2 and name and name.startswith(SCRIPT_IN):
            self.script_input_rename_requested.emit(step, name.removeprefix(SCRIPT_IN))
        elif key == Qt.Key.Key_F2:
            self.rename_requested.emit(step)
        elif alt and key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self.nudge(-1 if key == Qt.Key.Key_Up else 1)
        else:
            super().keyPressEvent(e)

    def _output_key(self, e, key: str, name: str | None) -> bool:
        """Phím trên một dòng của [Outputs]: cùng phím với bước. True = đã xử lý."""
        if key != OUTPUTS_NODE or name is None:
            return False
        out, alt = name.removeprefix(OUTPUT_IN), bool(e.modifiers() & Qt.KeyboardModifier.AltModifier)
        if e.key() == Qt.Key.Key_Delete:
            self.disconnect_requested.emit(key, name)
        elif e.key() == Qt.Key.Key_F2:
            self.output_rename_requested.emit(out)
        elif alt and e.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self.output_move_requested.emit(out, -1 if e.key() == Qt.Key.Key_Up else 1)
        else:
            return False
        return True

    def current_step(self) -> str:
        it = self.currentItem()
        return it.data(0, NODE).key if it is not None and it.data(0, NODE).kind in STEP_KINDS else ""

    def nudge(self, by: int):
        """Đưa bước đang chọn lên / xuống một nấc."""
        name = self.current_step()
        if name:
            self.move_requested.emit(name, self._pipeline.names().index(name) + by)

    def contextMenuEvent(self, e):
        it = self._row_at(e.pos().y())
        if it is not None:
            self.setCurrentItem(it)
        menu = self.build_menu(it)
        if menu.actions():
            menu.exec(e.globalPos())

    def build_menu(self, it: QTreeWidgetItem | None) -> QMenu:
        """Mọi việc làm được bằng kéo thả đều có ở đây: bước nguồn cách vài màn hình thì chọn trong danh sách nhanh hơn kéo."""
        menu = QMenu(self)
        if it is not None and self._pipeline is not None and it.data(0, NODE).kind in STEP_KINDS:
            node, term = it.data(0, NODE), it.data(0, TERM)
            if term is None:
                converter = node.kind == "tool" and self._pipeline.step(node.key).tool.changes_image
                if node.kind == "tool":
                    menu.addAction("Sửa cách đổi ảnh…" if converter else "Sửa tham số và ROI…", lambda: self.edit_requested.emit(node.key))
                    menu.addAction("Cho tham số nhận số đo…", lambda: self.param_requested.emit("", "", node.key, ""))
                if node.kind == "geometry":
                    menu.addAction("Sửa cách dựng…", lambda: self.edit_requested.emit(node.key))
                    if linkable_params(self._pipeline.step(node.key).tool):
                        menu.addAction("Cho tham số nhận số đo…", lambda: self.param_requested.emit("", "", node.key, ""))
                    menu.addSeparator()
                if node.kind in ("tool", "script") and not converter:
                    menu.addAction("Viết code…", lambda: self.code_requested.emit(node.key))
                    menu.addSeparator()
                menu.addAction("Đổi tên…\tF2", lambda: self.rename_requested.emit(node.key))
                menu.addAction("Đưa lên\tAlt+↑", lambda: self.nudge(-1))
                menu.addAction("Đưa xuống\tAlt+↓", lambda: self.nudge(1))
                menu.addAction("Xóa bước\tDelete", lambda: self.remove_requested.emit(node.key))
            else:
                self._add_wire_actions(menu, node, term, it.data(0, IS_INPUT))
            menu.addSeparator()
        elif it is not None and self._pipeline is not None and (it.data(0, TERM) is not None and it.data(0, NODE).key == OUTPUTS_NODE):
            term = it.data(0, TERM)
            name = term.name.removeprefix(OUTPUT_IN)
            self._add_wire_actions(menu, it.data(0, NODE), term, True)
            menu.addAction("Đổi tên cột…\tF2", lambda: self.output_rename_requested.emit(name))
            menu.addAction("Đưa lên\tAlt+↑", lambda: self.output_move_requested.emit(name, -1))
            menu.addAction("Đưa xuống\tAlt+↓", lambda: self.output_move_requested.emit(name, 1))
            menu.addAction("Bỏ khỏi [Outputs]\tDelete", lambda: self.disconnect_requested.emit(OUTPUTS_NODE, term.name))
            menu.addSeparator()
        if self.add_menu is not None:
            menu.addMenu(self.add_menu)
        return menu

    def _add_wire_actions(self, menu: QMenu, node: Node, term: Terminal, is_input: bool):
        sub = menu.addMenu("Nối từ" if is_input else "Nối tới")
        here = (node.key, term.name)
        for there, why in self.wire_errors(*here, is_input).items():
            if why or (there[0] == OUTPUTS_NODE and self.graph.into(*there) is not None):
                continue
            other = self.graph.node(there[0])
            t = next(t for t in (other.outputs if is_input else other.inputs) if t.name == there[1])
            args = there + here if is_input else here + there
            sub.addAction(f"{other.title} ▸ {t.text}", lambda args=args: self._request_wire(*args))
        for key, why in ({} if is_input else self.head_errors(*here)).items():
            if not why:
                text = "[Outputs]" if key == OUTPUTS_NODE else f"{key} ▸ một " + ("đầu vào mới" if self.graph.node(key).kind == "script" else "tham số…")
                sub.addAction(text, lambda args=here + (key, NEW): self._request_wire(*args))
        if sub.isEmpty():
            sub.addAction("(không có đầu nối nào hợp)").setEnabled(False)
        if not is_input or node.key == OUTPUTS_NODE:
            return
        if term.name.startswith(PARAM_IN):
            menu.addAction("Sửa hệ số và giới hạn…", lambda: self.param_requested.emit("", "", node.key, term.name.removeprefix(PARAM_IN)))
            menu.addAction("Bỏ dây, dùng giá trị cố định\tDelete", lambda: self.disconnect_requested.emit(*here))
            return
        if term.name.startswith(SCRIPT_IN):
            menu.addAction("Đổi tên đầu vào…\tF2", lambda: self.script_input_rename_requested.emit(node.key, term.name.removeprefix(SCRIPT_IN)))
            menu.addAction("Bỏ đầu vào này\tDelete", lambda: self.disconnect_requested.emit(*here))
            return
        step = self._pipeline.step(node.key)
        if term.name == ROI_IN.name and isinstance(step, ToolStep):
            if step.fixture is not None:
                what = "hình" if node.kind == "geometry" else "ROI"
                menu.addAction(f"Bỏ dây, cho {what} đứng yên theo ảnh\tDelete", lambda: self.disconnect_requested.emit(*here))
        elif term.name.startswith("src") and self.links_of(node.key, term, True):
            menu.addAction("Bỏ dây\tDelete", lambda: self.disconnect_requested.emit(*here))
