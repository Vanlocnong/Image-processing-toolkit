"""Đầu nối (terminal) có kiểu và dây nối giữa các bước của Pipeline (buổi 20).

Tới buổi 19, "bước sau dùng kết quả bước trước" chỉ là tên bước ghi trong `sources` / `fixture`: máy hiểu, người khó nhìn.
Module này dịch Pipeline thành một ĐỒ THỊ để hiện như cây tool của VisionPro:

    Node      một bước, có đầu vào (inputs) và đầu ra (outputs)
    Terminal  một đầu nối: tên, kiểu, nhãn
    Link      một dây: đầu ra của bước trên → đầu vào của bước dưới

Đồ thị chỉ ĐỌC từ Pipeline, không lưu riêng: sửa Pipeline rồi gọi job_graph lại. Một nguồn duy nhất thì hình không thể lệch
với thứ thực sự chạy. Module này không tính toán gì trên ảnh và không biết gì về Qt.

Vì sao đầu nối phải có kiểu: tâm lỗ tròn và cạnh thẳng đều là "kết quả vị trí", nhưng đo góc giữa một lỗ và một cạnh thì vô nghĩa.
Kiểu cho phép trả lời "nối được không" trước khi chạy ảnh. Bảng ACCEPTS là toàn bộ luật nối dây.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

# --- kiểu dữ liệu chạy trên dây ---
IMAGE = "image"               # ảnh xám
POSE = "pose"                 # vị trí + góc
POINT = "point"               # chỉ vị trí: tâm lỗ tròn, trọng tâm blob
LINE = "line"                 # đường thẳng: một điểm + góc
TRANSFORM = "transform"       # phép dời + xoay T của Fixture
NUMBER = "number"
BOOL = "bool"                 # đạt / không đạt
CALIB = "calib"               # phép đổi pixel → mm

TYPE_LABELS = {IMAGE: "ảnh", POSE: "tư thế (vị trí + góc)", POINT: "điểm", LINE: "đường thẳng", TRANSFORM: "phép dời T",
               NUMBER: "số", BOOL: "đạt / không đạt", CALIB: "phép đổi px → mm"}

# Đầu vào kiểu này nhận đầu ra những kiểu nào. Tư thế và đường thẳng đều chứa một điểm nên dùng làm điểm được; ngược lại thì không:
# từ một điểm không suy ra được góc. POSE nhận POINT vì Fixture chỉ bù vị trí vẫn có ích (vật không xoay).
ACCEPTS = {IMAGE: (IMAGE,), POSE: (POSE, POINT, LINE), POINT: (POINT, POSE, LINE), LINE: (LINE,), TRANSFORM: (TRANSFORM,),
           NUMBER: (NUMBER,), BOOL: (BOOL,), CALIB: (CALIB,)}


def can_connect(out_type: str, in_type: str) -> bool:
    return out_type in ACCEPTS[in_type]


@dataclass(frozen=True)
class Terminal:
    """name   đầu ra: đường dẫn trong ToolResult.values ("width", "blobs.0.area"), cùng cách viết với `field` của Gauge;
              riêng "pose", "passed", "T" lấy từ StepResult. Đầu vào: tên cố định ("image", "roi_T", "src0"...)
    label     chữ hiện trên cây, rỗng = dùng name
    unit      đơn vị để hiển thị
    tip       giải thích khi rê chuột
    optional  đầu vào không nối vẫn chạy được"""
    name: str
    type: str
    label: str = ""
    unit: str = ""
    tip: str = ""
    optional: bool = False

    @property
    def text(self) -> str:
        return self.label or self.name


@dataclass(frozen=True)
class Node:
    key: str                          # tên bước, hoặc IMAGE_NODE / CALIB_NODE
    title: str
    kind: str                         # "source" | "tool" | "fixture" | "gauge" | "outputs"
    tool_name: str
    inputs: tuple[Terminal, ...] = ()
    outputs: tuple[Terminal, ...] = ()

    def output(self, name: str) -> Terminal | None:
        return next((t for t in self.outputs if t.name == name), None)


@dataclass(frozen=True)
class Link:
    """src_out rỗng = bước nguồn không có đầu ra nào hợp kiểu với đầu vào này: dây sai, chạy sẽ lỗi."""
    src: str
    src_out: str
    dst: str
    dst_in: str
    type: str

    @property
    def ok(self) -> bool:
        return bool(self.src_out)


@dataclass(frozen=True)
class Graph:
    nodes: tuple[Node, ...]
    links: tuple[Link, ...]

    def node(self, key: str) -> Node:
        return next(n for n in self.nodes if n.key == key)

    def into(self, key: str, name: str) -> Link | None:
        return next((k for k in self.links if (k.dst, k.dst_in) == (key, name)), None)


# Tên bước không thể trùng ba khóa này: tên bước không bắt đầu bằng "@" trong job nào sinh ra từ phần mềm, và nếu có thì
# job_graph báo lỗi thay vì vẽ sai.
IMAGE_NODE, CALIB_NODE, OUTPUTS_NODE = "@image", "@calib", "@outputs"
PARAM_IN, OUTPUT_IN = "param:", "out:"            # tên đầu vào: "param:threshold" của một tool, "out:rong_ranh" của [Outputs] (buổi 22)
IMAGE_OUT = Terminal("image", IMAGE, "Ảnh", tip="Ảnh xám đang mở")
CALIB_OUT = Terminal("calib", CALIB, "px → mm", tip="Phép đổi pixel sang mm gắn trong job")
IMAGE_IN = Terminal("image", IMAGE, "Ảnh")
ROI_IN = Terminal("roi_T", TRANSFORM, "Dời ROI theo", tip="ROI vẽ trên ảnh train được dời và xoay theo phép T này", optional=True)
CALIB_IN = Terminal("calib", CALIB, "px → mm", tip="Cần hiệu chuẩn vì số đo tính bằng mm")
PASSED = Terminal("passed", BOOL, "passed", tip="Đạt / không đạt")

FIXTURE_ONE = (Terminal("src0", POSE, "Tư thế nguồn", tip="Vị trí và góc của vật trên ảnh này"),)
FIXTURE_TWO = (Terminal("src0", POINT, "Điểm gốc", tip="Gốc của hệ tọa độ"),
               Terminal("src1", POINT, "Điểm hướng x", tip="Trục x đi từ điểm gốc tới điểm này"))
FIXTURE_OUT = (Terminal("T", TRANSFORM, "Phép dời T", tip="Đưa mọi thứ vẽ trên ảnh train sang ảnh này. Số hiện trên cây: vật đã dời (x, y) và xoay bao nhiêu"),
               Terminal("pose", POSE, "Gốc tọa độ", tip="Vị trí và góc của hệ tọa độ trên ảnh này"),
               Terminal("x_axis", LINE, "Trục x", tip="Trục x của hệ tọa độ, dùng như một đường thẳng để đo góc"))


def _pick_output(node: Node, want: str) -> str:
    """Đầu ra của `node` hợp với đầu vào kiểu `want`: ưu tiên đúng kiểu, rồi tới kiểu đổi được. Rỗng = không có."""
    for t in ACCEPTS[want]:
        for out in node.outputs:
            if out.type == t:
                return out.name
    return ""


def job_graph(pipeline) -> Graph:
    """Pipeline → các bước với đầu nối và dây. Thứ tự giữ nguyên thứ tự chạy, nên dây luôn đi từ trên xuống."""
    from .pipeline import UNWIRED, FixtureStep, GaugeStep          # pipeline import tool, tool import module này: nạp muộn để khỏi vòng tròn
    nodes: list[Node] = [Node(IMAGE_NODE, "Ảnh vào", "source", "", outputs=(IMAGE_OUT,))]
    links: list[Link] = []
    if any(n in (IMAGE_NODE, CALIB_NODE, OUTPUTS_NODE) for n in pipeline.names()):
        raise ValueError(f"Tên bước {IMAGE_NODE!r}, {CALIB_NODE!r}, {OUTPUTS_NODE!r} dành riêng cho nguồn ảnh, hiệu chuẩn và [Outputs]")
    if pipeline.calibration is not None:
        nodes.append(Node(CALIB_NODE, "Hiệu chuẩn", "source", "", outputs=(CALIB_OUT,)))
    # Gauge, dây vào tham số và [Outputs] có thể lấy một kết quả ngoài danh sách đầu ra khai sẵn (vd. blobs.2.area): thêm đầu ra đó để dây có chỗ bám.
    extra: dict[str, list[str]] = {}
    for s in pipeline.steps:
        if isinstance(s, GaugeStep) and s.field:
            extra.setdefault(s.sources[0], []).append(s.field)
        for k in getattr(s, "links", ()):
            extra.setdefault(k.source, []).append(k.output)
    for o in pipeline.outputs:
        extra.setdefault(o.source, []).append(o.output)

    def connect(src: str, src_out: str, dst: str, term: Terminal):
        links.append(Link(src, src_out, dst, term.name, term.type))

    done: dict[str, Node] = {}
    for s in pipeline.steps:
        if isinstance(s, FixtureStep):
            inputs = FIXTURE_ONE if len(s.sources) == 1 else FIXTURE_TWO
            node = Node(s.name, s.name, "fixture", "Fixture", inputs, _with_extra(FIXTURE_OUT, extra.get(s.name, [])))
        elif isinstance(s, GaugeStep):
            inputs = s.tool.source_terminals(s.field)
            if s.tool.needs_calibration:
                inputs += (CALIB_IN,)
                if pipeline.calibration is not None:
                    connect(CALIB_NODE, CALIB_OUT.name, s.name, CALIB_IN)
            node = Node(s.name, s.name, "gauge", s.tool.name, inputs, _with_extra(s.tool.outputs(s.field), extra.get(s.name, [])))
        else:
            lost = s.fixture == UNWIRED            # mất dây (Fixture bị xóa) khác với "đứng yên theo ảnh": phải nối lại
            inputs = (IMAGE_IN,) + ((replace(ROI_IN, optional=not lost),) if s.roi is not None else ())
            connect(IMAGE_NODE, IMAGE_OUT.name, s.name, IMAGE_IN)
            if s.fixture is not None and not lost:
                connect(s.fixture, "T", s.name, ROI_IN)
            for k in s.links:
                p = s.tool.param(k.param)
                term = Terminal(PARAM_IN + p.name, NUMBER, p.label, tip=p.tooltip)
                inputs += (term,)
                if k.source != UNWIRED:
                    connect(k.source, k.output, s.name, term)
            node = Node(s.name, s.name, "tool", s.tool.name, inputs, _with_extra(s.tool.outputs(), extra.get(s.name, [])))
        for term, src in zip(inputs, getattr(s, "sources", ())):
            if src == UNWIRED:
                continue
            field = getattr(s, "field", None)
            connect(src, field or _pick_output(done[src], term.type), s.name, term)
        done[s.name] = node
        nodes.append(node)
    terms = []
    for o in pipeline.outputs:
        src = done[o.source].output(o.output) if o.source != UNWIRED else None
        term = Terminal(OUTPUT_IN + o.name, src.type if src else NUMBER, o.name, src.unit if src else "", "Tên này là tên cột trong ket_qua.csv")
        terms.append(term)
        if src is not None:
            connect(o.source, o.output, OUTPUTS_NODE, term)
    nodes.append(Node(OUTPUTS_NODE, "[Outputs]", "outputs", "", tuple(terms)))
    return Graph(tuple(nodes), tuple(links))


def _with_extra(outputs: tuple[Terminal, ...], fields: list[str]) -> tuple[Terminal, ...]:
    have = {t.name for t in outputs}
    new = [f for f in dict.fromkeys(fields) if f not in have]
    return outputs + tuple(Terminal(f, NUMBER, tip="Kết quả ngoài danh sách khai sẵn, được một dây dùng tới") for f in new)


def read_output(step_result, term: Terminal) -> Any:
    """Giá trị của một đầu ra ở lần chạy vừa rồi. None = không có (bước lỗi, bị bỏ qua, hoặc tool không tìm thấy gì)."""
    if step_result is None or not step_result.success:
        return None
    if term.name in ("pose", "x_axis"):
        return step_result.result.pose
    if term.name == "T":
        return step_result.transform
    if term.name == "passed":
        return step_result.result.passed
    obj = step_result.result.values
    for key in term.name.split("."):
        try:
            obj = obj[int(key)] if isinstance(obj, (list, tuple)) else obj[key]
        except (KeyError, IndexError, ValueError, TypeError):
            return None
    return obj
