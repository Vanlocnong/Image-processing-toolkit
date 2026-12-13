"""Danh sách Tool mà viewer biết: tên, tham số (để tự sinh form), cách trình bày kết quả thành bảng.

Đây là chỗ DUY NHẤT phải sửa khi thêm một Tool vào viewer. Viewer không import CaliperTool trực tiếp,
không biết "edges" hay "width" là gì: nó chỉ đọc ToolSpec, tạo Tool, gọi tool.run(image, roi)
rồi vẽ result.graphics và in bảng do `table` trả về. Thuật toán vẫn nằm hết trong tools/.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ..core.tool import Tool, ToolResult
from ..tools.caliper import DARK_TO_LIGHT, LIGHT_TO_DARK, CaliperTool
from ..tools.circle_line_fit import LineFinderTool
from ..tools.histogram import HistogramTool


@dataclass
class Param:
    """Một tham số của Tool, đủ thông tin để viewer tự dựng ô nhập.

    kind      "choice" (danh sách), "float", "int"
    none_at   với số: giá trị nhỏ nhất của ô nhập có nghĩa là None ("Không dùng"),
              cho các tham số tùy chọn như expected_width, max_edges
    """
    name: str
    label: str
    kind: str
    default: Any
    choices: tuple = ()
    minimum: float = 0
    maximum: float = 1e6
    step: float = 1
    decimals: int = 2
    none_at_minimum: bool = False
    tooltip: str = ""


@dataclass
class ToolSpec:
    name: str
    factory: Callable[..., Tool]
    params: list[Param]
    roi_kinds: tuple[str, ...]                                  # "rect", "rotated"
    table: Callable[[ToolResult], tuple[list[str], list[list]]] = lambda r: ([], [])
    summary: Callable[[ToolResult], str] = lambda r: ""
    description: str = ""
    scan_axis: str | None = None      # mũi tên chiều quét cố định trên ROI ("x" = trục u); None = theo tham số direction

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params}

    def create(self, params: dict) -> Tool:
        return self.factory(**params)


# --- Caliper ---

def _caliper_table(r: ToolResult):
    cols = ["#", "pos", "x", "y", "polarity", "contrast"]
    rows = [[k, f"{e['pos']:.3f}", f"{e['x']:.3f}", f"{e['y']:.3f}",
             "tối→sáng" if e["polarity"] == DARK_TO_LIGHT else "sáng→tối", f"{e['contrast']:.1f}"]
            for k, e in enumerate(r.values.get("edges", []))]
    return cols, rows


def _caliper_summary(r: ToolResult) -> str:
    n = len(r.values.get("edges", []))
    w = r.values.get("width")
    s = f"{n} cạnh"
    if w is not None:
        s += f"   ·   bề rộng = {w:.3f} px"
    return s


CALIPER = ToolSpec(
    name="Caliper",
    factory=CaliperTool,
    roi_kinds=("rect", "rotated"),
    table=_caliper_table,
    summary=_caliper_summary,
    description="Dò cạnh subpixel dọc hướng quét. ROI xoay: kéo chuột cắt ngang cạnh theo chiều muốn quét.",
    params=[
        Param("mode", "Chế độ", "choice", "edges", choices=("edges", "pair"),
              tooltip="edges: liệt kê cạnh · pair: đo bề rộng giữa hai cạnh ngược polarity"),
        Param("direction", "Hướng quét", "choice", "x", choices=("x", "y"),
              tooltip="Rect: x = trái→phải, y = trên→dưới · ROI xoay: x = trục u (width), y = trục v"),
        Param("polarity", "Polarity", "choice", "any", choices=("any", DARK_TO_LIGHT, LIGHT_TO_DARK)),
        Param("filter_sigma", "Lọc Gauss σ (px)", "float", 1.0, minimum=0, maximum=10, step=0.1, decimals=2),
        Param("contrast_threshold", "Ngưỡng tương phản", "float", 10.0, minimum=0, maximum=65535, step=1,
              decimals=1),
        Param("max_edges", "Số cạnh tối đa", "int", None, minimum=0, maximum=1000, none_at_minimum=True,
              tooltip="0 = không giới hạn"),
        Param("expected_width", "Bề rộng kỳ vọng (px)", "float", None, minimum=0, maximum=1e5, step=1,
              decimals=2, none_at_minimum=True, tooltip="Chỉ dùng ở mode pair. 0 = không dùng"),
    ],
)


# --- Histogram ---

def _histogram_table(r: ToolResult):
    keys = ["mean", "std", "min", "max", "median", "count"]
    return ["đại lượng", "giá trị"], [[k, f"{r.values[k]:.3f}" if isinstance(r.values[k], float)
                                       else str(r.values[k])] for k in keys if k in r.values]


HISTOGRAM = ToolSpec(
    name="Histogram",
    factory=HistogramTool,
    roi_kinds=("rect", "rotated"),
    table=_histogram_table,
    summary=lambda r: f"mean = {r.values['mean']:.2f}   ·   std = {r.values['std']:.2f}" if r.success else "",
    description="Thống kê mức xám trong ROI.",
    params=[Param("bins", "Số bin", "int", 256, minimum=2, maximum=65536)],
)

# --- LineFinder (buổi 5) ---

def _linefinder_table(r: ToolResult):
    cols = ["caliper", "x", "y", "residual", "dùng", "contrast"]
    rows = []
    for k, p in enumerate(r.values.get("points", [])):
        if p is None:
            rows.append([k, "—", "—", "—", "không thấy cạnh", "—"])
        else:
            res = "—" if p["residual"] is None else f"{p['residual']:+.3f}"
            rows.append([k, f"{p['x']:.3f}", f"{p['y']:.3f}", res, "inlier" if p["inlier"] else "× ngoại lai",
                         f"{p['contrast']:.1f}"])
    return cols, rows


def _linefinder_summary(r: ToolResult) -> str:
    v = r.values
    if "angle_deg" not in v:
        return ""
    x, y = v["point"]
    return (f"góc = {v['angle_deg']:.3f}°   ·   điểm ({x:.3f}, {y:.3f})   ·   rms = {v['rms']:.3f} px   ·   "
            f"dùng {v['n_used']}/{v['n_found']} điểm ({v['n_calipers']} caliper)")


LINE_FINDER = ToolSpec(
    name="LineFinder",
    factory=LineFinderTool,
    roi_kinds=("rect", "rotated"),
    table=_linefinder_table,
    summary=_linefinder_summary,
    scan_axis="x",
    description="Tìm đường thẳng: N caliper xếp dọc ROI, mỗi caliper quét theo trục u (mũi tên), "
                "fit TLS + RANSAC. ROI xoay: kéo chuột cắt ngang cạnh.",
    params=[
        Param("n_calipers", "Số caliper", "int", 10, minimum=2, maximum=500),
        Param("caliper_width", "Bề dày caliper (px)", "float", 5.0, minimum=1, maximum=1000, step=1, decimals=1,
              tooltip="Số hàng lấy trung bình trong mỗi caliper"),
        Param("polarity", "Polarity", "choice", "any", choices=("any", DARK_TO_LIGHT, LIGHT_TO_DARK)),
        Param("edge_pick", "Chọn cạnh", "choice", "strongest", choices=("strongest", "first"),
              tooltip="strongest: tương phản lớn nhất · first: gặp đầu tiên theo chiều quét"),
        Param("outliers", "Loại ngoại lai", "choice", "ransac", choices=("ransac", "none")),
        Param("inlier_tol", "Ngưỡng inlier (px)", "float", 0.5, minimum=0.01, maximum=100, step=0.1, decimals=2),
        Param("filter_sigma", "Lọc Gauss σ (px)", "float", 1.0, minimum=0, maximum=10, step=0.1, decimals=2),
        Param("contrast_threshold", "Ngưỡng tương phản", "float", 10.0, minimum=0, maximum=65535, step=1,
              decimals=1),
    ],
)

TOOLS: dict[str, ToolSpec] = {s.name: s for s in (CALIPER, LINE_FINDER, HISTOGRAM)}
