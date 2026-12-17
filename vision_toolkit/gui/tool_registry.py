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
from ..tools.blob import BlobTool
from ..tools.circle_line_fit import CircleFinderTool, LineFinderTool
from ..tools.histogram import HistogramTool
from ..tools.pattern_match import PatternMatchTool


@dataclass
class Param:
    """Một tham số của Tool, đủ thông tin để viewer tự dựng ô nhập.

    kind      "choice" (danh sách), "float", "int", "bool" (ô tick)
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
    none_text: str = "Không dùng"     # chữ hiện ở ô nhập khi giá trị là None (vd "Tự động")


@dataclass
class ToolSpec:
    name: str
    factory: Callable[..., Tool]
    params: list[Param]
    roi_kinds: tuple[str, ...]          # "rect", "rotated", "annulus"; loại đầu = mặc định khi chọn tool
    table: Callable[[ToolResult], tuple[list[str], list[list]]] = lambda r: ([], [])
    summary: Callable[[ToolResult], str] = lambda r: ""
    description: str = ""
    scan_axis: str | None = None      # mũi tên chiều quét cố định ("x" = trục u); None = theo tham số direction/scan
    trainable: bool = False           # Tool cần "dạy" mẫu trước khi chạy (PatternMatch): viewer hiện nút Train

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params}

    def create(self, params: dict, template=None) -> Tool:
        """Dựng Tool từ giá trị form. Tool trainable nhận thêm mẫu đã train (ảnh xám 2D)."""
        if self.trainable:
            return self.factory(template=template, **params)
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
    roi_kinds=("rect", "rotated", "annulus"),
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


# --- CircleFinder (buổi 5, vào viewer buổi 6) ---

def _circlefinder_summary(r: ToolResult) -> str:
    v = r.values
    if "r" not in v:
        return ""
    return (f"tâm ({v['cx']:.3f}, {v['cy']:.3f})   ·   r = {v['r']:.3f} px   ·   rms = {v['rms']:.3f} px   ·   "
            f"dùng {v['n_used']}/{v['n_found']} điểm, phủ cung {v['arc_deg']:.0f}°")


CIRCLE_FINDER = ToolSpec(
    name="CircleFinder",
    factory=CircleFinderTool,
    roi_kinds=("annulus",),
    table=_linefinder_table,             # cùng dạng bảng điểm: caliper, x, y, residual, inlier
    summary=_circlefinder_summary,
    description="Tìm đường tròn: N caliper đặt theo tia trên vành khuyên, quét ra/vào (mũi tên), fit tròn + RANSAC. "
                "Bấm ở tâm, kéo tới biên tròn.",
    params=[
        Param("n_calipers", "Số caliper", "int", 24, minimum=3, maximum=720),
        Param("scan", "Chiều quét", "choice", "outward", choices=("outward", "inward"),
              tooltip="outward: từ vòng trong ra vòng ngoài · inward: ngược lại"),
        Param("caliper_width", "Bề dày caliper (px)", "float", 5.0, minimum=1, maximum=1000, step=1, decimals=1),
        Param("polarity", "Polarity", "choice", "any", choices=("any", DARK_TO_LIGHT, LIGHT_TO_DARK),
              tooltip="Theo chiều quét: vật sáng trên nền tối, quét outward gặp cạnh sáng→tối"),
        Param("edge_pick", "Chọn cạnh", "choice", "strongest", choices=("strongest", "first")),
        Param("outliers", "Loại ngoại lai", "choice", "ransac", choices=("ransac", "none")),
        Param("inlier_tol", "Ngưỡng inlier (px)", "float", 0.5, minimum=0.01, maximum=100, step=0.1, decimals=2),
        Param("filter_sigma", "Lọc Gauss σ (px)", "float", 1.0, minimum=0, maximum=10, step=0.1, decimals=2),
        Param("contrast_threshold", "Ngưỡng tương phản", "float", 10.0, minimum=0, maximum=65535, step=1,
              decimals=1),
    ],
)


# --- Blob (buổi 6) ---

def _f(v, fmt=".3f"):
    return "—" if v is None else format(v, fmt)


def _blob_table(r: ToolResult):
    cols = ["#", "diện tích", "cx", "cy", "góc", "dài/ngắn", "độ tròn", "lỗ", "chạm biên"]
    rows = [[b["id"], f"{b['area']:.2f}", f"{b['cx']:.3f}", f"{b['cy']:.3f}", f"{b['angle_deg']:.1f}",
             _f(b["elongation"], ".2f"), _f(b["circularity"]), b["holes"], "có" if b["touches_border"] else ""]
            for b in r.values.get("blobs", [])]
    rows += [[f"× {b['reject']}", f"{b['area']:.2f}", f"{b['cx']:.3f}", f"{b['cy']:.3f}", "", "", "", "", ""]
             for b in r.values.get("rejected", [])]
    return cols, rows


def _blob_summary(r: ToolResult) -> str:
    v = r.values
    if "count" not in v:
        return ""
    s = f"{v['count']} blob   ·   ngưỡng t = {v['threshold']:g}"
    if v["n_rejected"]:
        s += f"   ·   loại {v['n_rejected']}"
    if r.passed is not None:
        s += "   ·   PASS" if r.passed else "   ·   FAIL"
    return s


def _make_blob(connectivity: str = "8", **kw) -> BlobTool:
    """Ô chọn trả về chữ "4"/"8"; BlobTool cần số."""
    return BlobTool(connectivity=int(connectivity), **kw)


BLOB = ToolSpec(
    name="Blob",
    factory=_make_blob,
    roi_kinds=("rect", "rotated", "annulus"),
    table=_blob_table,
    summary=_blob_summary,
    description="Tách vật khỏi nền bằng ngưỡng, gom pixel liền nhau thành blob, đo diện tích, trọng tâm, góc. "
                "Đồ thị dưới: histogram ROI + ngưỡng.",
    params=[
        Param("polarity", "Vật", "choice", "light", choices=("light", "dark"),
              tooltip="light: vật sáng trên nền tối · dark: vật tối trên nền sáng"),
        Param("threshold_mode", "Ngưỡng", "choice", "otsu", choices=("otsu", "fixed")),
        Param("threshold", "Ngưỡng cố định", "float", 128.0, minimum=0, maximum=65535, step=1, decimals=1,
              tooltip="Chỉ dùng khi Ngưỡng = fixed. Pixel > t là vật sáng"),
        Param("softness", "Độ mềm (mức xám)", "float", 0.0, minimum=0, maximum=65535, step=5, decimals=1,
              tooltip="0 = đếm pixel. Đặt ≈ |vật − nền| (vd 160) và ngưỡng ở giữa để đo diện tích/trọng tâm subpixel"),
        Param("connectivity", "Lân cận", "choice", "8", choices=("8", "4")),
        Param("min_area", "Diện tích min (px²)", "float", 10.0, minimum=0, maximum=1e8, step=10, decimals=1),
        Param("max_area", "Diện tích max (px²)", "float", None, minimum=0, maximum=1e8, step=100, decimals=1,
              none_at_minimum=True, tooltip="0 = không giới hạn"),
        Param("exclude_border", "Bỏ blob chạm biên ROI", "bool", False),
        Param("sort_by", "Sắp xếp", "choice", "area", choices=("area", "x", "y")),
        Param("max_blobs", "Giữ tối đa", "int", None, minimum=0, maximum=100000, none_at_minimum=True,
              tooltip="0 = tất cả"),
        Param("expected_count", "Số blob mong đợi", "int", None, minimum=-1, maximum=100000, none_at_minimum=True,
              tooltip="-1 = không kiểm. Đặt 0 để kiểm 'không có khuyết tật' (PASS khi không tìm thấy blob nào)"),
    ],
)

# --- PatternMatch (buổi 7) ---

def _pattern_table(r: ToolResult):
    cols = ["#", "x (tâm)", "y (tâm)", "góc (°)", "score"]
    rows = [[m["id"], f"{m['x']:.3f}", f"{m['y']:.3f}", f"{m['angle']:+.3f}", f"{m['score']:.4f}"]
            for m in r.values.get("matches", [])]
    return cols, rows


def _pattern_summary(r: ToolResult) -> str:
    v = r.values
    if "count" not in v:
        return ""
    w, h = v["template_size"]
    s = f"{v['count']} kết quả   ·   điểm cao nhất {v['best_score']:.4f}   ·   mẫu {w}×{h}"
    if "levels" in v:
        s += f"   ·   pyramid {v['levels']} cấp, {v['n_angles_top']} góc ở cấp đỉnh"
    if r.passed is not None:
        s += "   ·   PASS" if r.passed else "   ·   FAIL"
    return s


PATTERN_MATCH = ToolSpec(
    name="PatternMatch",
    factory=PatternMatchTool,
    roi_kinds=("rect",),
    table=_pattern_table,
    summary=_pattern_summary,
    trainable=True,
    description="Tìm mẫu bằng NCC (bất biến độ sáng) + góc xoay, pyramid thô → tinh. 1) Vẽ ROI quanh vật mẫu, bấm "
                "\"Train mẫu từ ROI\". 2) Vẽ ROI vùng tìm (mẫu phải nằm trọn trong đó) hoặc xóa ROI để tìm cả ảnh.",
    params=[
        Param("min_score", "Điểm tối thiểu", "float", 0.7, minimum=0, maximum=1, step=0.05, decimals=3,
              tooltip="NCC ∈ [−1, 1]; 1 = giống hệt (sai khác sáng/tối tuyến tính vẫn = 1)"),
        Param("max_results", "Số kết quả tối đa", "int", 1, minimum=1, maximum=1000),
        Param("min_distance", "Khoảng cách tối thiểu (px)", "float", None, minimum=0, maximum=1e5, step=1,
              decimals=1, none_at_minimum=True, tooltip="Giữa hai kết quả. 0 = tự động (nửa cạnh ngắn của mẫu)"),
        Param("subpixel", "Subpixel", "choice", "quad2d", choices=("quad2d", "parabola", "none"),
              tooltip="quad2d: mặt bậc hai 3×3 · parabola: parabol riêng x, y · none: vị trí nguyên"),
        Param("expected_count", "Số kết quả mong đợi", "int", None, minimum=-1, maximum=1000, none_at_minimum=True,
              tooltip="-1 = không kiểm (PASS khi thấy ≥ 1)"),
        Param("angle_min", "Góc nhỏ nhất (°)", "float", -180.0, minimum=-360, maximum=360, step=5, decimals=1,
              tooltip="Khoảng góc tìm. 0..0 = không xoay (nhanh nhất). −180..180 = mọi hướng"),
        Param("angle_max", "Góc lớn nhất (°)", "float", 180.0, minimum=-360, maximum=360, step=5, decimals=1,
              tooltip="> 0 = vật quay thuận chiều kim đồng hồ so với lúc train"),
        Param("levels", "Số cấp pyramid", "int", None, minimum=0, maximum=5, none_at_minimum=True, none_text="Tự động",
              tooltip="0 = tự chọn (mẫu ở cấp đỉnh còn ≥ 12 px) · 1 = không dùng pyramid (chậm, để so sánh)"),
        Param("smooth_sigma", "Làm mờ σ (px)", "float", 1.0, minimum=0, maximum=5, step=0.25, decimals=2,
              tooltip="Làm mờ cả ảnh và mẫu trước khi so: giảm lệch góc do nội suy mẫu xoay. 0 = tắt"),
    ],
)

TOOLS: dict[str, ToolSpec] = {s.name: s for s in (CALIPER, LINE_FINDER, CIRCLE_FINDER, BLOB, HISTOGRAM,
                                                  PATTERN_MATCH)}
