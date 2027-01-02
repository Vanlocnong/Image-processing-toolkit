"""Danh sách Tool mà viewer biết: tên, tham số (để tự sinh form), cách trình bày kết quả thành bảng.

Đây là chỗ DUY NHẤT phải sửa khi thêm một Tool vào viewer (chỉ phần trình bày: bảng, tóm tắt, loại ROI;
tham số đọc thẳng từ Tool.PARAMS từ buổi 10). Viewer không import CaliperTool trực tiếp,
không biết "edges" hay "width" là gì: nó chỉ đọc ToolSpec, tạo Tool, gọi tool.run(image, roi)
rồi vẽ result.graphics và in bảng do `table` trả về. Thuật toán vẫn nằm hết trong tools/.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable

from ..core.params import Param
from ..core.text_rule import short
from ..core.tool import Tool, ToolResult
from ..tools.caliper import DARK_TO_LIGHT, CaliperTool
from ..tools.blob import BlobTool
from ..tools.circle_line_fit import CircleFinderTool, LineFinderTool
from ..tools.code_reader import CodeReaderTool
from ..tools.gauge import TEXT_UNIT, GaugeTool, value_mm
from ..tools.geometry import CreateCircleTool, CreateLineTool, IntersectLineLineTool
from ..tools.image_convert import ImageConvertTool
from ..tools.histogram import HistogramTool
from ..tools.mtf_sfr import MtfSfrTool
from ..tools.ocr import OcrTool
from ..tools.pattern_match import PatternMatchTool


@dataclass
class ToolSpec:
    """Phần "trình bày" của một Tool trên viewer. Tham số KHÔNG khai báo ở đây nữa (buổi 10): đọc từ
    tool_cls.PARAMS, nên Tool và viewer không thể lệch nhau. `overrides` chỉ đổi giá trị mặc định trên viewer."""
    tool_cls: type[Tool]
    roi_kinds: tuple[str, ...]          # "rect", "rotated", "annulus"; loại đầu = mặc định khi chọn tool
    table: Callable[[ToolResult], tuple[list[str], list[list]]] = lambda r: ([], [])
    summary: Callable[[ToolResult], str] = lambda r: ""
    description: str = ""
    scan_axis: str | None = None      # mũi tên chiều quét cố định ("x" = trục u); None = theo tham số direction/scan
    teachable: bool = False           # Tool đọc chữ bằng bộ chữ đã dạy (Ocr, buổi 24): viewer hiện khung "Bộ chữ"
    trainable: bool = False           # Tool cần "dạy" mẫu trước khi chạy (PatternMatch): viewer hiện nút Train
    overrides: dict[str, Any] = field(default_factory=dict)   # mặc định riêng của viewer

    @property
    def name(self) -> str:
        return self.tool_cls.name

    @property
    def params(self) -> list[Param]:
        """Các Param hiện trên form: bỏ tham số hidden, áp mặc định riêng của viewer."""
        return [replace(p, default=self.overrides.get(p.name, p.default)) for p in self.tool_cls.PARAMS
                if not p.hidden]

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params}

    def create(self, params: dict, template=None, font=()) -> Tool:
        """Dựng Tool từ giá trị form. Tool trainable nhận thêm mẫu đã train (ảnh xám 2D), tool teachable nhận bộ chữ."""
        if self.teachable:
            return self.tool_cls(font=font, **params)
        if self.trainable:
            return self.tool_cls(template=template, **params)
        return self.tool_cls(**params)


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
    tool_cls=CaliperTool,
    roi_kinds=("rect", "rotated"),
    table=_caliper_table,
    summary=_caliper_summary,
    description="Dò cạnh subpixel dọc hướng quét. ROI xoay: kéo chuột cắt ngang cạnh theo chiều muốn quét.",
)


# --- Histogram ---

def _histogram_table(r: ToolResult):
    keys = ["mean", "std", "min", "max", "median", "count"]
    return ["đại lượng", "giá trị"], [[k, f"{r.values[k]:.3f}" if isinstance(r.values[k], float)
                                       else str(r.values[k])] for k in keys if k in r.values]


HISTOGRAM = ToolSpec(
    tool_cls=HistogramTool,
    roi_kinds=("rect", "rotated", "annulus"),
    table=_histogram_table,
    summary=lambda r: f"mean = {r.values['mean']:.2f}   ·   std = {r.values['std']:.2f}" if r.success else "",
    description="Thống kê mức xám trong ROI.",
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
    tool_cls=LineFinderTool,
    roi_kinds=("rect", "rotated"),
    table=_linefinder_table,
    summary=_linefinder_summary,
    scan_axis="x",
    description="Tìm đường thẳng: N caliper xếp dọc ROI, mỗi caliper quét theo trục u (mũi tên), "
                "fit TLS + RANSAC. ROI xoay: kéo chuột cắt ngang cạnh.",
)


# --- CircleFinder (buổi 5, vào viewer buổi 6) ---

def _circlefinder_summary(r: ToolResult) -> str:
    v = r.values
    if "r" not in v:
        return ""
    d = v["r"] - v["r_raw"]
    bu = f" (đã bù {d:+.3f})" if d else ""
    return (f"tâm ({v['cx']:.3f}, {v['cy']:.3f})   ·   r = {v['r']:.3f} px{bu}   ·   rms = {v['rms']:.3f} px   ·   "
            f"dùng {v['n_used']}/{v['n_found']} điểm, phủ cung {v['arc_deg']:.0f}°")


CIRCLE_FINDER = ToolSpec(
    tool_cls=CircleFinderTool,
    roi_kinds=("annulus",),
    table=_linefinder_table,             # cùng dạng bảng điểm: caliper, x, y, residual, inlier
    summary=_circlefinder_summary,
    description="Tìm đường tròn: N caliper đặt theo tia trên vành khuyên, quét ra/vào (mũi tên), fit tròn + RANSAC. "
                "Bấm ở tâm, kéo tới biên tròn.",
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


BLOB = ToolSpec(
    tool_cls=BlobTool,
    roi_kinds=("rect", "rotated", "annulus"),
    table=_blob_table,
    summary=_blob_summary,
    description="Tách vật khỏi nền bằng ngưỡng, gom pixel liền nhau thành blob, đo diện tích, trọng tâm, góc. "
                "Đồ thị dưới: histogram ROI + ngưỡng.",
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
    tool_cls=PatternMatchTool,
    roi_kinds=("rect",),
    table=_pattern_table,
    summary=_pattern_summary,
    trainable=True,
    overrides={"angle_min": -180.0, "angle_max": 180.0},     # viewer: mặc định tìm mọi hướng
    description="Tìm mẫu bằng NCC (bất biến độ sáng) + góc xoay, pyramid thô → tinh. 1) Vẽ ROI quanh vật mẫu, bấm "
                "\"Train mẫu từ ROI\". 2) Vẽ ROI vùng tìm (mẫu phải nằm trọn trong đó) hoặc xóa ROI để tìm cả ảnh.",
)


# --- MTF/SFR (buổi 17) ---

def _mtf_table(r: ToolResult):
    v = r.values
    rows = [["MTF50", f"{_f(v['mtf50'], '.4f')} cy/px"]]
    if v["mtf50_lpmm"] is not None:
        rows.append(["MTF50 trên cảm biến", f"{v['mtf50_lpmm']:.1f} lp/mm"])
    rows += [[f"MTF tại {v['at_freq']:g} cy/px", f"{v['mtf_f']:.4f}"],
             ["MTF tại Nyquist (0.5)", f"{v['mtf_nyquist']:.4f}"],
             ["SFR lớn nhất", f"{v['sfr_max']:.3f}"],
             ["góc nghiêng cạnh", f"{v['tilt_deg']:+.3f}°"], ["tương phản", f"{v['contrast']:.1f}"]]
    return ["đại lượng", "giá trị"], rows


def _mtf_summary(r: ToolResult) -> str:
    v = r.values
    if "mtf50" not in v:
        return ""
    return (f"MTF50 = {_f(v['mtf50'])} cy/px   ·   MTF({v['at_freq']:g}) = {v['mtf_f']:.3f}   ·   "
            f"nghiêng {v['tilt_deg']:+.2f}°")


MTF_SFR = ToolSpec(
    tool_cls=MtfSfrTool,
    roi_kinds=("rect", "rotated"),
    table=_mtf_table,
    summary=_mtf_summary,
    description="Đo độ nét từ MỘT cạnh nghiêng 3–10°. Kéo ROI ôm cạnh, mỗi bên ít nhất 15 px nền phẳng, "
                "không để góc của ô vuông lọt vào. Đồ thị dưới: đường SFR.",
)

# --- CodeReader, Ocr (buổi 24) ---

def _code_table(r: ToolResult):
    cols = ["#", "loại mã", "nội dung", "khớp mẫu", "px/ô", "tương phản", "sửa lỗi dư"]
    return cols, [[c["id"], c["format"], c["text"], "có" if c["match"] else "KHÔNG", _f(c["module_px"], ".2f"), f"{c['contrast']:.0f}",
                   "—" if c["uec"] is None else f"{c['uec'] * 100:.0f} %"] for c in r.values.get("codes", [])]


def _code_summary(r: ToolResult) -> str:
    v = r.values
    if not v.get("codes") or not v["count"]:
        return ""                             # lý do nằm ở r.message
    s = f"{short(v['text'])}   ·   {_f(v['module_px'], '.1f')} px/ô   ·   tương phản {v['contrast']:.0f}"
    if v["uec"] is not None:
        s += f"   ·   còn dư {v['uec'] * 100:.0f} % khả năng sửa lỗi"
    return s + (f"   ·   đọc được nhờ {v['how']}" if v["how"] != "thẳng" else "")


CODE_READER = ToolSpec(
    tool_cls=CodeReaderTool,
    roi_kinds=("rect", "rotated"),
    table=_code_table,
    summary=_code_summary,
    description="Đọc mã vạch 1D, QR, Data Matrix, PDF417, Aztec rồi so nội dung với mẫu chuỗi. ROI ôm cả viền trắng quanh mã; "
                "xóa ROI để tìm trên cả ảnh.",
)


def _ocr_table(r: ToolResult):
    cols = ["#", "đọc", "điểm", "dễ nhầm với", "cách biệt", "cao × rộng", "ghi chú"]
    return cols, [[c["id"] + 1, c["char"], f"{c['score']:.3f}", c["second"] or "—", f"{c['margin']:.2f}", f"{c['height']} × {c['width']}", c["why"]]
                  for c in r.values.get("chars", [])]


def _ocr_summary(r: ToolResult) -> str:
    v = r.values
    if v.get("worst_score") is None or v["n_unread"]:
        return ""                             # lý do nằm ở r.message
    return f"{v['text']}   ·   {v['count']} ký tự   ·   điểm thấp nhất {v['worst_score']:.2f}   ·   cách biệt thấp nhất {v['worst_margin']:.2f}"


OCR = ToolSpec(
    tool_cls=OcrTool,
    roi_kinds=("rect", "rotated"),
    table=_ocr_table,
    summary=_ocr_summary,
    teachable=True,
    description="Đọc một dòng chữ in bằng bộ chữ bạn dạy. 1) Vẽ ROI ôm một dòng, Run để xem mỗi chữ có đúng một khung không. "
                "2) Gõ đúng dòng chữ đó, bấm \"Dạy từ ROI\". 3) Đặt mẫu chuỗi.",
)

TOOLS: dict[str, ToolSpec] = {s.name: s for s in (CALIPER, LINE_FINDER, CIRCLE_FINDER, BLOB, HISTOGRAM,
                                                  PATTERN_MATCH, MTF_SFR, CODE_READER, OCR)}


# --- Gauge (buổi 12): chỉ chạy trong Pipeline (đo từ kết quả bước khác) nên KHÔNG nằm trong ô chọn Tool ---

def _num(v, unit="", fmt=".3f"):
    return "không giới hạn" if v is None else f"{v:{fmt}}{unit}"


def _gauge_table(r: ToolResult):
    v = r.values
    if "measured" not in v:
        return [], []
    u = v["unit"] if v["unit"] in ("", "°") else " " + v["unit"]
    usage = "—" if v["usage"] is None else f"{v['usage'] * 100:.0f} %"
    return ["đại lượng", "giá trị"], [
        ["đo được", _num(v["measured"], u)], ["danh nghĩa", _num(v["nominal"], u)],
        ["giới hạn dưới", _num(v["lower"], u)], ["giới hạn trên", _num(v["upper"], u)],
        ["sai lệch", _num(v["deviation"], u, "+.3f")], ["đã dùng dung sai", usage],
        ["kết luận", "ĐẠT" if r.passed else "KHÔNG ĐẠT"]]


def _gauge_summary(r: ToolResult) -> str:
    v = r.values
    if "measured" not in v:
        return ""
    if v["unit"] == TEXT_UNIT:
        return "hai chuỗi giống nhau" if v["measured"] == 0 else f"{v['measured']:g} {TEXT_UNIT}"
    u = v["unit"] if v["unit"] in ("", "°") else " " + v["unit"]
    lo = "−∞" if v["lower"] is None else f"{v['lower']:.3f}"
    hi = "+∞" if v["upper"] is None else f"{v['upper']:.3f}"
    return f"{v['measured']:.3f}{u}   [{lo} … {hi}]"


def mm_text(r: ToolResult, calib) -> str:
    """Dòng mm hiện thêm khi chạy lẻ một Tool (buổi 18). Phép đổi nằm ở tools/gauge.py, dùng chung với Gauge."""
    if not r.success:
        return ""
    out = []
    for field, label in (("width", "bề rộng"), ("r", "bán kính")):
        if r.values.get(field) is not None:
            out.append(f"{label} = {value_mm(r, field, calib):.4f} mm")
    if r.pose is not None and not calib.covers([(r.pose.tx, r.pose.ty)]):
        out.append("ngoài vùng tấm mẫu, số mm là ngoại suy")
    return "Đổi sang mm: " + "   ·   ".join(out) if out else ""


GAUGE = ToolSpec(tool_cls=GaugeTool, roi_kinds=(), table=_gauge_table, summary=_gauge_summary,
                 description="Đo từ kết quả các bước trước rồi so dung sai.")


# --- Dựng hình (buổi 25): cũng chỉ chạy trong Pipeline ---

def _gain_row(v) -> list[list]:
    return [["sai số nhân lên", f"{v['error_gain']:.2f} lần"]] if "error_gain" in v else []


def _line_table(r: ToolResult):
    v = r.values
    return ["đại lượng", "giá trị"], [["đi qua x", f"{v['x']:.3f}"], ["đi qua y", f"{v['y']:.3f}"], ["góc", f"{v['angle_deg']:.3f}°"]]


def _circle_table(r: ToolResult):
    v = r.values
    return ["đại lượng", "giá trị"], [["tâm x", f"{v['cx']:.3f}"], ["tâm y", f"{v['cy']:.3f}"], ["bán kính", f"{v['r']:.3f} px"], *_gain_row(v)]


def _intersect_table(r: ToolResult):
    v = r.values
    return ["đại lượng", "giá trị"], [["giao điểm x", f"{v['x']:.3f}"], ["giao điểm y", f"{v['y']:.3f}"],
                                      ["góc giữa hai đường", f"{v['angle_deg']:.3f}°"], *_gain_row(v)]


GEOMETRY: dict[str, ToolSpec] = {s.name: s for s in (
    ToolSpec(CreateLineTool, (), _line_table, lambda r: f"qua ({r['x']:.2f}, {r['y']:.2f})   ·   góc = {r['angle_deg']:.3f}°" if r.success else "",
             "Dựng đường thẳng từ điểm, đường hoặc số gõ tay."),
    ToolSpec(CreateCircleTool, (), _circle_table, lambda r: f"tâm ({r['cx']:.2f}, {r['cy']:.2f})   ·   r = {r['r']:.3f} px" if r.success else "",
             "Dựng vòng tròn từ tâm và bán kính, hoặc qua ba điểm."),
    ToolSpec(IntersectLineLineTool, (), _intersect_table,
             lambda r: f"({r['x']:.2f}, {r['y']:.2f})   ·   góc = {r['angle_deg']:.3f}°" if r.success else "", "Giao điểm và góc của hai đường."))}

# --- ImageConvert (buổi 26): đổi cả ảnh, không có ROI, sửa bằng cửa sổ riêng (convert_dialog.py) ---

def _convert_table(r: ToolResult):
    v = r.values
    names = (("mean_r", "trung bình đỏ", ""), ("mean_g", "trung bình lục", ""), ("mean_b", "trung bình lam", ""),
             ("green_mismatch", "hai nửa lục lệch", " %"), ("clipped_pct", "pixel bão hòa", " %"))
    return ["đại lượng", "giá trị"], [[text, f"{v[k]:.2f}{unit}"] for k, text, unit in names if k in v]


IMAGE_CONVERT = ToolSpec(ImageConvertTool, (), _convert_table,
                         lambda r: "" if not r.success else f"ảnh {8 if r.image.dtype == 'uint8' else 16} bit   ·   bão hòa {r['clipped_pct']:.2f} %",
                         "Đổi ảnh Bayer sang ảnh xám hoặc ngược lại.")

# Tra cách trình bày theo tên Tool cho khung Pipeline: mọi Tool + các Tool chỉ có trong Pipeline
PIPELINE_SPECS: dict[str, ToolSpec] = {**TOOLS, GAUGE.name: GAUGE, IMAGE_CONVERT.name: IMAGE_CONVERT, **GEOMETRY}
