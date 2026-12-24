"""GaugeTool — đo TỪ KẾT QUẢ các bước trước và so dung sai ⇒ đạt / không đạt (buổi 12).

Các tool khác nhận ẢNH, Gauge nhận KẾT QUẢ (ToolResult) nên chỉ chạy được trong Pipeline (bước GaugeStep).
VisionPro cũng tách như vậy: CogDistancePointPointTool, CogAngleLineLineTool... nhận hình học của tool khác.

Bốn chế độ đo (`mode`):

    value       một số có sẵn trong kết quả một bước (`field`): "width" của Caliper, "r" của CircleFinder...
    distance    khoảng cách hai điểm:            d = |p2 − p1|
    point_line  khoảng cách vuông góc điểm–đường: d = |n · (p − q)|,  q ∈ đường, n = pháp tuyến đơn vị
    angle       góc từ đường 1 tới đường 2 (độ), > 0 = cùng chiều kim đồng hồ trên màn hình

So dung sai:   nominal − tol_minus ≤ giá trị đo ≤ nominal + tol_plus
tol_minus / tol_plus = None: không giới hạn phía đó (vd. "bán kính ít nhất 21" = nominal 21, tol_minus 0, tol_plus None).

Vì sao không cần đổi kết quả về hệ ảnh train trước khi đo: khoảng cách và góc GIỮA HAI PHẦN CỦA CÙNG MỘT VẬT không
đổi khi vật dời + xoay (Fixture chỉ dời + xoay, scale = 1). Riêng tọa độ đơn lẻ ("cx", "cy") thì có đổi theo vật:
đừng gauge tọa độ đó, hãy đo khoảng cách tới một mốc trên vật.

Nguyên tắc AN TOÀN: không có số đo (tool nguồn lỗi, Caliper không thấy cặp cạnh...) ⇒ success = False, không bao giờ ĐẠT.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.params import Param
from ..core.tool import Graphic, ResultTool, ToolResult

COLOR_OK = (60, 210, 100)
COLOR_NG = (255, 70, 70)
EPS = 1e-9                      # 24.1 − 24 = 0.10000000000000142 trong float64: số đúng bằng giới hạn vẫn phải ĐẠT

N_SOURCES = {"value": 1, "distance": 2, "point_line": 2, "angle": 2}


def value_from_result(result: ToolResult, field: str) -> float:
    """Lấy một số từ result.values. `field` đi vào trong được bằng dấu chấm: "blobs.0.area"."""
    obj = result.values
    for key in field.split("."):
        try:
            obj = obj[int(key)] if isinstance(obj, (list, tuple)) else obj[key]
        except (KeyError, IndexError, ValueError, TypeError):
            have = [k for k, v in result.values.items() if isinstance(v, (int, float, np.number))]
            raise ValueError(f"{result.tool_name} không có kết quả {field!r}. Các số có sẵn: {have}") from None
    if obj is None:
        raise ValueError(f"{result.tool_name} không đo được {field!r}")
    if isinstance(obj, bool) or not isinstance(obj, (int, float, np.number)) or not math.isfinite(obj):
        raise ValueError(f"{field!r} của {result.tool_name} không phải một số hữu hạn")
    return float(obj)


def point_from_result(result: ToolResult) -> tuple[float, float]:
    """Điểm đại diện: gốc của pose (tâm lỗ, trọng tâm blob, tâm mẫu, gốc Fixture)."""
    if result.pose is None:
        raise ValueError(f"{result.tool_name} không cho vị trí điểm (không tìm thấy, hoặc tool không định vị)")
    return result.pose.tx, result.pose.ty


def line_from_result(result: ToolResult) -> tuple[tuple[float, float], float]:
    """Đường thẳng (điểm, góc độ). Chỉ nhận LineFinder và Fixture (trục x).

    CircleFinder / Blob cũng có pose nhưng góc = 0 chỉ là "không biết góc": dùng nó làm đường sẽ ra số vô nghĩa
    mà trông vẫn hợp lý, nên phải chặn.
    """
    if result.pose is None or result.tool_name not in ("LineFinder", "Fixture"):
        raise ValueError(f"{result.tool_name} không cho đường thẳng (cần LineFinder hoặc Fixture)")
    return (result.pose.tx, result.pose.ty), result.pose.angle_deg


def point_line_foot(p, q, angle_deg: float) -> tuple[float, float]:
    """Chân đường vuông góc hạ từ p xuống đường qua q có góc angle_deg."""
    a = math.radians(angle_deg)
    dx, dy = math.cos(a), math.sin(a)
    t = (p[0] - q[0]) * dx + (p[1] - q[1]) * dy          # hình chiếu của (p − q) lên hướng đường
    return q[0] + t * dx, q[1] + t * dy


def line_angle_near(a1: float, a2: float, nominal: float) -> float:
    """Góc từ đường 1 tới đường 2, chọn trong họ (a2 − a1) + k·180° giá trị GẦN nominal nhất.

    Đường thẳng không có đầu: 89.99° và −90.01° là cùng một đường. Nếu lấy thẳng a2 − a1 thì hai cạnh vuông góc lúc
    ra +90, lúc ra −90 (bài học góc nhảy buổi 5). Lấy trị gần nominal ⇒ sai lệch luôn nằm trong [−90°, 90°).
    """
    return nominal + (a2 - a1 - nominal + 90.0) % 180.0 - 90.0


class GaugeTool(ResultTool):
    """values: measured, unit, nominal, lower, upper (None = không giới hạn), deviation (đo − nominal),
    usage (|sai lệch| / dung sai phía đó: 0 = đúng danh nghĩa, 1 = chạm giới hạn; None nếu phía đó không giới hạn)."""
    name = "Gauge"
    PARAMS = (
        Param("mode", "choice", "value", label="Đo gì", choices=("value", "distance", "point_line", "angle"),
              tooltip="value: số của một bước · distance: điểm–điểm · point_line: điểm–đường · angle: góc 2 đường"),
        Param("nominal", "float", 0.0, label="Danh nghĩa", minimum=-1e6, maximum=1e6, step=0.1, decimals=3),
        Param("tol_minus", "float", 0.1, label="Dung sai −", minimum=-1, maximum=1e6, optional=True, step=0.01,
              decimals=3, none_text="Không giới hạn dưới", tooltip="Giới hạn dưới = danh nghĩa − số này (≥ 0)"),
        Param("tol_plus", "float", 0.1, label="Dung sai +", minimum=-1, maximum=1e6, optional=True, step=0.01,
              decimals=3, none_text="Không giới hạn trên", tooltip="Giới hạn trên = danh nghĩa + số này (≥ 0)"),
    )

    def _configure(self):
        for n in ("tol_minus", "tol_plus"):
            v = getattr(self, n)
            if v is not None and v < 0:
                raise ValueError(f"{n} phải ≥ 0 (hoặc None = không giới hạn), nhận được {v:g}")
        if self.tol_minus is None and self.tol_plus is None:
            raise ValueError("Phải có ít nhất một giới hạn (tol_minus hoặc tol_plus), nếu không mọi số đều ĐẠT")

    def check_sources(self, n: int, field: str | None) -> None:
        need = N_SOURCES[self.mode]
        if n != need:
            raise ValueError(f"Gauge mode {self.mode!r} cần {need} nguồn, nhận {n}")
        if (self.mode == "value") != bool(field):
            raise ValueError("mode 'value' cần `field` (tên kết quả, vd. 'width')" if self.mode == "value"
                             else f"mode {self.mode!r} không dùng `field`")

    def limits(self) -> tuple[float | None, float | None]:
        return (None if self.tol_minus is None else self.nominal - self.tol_minus,
                None if self.tol_plus is None else self.nominal + self.tol_plus)

    def unit_for(self, field: str | None) -> str:
        """Đơn vị của số đo, biết trước khi chạy (đầu bảng tổng hợp cần cả khi không ảnh nào đo được)."""
        return _unit_of(field) if self.mode == "value" else "°" if self.mode == "angle" else "px"

    def judge(self, x: float) -> bool:
        lo, hi = self.limits()
        return (lo is None or x >= lo - EPS) and (hi is None or x <= hi + EPS)

    # --- đo ---------------------------------------------------------------------------------------
    def _process_results(self, results: list[ToolResult], field: str | None) -> ToolResult:
        self.check_sources(len(results), field)
        unit, line = self.unit_for(field), []       # line: đoạn kích thước vẽ trên ảnh
        if self.mode == "value":
            x = value_from_result(results[0], field)
            anchor = _anchor(results[0])
            line = [anchor] if anchor else []
        elif self.mode == "distance":
            p1, p2 = (point_from_result(r) for r in results)
            x = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            line = [p1, p2]
        elif self.mode == "point_line":
            p = point_from_result(results[0])
            foot = point_line_foot(p, *line_from_result(results[1]))
            x = math.hypot(p[0] - foot[0], p[1] - foot[1])
            line = [p, foot]
        else:
            (q1, a1), (q2, a2) = (line_from_result(r) for r in results)
            x = line_angle_near(a1, a2, self.nominal)
            # hai đoạn ngắn cùng gốc theo hướng hai đường: nhìn thấy độ mở của góc
            line = [_along(q1, a1, 90), q1, _along(q1, a1 + x, 90)]

        lo, hi = self.limits()
        ok = self.judge(x)
        dev = x - self.nominal
        tol = self.tol_plus if dev >= 0 else self.tol_minus
        usage = None if tol is None else (abs(dev) / tol if tol > 0 else (0.0 if abs(dev) <= EPS else None))
        msg = ""
        if not ok:
            over, side, lim = (x - hi, "trên", hi) if hi is not None and x > hi else (lo - x, "dưới", lo)
            msg = f"vượt giới hạn {side} {lim:.3f} một lượng {_with_unit(over, unit)}"
        color = COLOR_OK if ok else COLOR_NG
        graphics = []
        text = _with_unit(x, unit)
        note = "" if ok else f"KHÔNG ĐẠT · {limits_text(lo, hi)}"
        if self.mode == "value":
            if not ok and line:                    # ĐẠT thì không vẽ: tool nguồn đã ghi số đó trên ảnh rồi
                graphics = [Graphic("cross", line, color, label=text, note=note, ok=ok)]
        else:
            at = line[0] if self.mode == "angle" else tuple((c0 + c1) / 2 for c0, c1 in zip(*line))
            graphics = [Graphic("polyline", line, color), Graphic("cross", [at], color, label=text, note=note, ok=ok)]
        return ToolResult(self.name, passed=ok, message=msg, graphics=graphics, values={
            "measured": x, "unit": unit, "nominal": self.nominal, "lower": lo, "upper": hi,
            "deviation": dev, "usage": usage})


def limits_text(lo: float | None, hi: float | None) -> str:
    """Giới hạn viết gọn để đặt cạnh số đo trên ảnh."""
    if lo is None:
        return f"tối đa {hi:.3f}"
    return f"tối thiểu {lo:.3f}" if hi is None else f"giới hạn {lo:.3f} … {hi:.3f}"


def _along(p, angle_deg: float, length: float) -> tuple[float, float]:
    a = math.radians(angle_deg)
    return p[0] + length * math.cos(a), p[1] + length * math.sin(a)


def _with_unit(x: float, unit: str) -> str:
    x = 0.0 if abs(x) < 0.0005 else x              # tránh hiện "-0.000"
    return f"{x:.3f}{unit}" if unit in ("", "°") else f"{x:.3f} {unit}"


def _unit_of(field: str) -> str:
    """Đơn vị để HIỂN THỊ, đoán theo tên kết quả. Tên lạ ⇒ không ghi đơn vị (thà thiếu còn hơn ghi sai)."""
    last = field.split(".")[-1]
    if last in ("angle_deg", "angle", "arc_deg", "dangle_deg"):
        return "°"
    if last == "area":
        return "px²"
    if last == "mtf50":
        return "cy/px"
    if last == "mtf50_lpmm":
        return "lp/mm"
    return "px" if last in ("width", "r", "rms", "max_residual", "major", "minor", "perimeter", "dx", "dy") else ""


def _anchor(r: ToolResult) -> tuple[float, float] | None:
    """Chỗ ghi số đo trên ảnh: tâm vật, hoặc giữa hai cạnh của Caliper."""
    if r.pose is not None:
        return r.pose.tx, r.pose.ty
    e = r.values.get("edges")
    if e:
        return sum(p["x"] for p in e) / len(e), sum(p["y"] for p in e) / len(e)
    return r.points[0] if r.points else None      # MTF: giữa đoạn cạnh đã đo
