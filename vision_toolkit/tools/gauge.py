"""GaugeTool — đo TỪ KẾT QUẢ các bước trước và so dung sai ⇒ đạt / không đạt (buổi 12).

Các tool khác nhận ẢNH, Gauge nhận KẾT QUẢ (ToolResult) nên chỉ chạy được trong Pipeline (bước GaugeStep).
VisionPro cũng tách như vậy: CogDistancePointPointTool, CogAngleLineLineTool... nhận hình học của tool khác.

Năm chế độ đo (`mode`):

    value       một số có sẵn trong kết quả một bước (`field`): "width" của Caliper, "r" của CircleFinder...
    distance    khoảng cách hai điểm:            d = |p2 − p1|
    point_line  khoảng cách vuông góc điểm–đường: d = |n · (p − q)|,  q ∈ đường, n = pháp tuyến đơn vị
    text        hai chuỗi có giống nhau không (buổi 24): số đo = số ký tự phải sửa để chuỗi này thành chuỗi kia, 0 = giống hệt
    angle       góc từ đường 1 tới đường 2 (độ), > 0 = cùng chiều kim đồng hồ trên màn hình

So dung sai:   nominal − tol_minus ≤ giá trị đo ≤ nominal + tol_plus
tol_minus / tol_plus = None: không giới hạn phía đó (vd. "bán kính ít nhất 21" = nominal 21, tol_minus 0, tol_plus None).

Vì sao không cần đổi kết quả về hệ ảnh train trước khi đo: khoảng cách và góc GIỮA HAI PHẦN CỦA CÙNG MỘT VẬT không
đổi khi vật dời + xoay (Fixture chỉ dời + xoay, scale = 1). Riêng tọa độ đơn lẻ ("cx", "cy") thì có đổi theo vật:
đừng gauge tọa độ đó, hãy đo khoảng cách tới một mốc trên vật.

Đơn vị (buổi 18): `unit` = "mm" thì đổi ĐIỂM sang mm trước, đo sau. Không nhân số px với một hệ số: camera nghiêng thì mỗi
chỗ trên ảnh có tỷ lệ riêng. Cần Pipeline có hiệu chuẩn; danh nghĩa và dung sai khi đó cũng là mm.

Nguyên tắc AN TOÀN: không có số đo (tool nguồn lỗi, Caliper không thấy cặp cạnh...) ⇒ success = False, không bao giờ ĐẠT.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.params import Param
from ..core.terminals import LINE, NUMBER, PASSED, POINT, TEXT, Terminal
from ..core.tool import Graphic, ResultTool, ToolResult

COLOR_OK = (60, 210, 100)
COLOR_NG = (255, 70, 70)
TEXT_UNIT = "ký tự khác"
EPS = 1e-9                      # 24.1 − 24 = 0.10000000000000142 trong float64: số đúng bằng giới hạn vẫn phải ĐẠT

MM_FIELDS = {"width": "mm", "r": "mm", "area": "mm²"}      # kết quả đổi được sang mm; tên khác thì từ chối

N_SOURCES = {"value": 1, "distance": 2, "point_line": 2, "angle": 2, "text": 2}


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


def text_from_result(result: ToolResult) -> str:
    """Chuỗi của CodeReader / Ocr, bỏ khoảng trắng. Không đọc được thì KHÔNG so: hai chuỗi rỗng cũng "giống nhau"."""
    text = result.values.get("text")
    if not isinstance(text, str):
        raise ValueError(f"{result.tool_name} không cho chuỗi (cần CodeReader hoặc Ocr)")
    text = "".join(text.split())
    if not text:
        raise ValueError(f"{result.tool_name} không đọc được chuỗi nào: {result.message}")
    return text


def edit_distance(a: str, b: str) -> int:
    """Levenshtein: số lần thêm, bớt, thay ký tự ít nhất để a thành b. So từng vị trí thì thiếu một ký tự đầu đã thành sai cả chuỗi."""
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        diag, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            diag, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diag + (ca != cb))
    return row[-1]


def point_from_result(result: ToolResult) -> tuple[float, float]:
    """Điểm đại diện: gốc của pose (tâm lỗ, trọng tâm blob, tâm mẫu, gốc Fixture)."""
    if result.pose is None:
        raise ValueError(f"{result.tool_name} không cho vị trí điểm (không tìm thấy, hoặc tool không định vị)")
    return result.pose.tx, result.pose.ty


def line_from_result(result: ToolResult) -> tuple[tuple[float, float], float]:
    """Đường thẳng (điểm, góc độ). Chỉ nhận LineFinder, CreateLine (buổi 25) và Fixture (trục x).

    CircleFinder / Blob cũng có pose nhưng góc = 0 chỉ là "không biết góc": dùng nó làm đường sẽ ra số vô nghĩa
    mà trông vẫn hợp lý, nên phải chặn.
    """
    if result.pose is None or result.tool_name not in ("LineFinder", "CreateLine", "Fixture"):
        raise ValueError(f"{result.tool_name} không cho đường thẳng (cần LineFinder, CreateLine hoặc Fixture)")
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
        Param("mode", "choice", "value", label="Đo gì", choices=("value", "distance", "point_line", "angle", "text"),
              tooltip="value: số của một bước · distance: điểm–điểm · point_line: điểm–đường · angle: góc 2 đường · text: so hai chuỗi, để danh nghĩa 0"),
        Param("nominal", "float", 0.0, label="Danh nghĩa", minimum=-1e6, maximum=1e6, step=0.1, decimals=3),
        Param("tol_minus", "float", 0.1, label="Dung sai −", minimum=-1, maximum=1e6, optional=True, step=0.01,
              decimals=3, none_text="Không giới hạn dưới", tooltip="Giới hạn dưới = danh nghĩa − số này (≥ 0)"),
        Param("tol_plus", "float", 0.1, label="Dung sai +", minimum=-1, maximum=1e6, optional=True, step=0.01,
              decimals=3, none_text="Không giới hạn trên", tooltip="Giới hạn trên = danh nghĩa + số này (≥ 0)"),
        Param("unit", "choice", "px", label="Đơn vị", choices=("px", "mm"),
              tooltip="mm: cần Pipeline có hiệu chuẩn (menu Hiệu chuẩn). Danh nghĩa và dung sai cũng tính theo đơn vị này.\n"
                      "Đo góc: mm = góc thật trên mặt phẳng, đã bù camera nghiêng"),
    )

    @property
    def needs_calibration(self) -> bool:
        return self.unit == "mm" and self.mode != "text"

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
        if self.unit == "mm" and field and field.split(".")[-1] not in MM_FIELDS:
            raise ValueError(f"Không đổi được {field!r} sang mm. Đổi được: {list(MM_FIELDS)}")

    # --- đầu nối trên cây tool (buổi 20) ---
    def source_terminals(self, field: str | None) -> tuple[Terminal, ...]:
        return {"value": (Terminal("src0", NUMBER, "Giá trị đo"),),
                "distance": (Terminal("src0", POINT, "Điểm 1"), Terminal("src1", POINT, "Điểm 2")),
                "point_line": (Terminal("src0", POINT, "Điểm"), Terminal("src1", LINE, "Đường thẳng")),
                "angle": (Terminal("src0", LINE, "Đường 1"), Terminal("src1", LINE, "Đường 2")),
                "text": (Terminal("src0", TEXT, "Chuỗi 1"), Terminal("src1", TEXT, "Chuỗi 2"))}[self.mode]

    def outputs(self, field: str | None = None) -> tuple[Terminal, ...]:
        u = self.unit_for(field)
        return (Terminal("measured", NUMBER, unit=u, tip="Số đo được"),
                Terminal("deviation", NUMBER, unit=u, tip="Số đo trừ danh nghĩa"), PASSED)

    def limits(self) -> tuple[float | None, float | None]:
        return (None if self.tol_minus is None else self.nominal - self.tol_minus,
                None if self.tol_plus is None else self.nominal + self.tol_plus)

    def unit_for(self, field: str | None) -> str:
        """Đơn vị của số đo, biết trước khi chạy (đầu bảng tổng hợp cần cả khi không ảnh nào đo được)."""
        if self.mode == "angle":
            return "°"
        if self.mode == "text":
            return TEXT_UNIT
        if self.mode == "value" and not field:        # chưa nối dây thì chưa biết đo cái gì
            return ""
        if self.unit == "mm":
            return MM_FIELDS[field.split(".")[-1]] if self.mode == "value" else "mm"
        return _unit_of(field) if self.mode == "value" else "px"

    def judge(self, x: float) -> bool:
        lo, hi = self.limits()
        return (lo is None or x >= lo - EPS) and (hi is None or x <= hi + EPS)

    # --- đo ---------------------------------------------------------------------------------------
    def _process_results(self, results: list[ToolResult], field: str | None, calib=None) -> ToolResult:
        self.check_sources(len(results), field)
        if not self.needs_calibration:
            calib = None
        elif calib is None:
            raise ValueError("Đo bằng mm nhưng Pipeline chưa có hiệu chuẩn (menu Hiệu chuẩn)")
        unit, line = results[0].code_units.get(field, self.unit_for(field)), []       # line: đoạn kích thước vẽ trên ảnh
        if self.mode == "value":
            x = value_from_result(results[0], field) if calib is None else value_mm(results[0], field, calib)
            anchor = _anchor(results[0])
            line = [anchor] if anchor else []
        elif self.mode == "distance":
            p1, p2 = (point_from_result(r) if calib is None else point_mm_ready(r, calib) for r in results)
            x = math.hypot(p2[0] - p1[0], p2[1] - p1[1]) if calib is None else calib.distance(p1, p2)
            line = [p1, p2]
        elif self.mode == "point_line":
            p = point_from_result(results[0]) if calib is None else point_mm_ready(results[0], calib)
            q, a = line_from_result(results[1])
            if calib is None:
                foot = point_line_foot(p, q, a)
                x = math.hypot(p[0] - foot[0], p[1] - foot[1])
            else:                                  # chân đường vuông góc phải tìm trong hệ mm: vuông góc trên ảnh ≠ vuông góc thật
                pm, (qm, am) = calib.to_mm(p)[0], line_mm(q, a, calib)
                fm = point_line_foot(pm, qm, am)
                x = math.hypot(pm[0] - fm[0], pm[1] - fm[1])
                foot = tuple(float(v) for v in calib.to_px(fm)[0])
            line = [p, foot]
        elif self.mode == "text":
            a, b = (text_from_result(r) for r in results)
            x = float(edit_distance(a, b))
            line = [anchor] if (anchor := _anchor(results[1])) else []
        else:
            (q1, a1), (q2, a2) = (line_from_result(r) for r in results)
            shown = line_angle_near(a1, a2, self.nominal)
            x = shown if calib is None else line_angle_near(line_mm(q1, a1, calib)[1], line_mm(q2, a2, calib)[1], self.nominal)
            # hai đoạn ngắn cùng gốc theo hướng hai đường: nhìn thấy độ mở của góc
            line = [_along(q1, a1, 90), q1, _along(q1, a1 + shown, 90)]

        lo, hi = self.limits()
        ok = self.judge(x)
        dev = x - self.nominal
        tol = self.tol_plus if dev >= 0 else self.tol_minus
        usage = None if tol is None else (abs(dev) / tol if tol > 0 else (0.0 if abs(dev) <= EPS else None))
        msg = ""
        if not ok:
            over, side, lim = (x - hi, "trên", hi) if hi is not None and x > hi else (lo - x, "dưới", lo)
            msg = f"{a!r} khác {b!r}" if self.mode == "text" else f"vượt giới hạn {side} {lim:.3f} một lượng {_with_unit(over, unit)}"
        if calib is not None and line and not calib.covers(line):
            msg = f"{msg} · " * bool(msg) + "CHÚ Ý: ngoài vùng tấm mẫu, số mm là ngoại suy"
        color = COLOR_OK if ok else COLOR_NG
        graphics = []
        text = _with_unit(x, unit)
        if self.mode == "text":
            text = "hai chuỗi giống nhau" if x == 0 else f"{x:g} {TEXT_UNIT}"
        note = "" if ok else f"KHÔNG ĐẠT · {limits_text(lo, hi)}"
        if self.mode == "value":
            if line and (not ok or calib is not None):     # px + ĐẠT thì không vẽ: tool nguồn đã ghi số đó trên ảnh rồi
                graphics = [Graphic("cross", line, color, label=text, note=note, ok=ok)]
        elif self.mode == "text":
            if line:
                graphics = [Graphic("cross", line, color, label=text, note="" if ok else f"KHÔNG ĐẠT · {msg}", ok=ok)]
        else:
            at = line[0] if self.mode == "angle" else tuple((c0 + c1) / 2 for c0, c1 in zip(*line))
            graphics = [Graphic("polyline", line, color), Graphic("cross", [at], color, label=text, note=note, ok=ok)]
        return ToolResult(self.name, passed=ok, message=msg, graphics=graphics, values={
            "measured": x, "unit": unit, "nominal": self.nominal, "lower": lo, "upper": hi,
            "deviation": dev, "usage": usage})


def line_mm(q, angle_deg: float, calib) -> tuple[tuple[float, float], float]:
    """Đường thẳng trên ảnh → đường thẳng trên mặt phẳng (mm). Đổi hai điểm cách nhau 100 px: homography giữ đường thẳng nên đủ."""
    a, b = calib.to_mm([_along(q, angle_deg, -50), _along(q, angle_deg, 50)])
    m = calib.to_mm(q)[0]
    return (float(m[0]), float(m[1])), math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def point_mm_ready(result: ToolResult, calib) -> tuple[float, float]:
    """Điểm (px) sẵn sàng đổi sang mm. Riêng tâm vòng tròn của CircleFinder phải bù trước: camera nghiêng thì vòng tròn thành elip
    và tâm elip không phải ảnh của tâm thật (lỗ Ø12 mm, nghiêng 10°: lệch 0.09 px, khoảng 0.015 mm)."""
    p = point_from_result(result)
    r = result.values.get("r") if result.tool_name == "CircleFinder" else None
    return calib.circle_center(*p, r) if r else p


def value_mm(result: ToolResult, field: str, calib) -> float:
    """Một kết quả của tool nguồn, đổi sang mm.

    width (Caliper)   khoảng cách mm giữa hai cạnh đã đo
    r, area           nhân với tỷ lệ TẠI TÂM vật. Vòng tròn chụp nghiêng thành elip; √(diện tích) co theo đúng tỷ lệ √|det J|
    """
    x = value_from_result(result, field)
    last = field.split(".")[-1]
    if last == "width":
        e = result.values.get("edges") or []
        if len(e) != 2:
            raise ValueError(f"{result.tool_name}: cần đúng hai cạnh để đổi bề rộng sang mm")
        return calib.distance((e[0]["x"], e[0]["y"]), (e[1]["x"], e[1]["y"]))
    owner = result.values                              # "blobs.2.area": tâm phải là tâm của đúng blob số 2
    for key in field.split(".")[:-1]:
        owner = owner[int(key)] if isinstance(owner, (list, tuple)) else owner[key]
    c = (owner["cx"], owner["cy"]) if "cx" in owner else point_from_result(result)
    s = calib.scale_at(*c)
    return x * s * s if last == "area" else x * s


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
