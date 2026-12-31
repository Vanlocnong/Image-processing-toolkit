"""Dựng hình học TỪ KẾT QUẢ các bước trước (buổi 25): CreateLine, CreateCircle, IntersectLineLine.

Tương ứng CogCreateLineTool, CogCreateCircleTool, CogIntersectLineLineTool của VisionPro (nhóm Geometry). Ba tool này không nhìn ảnh:
chúng nhận điểm và đường mà tool khác đã đo, rồi tính ra hình mới để bước sau dùng tiếp. Nhờ vậy đo được những thứ KHÔNG CÓ trên
ảnh: góc nhọn của một tấm đã bo tròn, đường nối hai lỗ, tâm của tấm.

    CreateLine          points       qua hai điểm                              hướng đi từ điểm 1 tới điểm 2
                        point_line   qua một điểm, góc tính từ một đường       0° = song song, 90° = vuông góc
                        point_angle  qua một điểm, góc so với ngang của ảnh    vật xoay thì đường KHÔNG xoay theo
                        numbers      gõ x, y, góc                              tọa độ trên ảnh train, dời theo Fixture
    CreateCircle        center       tâm là một điểm, bán kính gõ vào hoặc nối dây
                        points       đi qua ba điểm
                        numbers      gõ tâm và bán kính                        tọa độ trên ảnh train, dời theo Fixture
    IntersectLineLine   giao điểm và góc của hai đường

Sai số nhân lên (error_gain). Hình dựng không thể chính xác hơn các số đo đầu vào, và cách dựng có thể làm sai số TO ra. error_gain cho
biết: mỗi điểm / đường đầu vào lệch cỡ 1 px thì vị trí dựng được lệch cỡ bao nhiêu px.
    Giao điểm: hai đường gặp nhau ở góc θ ⇒ √2 / sin θ. Vuông góc là tốt nhất (1.4), còn 5° là 16.
    Ba điểm: dồn về một cung ngắn thì tâm trượt dọc trục đối xứng của cung (cùng lý do CircleFinder cần cung dài).

Nguyên tắc AN TOÀN: hai đường gần song song, ba điểm gần thẳng hàng, hai điểm trùng nhau ⇒ LỖI. Phép tính vẫn ra một con số ở những chỗ
đó, nhưng con số ấy chủ yếu là nhiễu.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.params import Param
from ..core.terminals import LINE, NUMBER, POINT, Terminal
from ..core.tool import GeometryTool, Graphic, ToolResult
from ..core.transform import Transform2D
from .gauge import line_from_result, point_from_result

COLOR_BUILT = (200, 130, 255)       # tím: hình DỰNG ra, khác màu mọi hình ĐO được trên ảnh
MIN_DISTANCE = 1.0                  # px, cùng mức với pose_from_points của Fixture
MAX_GAIN = 20.0                     # ba điểm khuếch đại sai số hơn mức này thì coi như thẳng hàng

GAIN_OUT = Terminal("error_gain", NUMBER, tip="Đầu vào lệch cỡ 1 px thì vị trí này lệch cỡ bao nhiêu px. Càng nhỏ càng tốt")


# --- toán ----------------------------------------------------------------------------------------
def wrap180(a: float) -> float:
    """Về (−180, 180]."""
    return -((-a + 180.0) % 360.0 - 180.0)


def line_through(p1, p2) -> float:
    """Góc (độ) của đường đi từ p1 tới p2."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    if math.hypot(dx, dy) < MIN_DISTANCE:
        raise ValueError(f"Hai điểm trùng nhau (cách {math.hypot(dx, dy):.2f} px): không xác định được hướng của đường")
    return math.degrees(math.atan2(dy, dx))


def intersect(q1, a1: float, q2, a2: float) -> tuple[tuple[float, float], float]:
    """(giao điểm, góc θ từ đường 1 tới đường 2 trong [0°, 180°)).

    Đường 1: q1 + t·d1. Giao điểm nằm trên đường 2 khi (q1 + t·d1 − q2) × d2 = 0 ⇒ t = (q2 − q1) × d2 / (d1 × d2), và d1 × d2 = sin θ.
    θ lấy theo 180° vì đường thẳng không có đầu."""
    r1, r2 = math.radians(a1), math.radians(a2)
    d1, d2 = (math.cos(r1), math.sin(r1)), (math.cos(r2), math.sin(r2))
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-12:
        raise ValueError("Hai đường song song, không có giao điểm")
    t = ((q2[0] - q1[0]) * d2[1] - (q2[1] - q1[1]) * d2[0]) / cross
    return (q1[0] + t * d1[0], q1[1] + t * d1[1]), (a2 - a1) % 180.0


def circle_through(points) -> tuple[float, float, float, float]:
    """(cx, cy, r, error_gain) của đường tròn qua ba điểm.

    Trừ phương trình (x − cx)² + (y − cy)² = r² của điểm 1 cho hai điểm kia thì r² và c² mất đi, còn hệ hai phương trình bậc nhất theo tâm.
    error_gain: u_i là hướng từ tâm tới điểm i. Điểm i lệch e_i theo phương bán kính ⇒ u_i·δc + δr = e_i. Ba điểm ⇒ hệ 3×3 A·(δc, δr) = e,
    e độc lập cỡ 1 px ⇒ độ lệch của tâm = căn tổng bình phương hai hàng đầu của A⁻¹."""
    p = np.asarray(points, float)
    d = p[1:] - p[0]                                    # gốc đặt tại điểm 1: số nhỏ, đỡ mất chữ số khi trừ hai bình phương lớn
    if min(np.hypot(*d[0]), np.hypot(*d[1]), np.hypot(*(d[1] - d[0]))) < MIN_DISTANCE:
        raise ValueError("Có hai điểm trùng nhau: cần ba điểm khác nhau để dựng đường tròn")
    det = 2.0 * (d[0, 0] * d[1, 1] - d[0, 1] * d[1, 0])
    s = (d ** 2).sum(axis=1)
    if abs(det) > 1e-9 * s.max():
        c = np.array([d[1, 1] * s[0] - d[0, 1] * s[1], d[0, 0] * s[1] - d[1, 0] * s[0]]) / det
        r = float(np.hypot(*c))
        u = np.array([-c, d[0] - c, d[1] - c]) / r
        try:
            gain = float(np.sqrt((np.linalg.inv(np.column_stack([u, np.ones(3)]))[:2] ** 2).sum()))
        except np.linalg.LinAlgError:
            gain = math.inf
        if gain <= MAX_GAIN:
            return float(p[0, 0] + c[0]), float(p[0, 1] + c[1]), r, gain
    raise ValueError("Ba điểm gần như thẳng hàng hoặc quá gần nhau so với vòng tròn: tâm dựng được sẽ sai hơn "
                     f"{MAX_GAIN:g} lần sai số của điểm. Chọn ba điểm trải đều quanh vòng tròn")


def clip_to_image(p, angle_deg: float, size: tuple[int, int]) -> list[tuple[float, float]]:
    """Phần của đường thẳng (dài vô hạn) nằm trong ảnh, để vẽ. Rỗng nếu đường không đi qua ảnh."""
    a = math.radians(angle_deg)
    lo, hi = -math.inf, math.inf
    for c, d, n in ((p[0], math.cos(a), size[0]), (p[1], math.sin(a), size[1])):
        if abs(d) < 1e-12:
            if not -0.5 <= c <= n - 0.5:
                return []
            continue
        t = sorted(((-0.5 - c) / d, (n - 0.5 - c) / d))
        lo, hi = max(lo, t[0]), min(hi, t[1])
    return [(p[0] + t * math.cos(a), p[1] + t * math.sin(a)) for t in (lo, hi)] if lo < hi else []


def _inside(p, size) -> bool:
    return -0.5 <= p[0] <= size[0] - 0.5 and -0.5 <= p[1] <= size[1] - 0.5


# --- tool ----------------------------------------------------------------------------------------
class _ModeTool(GeometryTool):
    """Tool có nhiều cách dựng. USED: cách dựng → những tham số có tác dụng."""
    USED: dict[str, tuple[str, ...]] = {}
    FRAME_PARAMS: tuple[str, ...] = ()          # tham số là tọa độ / góc trên ảnh train khi mode = "numbers"

    @property
    def placed(self) -> bool:
        return self.mode == "numbers"

    def used_params(self) -> tuple[str, ...]:
        return self.USED[self.mode]

    def why_not_linkable(self, name: str) -> str:
        label = self.param(name).label
        if name not in self.USED[self.mode]:
            return f"{label!r} không có tác dụng với cách dựng đang chọn"
        if self.placed and name in self.FRAME_PARAMS:
            # số đo là tọa độ trên ảnh ĐANG CHẠY; cho vào ô này thì nó còn bị Fixture dời thêm một lần nữa
            return f"{label!r} là số trên ảnh train, không nhận số đo của ảnh đang chạy. Chọn cách dựng qua một điểm rồi nối dây điểm đó"
        return ""


class CreateLineTool(_ModeTool):
    """values: x, y (điểm mà đường đi qua), angle_deg ∈ (−180°, 180°]."""
    name = "CreateLine"
    USED = {"points": (), "point_line": ("angle_deg",), "point_angle": ("angle_deg",), "numbers": ("x", "y", "angle_deg")}
    FRAME_PARAMS = ("x", "y", "angle_deg")
    PARAMS = (
        Param("mode", "choice", "points", label="Cách dựng", choices=tuple(USED)),
        Param("x", "float", 0.0, label="x (px)", minimum=-1e5, maximum=1e5, decimals=3, tooltip="Một điểm trên đường, tọa độ trên ảnh train"),
        Param("y", "float", 0.0, label="y (px)", minimum=-1e5, maximum=1e5, decimals=3, tooltip="Một điểm trên đường, tọa độ trên ảnh train"),
        Param("angle_deg", "float", 0.0, label="Góc (°)", minimum=-360, maximum=360, decimals=3,
              tooltip="> 0 = cùng chiều kim đồng hồ trên màn hình"),
    )
    OUTPUTS = (Terminal("pose", LINE, "Đường thẳng", tip="Đường vừa dựng: một điểm và góc"),
               Terminal("angle_deg", NUMBER, unit="°", tip="Góc của đường so với trục x của ảnh"))

    def source_terminals(self, field=None):
        return {"points": (Terminal("src0", POINT, "Điểm 1"), Terminal("src1", POINT, "Điểm 2", tip="Hướng của đường đi từ điểm 1 tới điểm này")),
                "point_line": (Terminal("src0", POINT, "Đi qua điểm"), Terminal("src1", LINE, "Góc tính từ đường")),
                "point_angle": (Terminal("src0", POINT, "Đi qua điểm"),),
                "numbers": ()}[self.mode]

    @property
    def shared_source_ok(self) -> bool:
        return self.mode == "point_line"         # vd. gốc và trục x của cùng một Fixture, 90° ⇒ trục y

    def _build(self, results, T, size):
        if self.mode == "numbers":
            x, y = (float(v) for v in T.apply(self.x, self.y))
            p, a = (x, y), self.angle_deg + T.angle_deg
        else:
            p, a = point_from_result(results[0]), self.angle_deg
            if self.mode == "points":
                a = line_through(p, point_from_result(results[1]))
            elif self.mode == "point_line":
                a += line_from_result(results[1])[1]
        a = wrap180(a)
        shown = clip_to_image(p, a, size)
        label, graphics = f"{a:.3f}°", []
        if shown:
            graphics.append(Graphic("polyline", shown, COLOR_BUILT, label="" if _inside(p, size) else label))
        if _inside(p, size):
            graphics.append(Graphic("cross", [p], COLOR_BUILT, label=label))
        return ToolResult(self.name, values={"x": p[0], "y": p[1], "angle_deg": a}, points=[p], pose=Transform2D(p[0], p[1], a), graphics=graphics,
                          message="" if shown else "đường không đi qua ảnh")


class CreateCircleTool(_ModeTool):
    """values: cx, cy, r; error_gain khi dựng qua ba điểm."""
    name = "CreateCircle"
    USED = {"center": ("radius",), "points": (), "numbers": ("cx", "cy", "radius")}
    FRAME_PARAMS = ("cx", "cy")
    PARAMS = (
        Param("mode", "choice", "center", label="Cách dựng", choices=tuple(USED)),
        Param("cx", "float", 0.0, label="Tâm x (px)", minimum=-1e5, maximum=1e5, decimals=3, tooltip="Tọa độ trên ảnh train"),
        Param("cy", "float", 0.0, label="Tâm y (px)", minimum=-1e5, maximum=1e5, decimals=3, tooltip="Tọa độ trên ảnh train"),
        Param("radius", "float", 20.0, label="Bán kính (px)", minimum=0.001, maximum=1e5, decimals=3,
              tooltip="Gõ số, hoặc kéo một số đo vào (vd. bán kính của một lỗ khác)"),
    )

    def outputs(self, field=None):
        return (Terminal("pose", POINT, "Tâm"), Terminal("r", NUMBER, "Bán kính", unit="px")) + ((GAIN_OUT,) if self.mode == "points" else ())

    def source_terminals(self, field=None):
        return {"center": (Terminal("src0", POINT, "Tâm"),),
                "points": tuple(Terminal(f"src{i}", POINT, f"Điểm {i + 1}") for i in range(3)),
                "numbers": ()}[self.mode]

    def _build(self, results, T, size):
        values, marks = {}, []
        if self.mode == "points":
            marks = [point_from_result(r) for r in results]
            cx, cy, r, values["error_gain"] = circle_through(marks)
        else:
            cx, cy = (float(v) for v in T.apply(self.cx, self.cy)) if self.placed else point_from_result(results[0])
            r = self.radius
        t = np.linspace(0, 2 * np.pi, 121)
        ring = [(float(cx + r * np.cos(a)), float(cy + r * np.sin(a))) for a in t]
        label, inside = f"r = {r:.3f} px", _inside((cx, cy), size)
        graphics = [Graphic("polyline", ring, COLOR_BUILT, label="" if inside else label)]
        if marks:
            graphics.append(Graphic("cross", marks, COLOR_BUILT))
        if inside:
            graphics.append(Graphic("cross", [(cx, cy)], COLOR_BUILT, label=label))
        return ToolResult(self.name, values={"cx": cx, "cy": cy, "r": r, **values}, points=[(cx, cy)], pose=Transform2D(cx, cy), graphics=graphics)


class IntersectLineLineTool(GeometryTool):
    """values: x, y, angle_deg = góc từ đường 1 tới đường 2 trong [0°, 180°), error_gain.

    VisionPro trả Intersects = False khi hai đường song song; ở đây bước báo LỖI, nên mọi bước dùng giao điểm cũng bị bỏ qua.
    Giao điểm chỉ là một ĐIỂM, không kèm góc: LineFinder cho góc trong (−90°, 90°], cạnh gần thẳng đứng thì góc nhảy 180° giữa hai ảnh.
    Fixture lấy góc từ đó sẽ lật cả job. Muốn Fixture có góc thì dùng hai điểm."""
    name = "IntersectLineLine"
    PARAMS = (Param("min_angle", "float", 5.0, label="Góc nhỏ nhất (°)", minimum=0.1, maximum=89, step=1, decimals=1,
                    tooltip="Hai đường gặp nhau ở góc nhỏ hơn mức này thì báo LỖI: gần song song thì sai số của giao điểm phóng to"),)
    OUTPUTS = (Terminal("pose", POINT, "Giao điểm"),
               Terminal("angle_deg", NUMBER, "Góc", unit="°", tip="Góc từ đường 1 tới đường 2, cùng chiều kim đồng hồ, từ 0° tới 180°"), GAIN_OUT)

    def used_params(self):
        return ("min_angle",)

    def source_terminals(self, field=None):
        return Terminal("src0", LINE, "Đường 1"), Terminal("src1", LINE, "Đường 2")

    def _build(self, results, T, size):
        (q1, a1), (q2, a2) = (line_from_result(r) for r in results)
        theta = (a2 - a1) % 180.0
        sharp = min(theta, 180.0 - theta)
        if sharp < self.min_angle:
            raise ValueError(f"Hai đường gần song song (gặp nhau ở {sharp:.2f}°, cần ít nhất {self.min_angle:g}°): giao điểm không đáng tin")
        p, theta = intersect(q1, a1, q2, a2)
        gain = math.sqrt(2) / math.sin(math.radians(theta))
        inside = _inside(p, size)
        graphics = [Graphic("polyline", [q1, p], COLOR_BUILT), Graphic("polyline", [q2, p], COLOR_BUILT),
                    Graphic("cross", [p], COLOR_BUILT, label=f"({p[0]:.2f}, {p[1]:.2f})\ngóc {theta:.2f}°")]
        return ToolResult(self.name, values={"x": p[0], "y": p[1], "angle_deg": theta, "error_gain": gain}, points=[p],
                          pose=Transform2D(*p), graphics=graphics, message="" if inside else "giao điểm nằm ngoài ảnh")
