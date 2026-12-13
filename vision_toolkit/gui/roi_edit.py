"""Hình học sửa ROI bằng chuột — thuần Python, không dùng Qt, nên test được bằng pytest.

Viewer chỉ làm việc "Qt": nhận sự kiện chuột, đổi tọa độ màn hình → tọa độ ảnh, rồi gọi các hàm ở đây.
Mọi phép tính (tay nắm nào bị bấm, kéo thì ROI đổi ra sao) nằm ở file này.

RoiShape mô tả cả hai loại ROI bằng cùng 5 số (cx, cy, width, height, angle):

    kind="rect"     RectROI: tập pixel nguyên. Biên nằm trên ranh giới pixel (tọa độ x.5),
                    vì tâm pixel là số nguyên: pixel 10 phủ 9.5 → 10.5. angle luôn 0.
    kind="rotated"  RotatedRectROI: liên tục, không bắt vào lưới pixel.

Tay nắm (handle), trong hệ trục riêng (u, v) của ROI:

          (-1,-1)───(0,-1)───(+1,-1)
             │                  │
          (-1, 0)    move     (+1, 0) ──── rotate      ← chỉ ROI xoay; nằm trên trục +u
             │                  │                        (cũng là chiều quét của Caliper)
          (-1,+1)───(0,+1)───(+1,+1)

Kéo tay nắm (su, sv): cạnh đối diện đứng yên, cạnh bị kéo đi theo chuột. Phép tính làm trong
hệ (u, v) nên đúng với mọi góc xoay: chiếu chuột lên trục u, v của ROI chứ không dùng dx, dy của ảnh.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ..core.roi import ROI, RectROI, RotatedRectROI

RECT, ROTATED = "rect", "rotated"
MOVE, ROTATE = "move", "rotate"
RESIZE_HANDLES = [(su, sv) for sv in (-1, 0, 1) for su in (-1, 0, 1) if (su, sv) != (0, 0)]


@dataclass(frozen=True)
class RoiShape:
    kind: str
    cx: float
    cy: float
    width: float
    height: float
    angle: float = 0.0

    # --- đổi qua lại với ROI của core ---

    def to_roi(self) -> ROI:
        if self.kind == RECT:
            # Biên trái cx − w/2 nằm ở x.5, pixel đầu tiên có tâm tại biên + 0.5.
            return RectROI(round(self.cx - self.width / 2 + 0.5), round(self.cy - self.height / 2 + 0.5),
                           round(self.width), round(self.height))
        return RotatedRectROI(self.cx, self.cy, self.width, self.height, self.angle)

    @staticmethod
    def from_roi(roi: ROI) -> "RoiShape":
        if isinstance(roi, RectROI):
            return RoiShape(RECT, roi.x - 0.5 + roi.width / 2, roi.y - 0.5 + roi.height / 2,
                            roi.width, roi.height)
        if isinstance(roi, RotatedRectROI):
            return RoiShape(ROTATED, roi.cx, roi.cy, roi.width, roi.height, roi.angle_deg)
        raise TypeError(f"Viewer chưa hỗ trợ {type(roi).__name__}")

    def as_kind(self, kind: str) -> "RoiShape":
        """Đổi loại ROI, giữ tâm và kích thước. Sang rect thì bỏ góc và bắt vào lưới pixel."""
        if kind == RECT:
            return snap_rect(replace(self, kind=RECT, angle=0.0))
        return replace(self, kind=ROTATED)

    # --- hệ trục riêng: dùng lại đúng công thức của RotatedRectROI ---

    def _frame(self) -> RotatedRectROI:
        return RotatedRectROI(self.cx, self.cy, self.width, self.height, self.angle)

    def to_local(self, x: float, y: float) -> tuple[float, float]:
        u, v = self._frame().to_local(x, y)
        return float(u), float(v)

    def to_image(self, u: float, v: float) -> tuple[float, float]:
        x, y = self._frame().to_image(u, v)
        return float(x), float(y)

    def corners(self) -> list[tuple[float, float]]:
        return [tuple(map(float, c)) for c in self._frame().corners()]

    def contains(self, x: float, y: float) -> bool:
        u, v = self.to_local(x, y)
        return abs(u) <= self.width / 2 and abs(v) <= self.height / 2


def snap_rect(shape: RoiShape) -> RoiShape:
    """Bắt biên ROI chữ nhật vào ranh giới pixel (x.5), rộng/cao ít nhất 1 px."""
    def edges(c, size):
        lo = round(c - size / 2 - 0.5) + 0.5
        hi = round(c + size / 2 - 0.5) + 0.5
        return lo, max(hi, lo + 1)
    x0, x1 = edges(shape.cx, shape.width)
    y0, y1 = edges(shape.cy, shape.height)
    return RoiShape(RECT, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, 0.0)


def from_drag(kind: str, p0: tuple[float, float], p1: tuple[float, float],
              rotated_height: float = 30.0) -> RoiShape:
    """Tạo ROI mới từ một lần kéo chuột p0 → p1 (tọa độ ảnh).

    rect     p0, p1 là hai góc đối nhau; ROI gồm cả hai pixel chứa p0 và p1.
    rotated  p0 → p1 là trục quét (trục u): kéo một đường cắt ngang cạnh cần đo, theo đúng chiều muốn quét.
             Chiều cao (bề ngang lấy trung bình) mặc định rotated_height, sửa sau bằng tay nắm.
    """
    (x0, y0), (x1, y1) = p0, p1
    if kind == RECT:
        # Lấy trọn mọi pixel mà hai góc chạm vào: pixel chứa điểm x là floor(x + 0.5).
        c0, c1 = sorted((math.floor(x0 + 0.5), math.floor(x1 + 0.5)))
        r0, r1 = sorted((math.floor(y0 + 0.5), math.floor(y1 + 0.5)))
        return RoiShape(RECT, (c0 + c1) / 2, (r0 + r1) / 2, c1 - c0 + 1, r1 - r0 + 1)
    length = math.hypot(x1 - x0, y1 - y0)
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0)) if length > 0 else 0.0
    return RoiShape(ROTATED, (x0 + x1) / 2, (y0 + y1) / 2, max(length, 1.0), rotated_height, angle)


def handle_positions(shape: RoiShape, rotate_offset: float) -> dict:
    """Tọa độ ảnh của mọi tay nắm. rotate_offset: khoảng cách tay nắm xoay ra ngoài cạnh +u (px ảnh)."""
    pos = {h: shape.to_image(h[0] * shape.width / 2, h[1] * shape.height / 2) for h in RESIZE_HANDLES}
    if shape.kind == ROTATED:
        pos[ROTATE] = shape.to_image(shape.width / 2 + rotate_offset, 0.0)
    return pos


def hit_test(shape: RoiShape, x: float, y: float, tolerance: float, rotate_offset: float):
    """Chuột ở (x, y) đang chỉ vào đâu: tay nắm gần nhất trong `tolerance`, MOVE nếu ở trong ROI, None nếu ngoài.

    tolerance và rotate_offset tính bằng px ảnh; viewer đổi từ px màn hình theo mức zoom,
    để tay nắm luôn "to bằng nhau" dù phóng to hay thu nhỏ.
    """
    best, best_d = None, tolerance
    for name, (hx, hy) in handle_positions(shape, rotate_offset).items():
        d = math.hypot(x - hx, y - hy)
        if d <= best_d:
            best, best_d = name, d
    if best is not None:
        return best
    return MOVE if shape.contains(x, y) else None


def drag(start: RoiShape, handle, p0: tuple[float, float], p1: tuple[float, float],
         min_size: float = 3.0) -> RoiShape:
    """ROI mới khi kéo `handle` từ p0 tới p1. Luôn tính từ `start` (ROI lúc bấm chuột), không cộng dồn
    từng bước nhỏ, nên không tích sai số làm tròn."""
    if handle == MOVE:
        moved = replace(start, cx=start.cx + p1[0] - p0[0], cy=start.cy + p1[1] - p0[1])
        return snap_rect(moved) if start.kind == RECT else moved

    if handle == ROTATE:
        angle = math.degrees(math.atan2(p1[1] - start.cy, p1[0] - start.cx))
        return replace(start, angle=angle)

    su, sv = handle
    mu, mv = start.to_local(*p1)          # chuột trong hệ (u, v) của ROI lúc bắt đầu kéo

    def resize(s, m, size):
        if s == 0:
            return 0.0, size
        fixed = -s * size / 2              # cạnh đối diện, đứng yên
        new = max(s * (m - fixed), min_size)
        return fixed + s * new / 2, new

    cu, w = resize(su, mu, start.width)
    cv_, h = resize(sv, mv, start.height)
    cx, cy = start.to_image(cu, cv_)
    out = replace(start, cx=cx, cy=cy, width=w, height=h)
    return snap_rect(out) if start.kind == RECT else out
