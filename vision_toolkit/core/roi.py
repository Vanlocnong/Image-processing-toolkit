"""ROI (Region of Interest) — vùng ảnh mà một Tool sẽ xử lý.

Có 5 loại: RectROI (chữ nhật thẳng trục), RotatedRectROI (chữ nhật xoay, buổi 3), CircleROI,
AnnulusROI (vành khuyên / cung vành khuyên, buổi 5: vùng tìm của CircleFinder) và PolygonROI (đa giác, buổi 10).

Quy ước tọa độ: x = cột, y = hàng, gốc (0, 0) ở góc trên-trái ảnh,
đơn vị pixel. Giống OpenCV.

Giao diện chung (chuẩn hóa ở buổi 10) — mọi ROI đều có:
    bounding_box()        (x, y, w, h) nguyên bao trọn ROI
    contains(x, y)        điểm (lẻ được, nhận mảng) có nằm trong ROI không
    mask(shape)           = contains() tại TÂM từng pixel  (test kiểm hai hàm này luôn khớp nhau)
    transformed(T)        ROI mới sau phép dời/xoay/phóng T (Transform2D) — cái Fixture sẽ dùng
    to_dict() / ROI.from_dict(d)   đổi qua lại dict thuần ⇒ ghi JSON được
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, fields
from typing import ClassVar

import numpy as np

from .transform import Transform2D


class ROI(ABC):
    """Lớp cơ sở cho mọi ROI.

    Sổ đăng ký (registry): mỗi lớp con tự ghi tên mình vào ROI._registry lúc Python đọc tới định nghĩa lớp
    (__init_subclass__ chạy khi một lớp con được TẠO, không phải khi tạo đối tượng). Nhờ vậy from_dict chỉ cần
    tra tên trong dict, không phải viết tay một chuỗi if/elif cho từng loại ROI.
    """
    _registry: ClassVar[dict[str, type["ROI"]]] = {}

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        ROI._registry[cls.__name__] = cls

    # --- lưu / nạp -------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        """{"type": "RotatedRectROI", "cx": ..., ...}: chỉ số thực/list, ghi thẳng ra JSON được."""
        d = {"type": type(self).__name__}
        for k, v in asdict(self).items():
            d[k] = [list(map(float, p)) for p in v] if isinstance(v, tuple) else float(v)
        return d

    @staticmethod
    def from_dict(d: dict) -> "ROI":
        d = dict(d)
        name = d.pop("type", None)
        cls = ROI._registry.get(name)
        if cls is None:
            raise ValueError(f"Không biết loại ROI {name!r}. Có: {sorted(ROI._registry)}")
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"{name} không có trường {sorted(unknown)}")
        return cls(**d)

    # --- hình học --------------------------------------------------------------------------------
    @abstractmethod
    def contains(self, x, y) -> np.ndarray:
        """True nếu điểm (x, y) nằm trong ROI (biên tính là trong). Nhận số hoặc mảng (broadcast)."""

    @abstractmethod
    def transformed(self, t: Transform2D) -> "ROI":
        """ROI sau phép biến đổi t (ROI là bất biến/frozen: luôn trả ROI MỚI, không sửa ROI cũ)."""

    @abstractmethod
    def bounding_box(self) -> tuple[int, int, int, int]:
        """Trả về (x, y, w, h) nguyên, bao trọn ROI."""

    @abstractmethod
    def mask(self, shape: tuple[int, int]) -> np.ndarray:
        """Mask bool cùng kích thước ảnh: True = pixel nằm trong ROI."""

    def clipped_bbox(self, shape: tuple[int, int]) -> tuple[int, int, int, int]:
        """bounding_box đã cắt theo biên ảnh (h, w)."""
        x, y, w, h = self.bounding_box()
        H, W = shape[:2]
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, W), min(y + h, H)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"ROI {self} nằm ngoài ảnh kích thước {W}x{H}")
        return x0, y0, x1 - x0, y1 - y0

    def crop(self, image: np.ndarray) -> np.ndarray:
        """Cắt ảnh theo bounding box (đã clip). Trả về view, không copy."""
        x, y, w, h = self.clipped_bbox(image.shape)
        return image[y:y + h, x:x + w]

    def pixels(self, image: np.ndarray) -> np.ndarray:
        """Mảng 1D các giá trị pixel nằm trong ROI."""
        return image[self.mask(image.shape)]


@dataclass(frozen=True)
class RectROI(ROI):
    x: float
    y: float
    width: float
    height: float

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width/height phải > 0")

    def bounding_box(self):
        x0, y0 = int(np.floor(self.x)), int(np.floor(self.y))
        x1 = int(np.ceil(self.x + self.width))
        y1 = int(np.ceil(self.y + self.height))
        return x0, y0, x1 - x0, y1 - y0

    def mask(self, shape):
        m = np.zeros(shape[:2], dtype=bool)
        x, y, w, h = self.clipped_bbox(shape)
        m[y:y + h, x:x + w] = True
        return m

    @property
    def center(self) -> tuple[float, float]:
        """Tâm hình học theo quy ước pixel (biên trái ở x − 0.5). Bản cũ trả x + w/2 (lệch 0.5 px):
        chưa nơi nào dùng, sửa ở buổi 10 khi transformed() cần tâm đúng."""
        return self.x - 0.5 + self.width / 2, self.y - 0.5 + self.height / 2

    def contains(self, x, y):
        # Cùng tập pixel với mask(): cột floor(x) .. ceil(x + w) − 1
        x0, y0, w, h = self.bounding_box()
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        return (x >= x0 - 0.5) & (x < x0 + w - 0.5) & (y >= y0 - 0.5) & (y < y0 + h - 0.5)

    def transformed(self, t):
        """Chữ nhật thẳng trục sau khi xoay thì KHÔNG còn thẳng trục ⇒ luôn trả RotatedRectROI.

        RectROI phủ trọn pixel x .. x+w−1, tức vùng liên tục [x − 0.5, x + w − 0.5]: tâm ở x − 0.5 + w/2.
        """
        cx, cy = t.apply(*self.center)
        return RotatedRectROI(float(cx), float(cy), self.width * t.scale, self.height * t.scale, t.angle_deg)


@dataclass(frozen=True)
class CircleROI(ROI):
    cx: float
    cy: float
    radius: float

    def __post_init__(self):
        if self.radius <= 0:
            raise ValueError("radius phải > 0")

    def bounding_box(self):
        x0 = int(np.floor(self.cx - self.radius))
        y0 = int(np.floor(self.cy - self.radius))
        x1 = int(np.ceil(self.cx + self.radius)) + 1
        y1 = int(np.ceil(self.cy + self.radius)) + 1
        return x0, y0, x1 - x0, y1 - y0

    def mask(self, shape):
        H, W = shape[:2]
        yy, xx = np.ogrid[:H, :W]
        return self.contains(xx, yy)

    def contains(self, x, y):
        return (np.asarray(x, np.float64) - self.cx) ** 2 + (np.asarray(y, np.float64) - self.cy) ** 2 \
            <= self.radius ** 2

    def transformed(self, t):
        cx, cy = t.apply(self.cx, self.cy)
        return CircleROI(float(cx), float(cy), self.radius * t.scale)


@dataclass(frozen=True)
class RotatedRectROI(ROI):
    """Chữ nhật xoay quanh tâm (cx, cy).

    Hệ trục riêng của ROI:
        u = (cos a,  sin a)   dọc theo width   (Caliper: hướng quét)
        v = (−sin a, cos a)   dọc theo height  (Caliper: hướng chiếu, lấy trung bình)
    Trục y của ảnh hướng xuống, nên angle_deg > 0 quay u từ +x về +y: thuận chiều kim đồng hồ
    trên màn hình, giống cv2.RotatedRect. angle_deg = 0 thì u = +x, v = +y như RectROI.

    Điểm ảnh (x, y) = tâm + u_local·u + v_local·v, với u_local ∈ [−width/2, width/2].
    """
    cx: float
    cy: float
    width: float
    height: float
    angle_deg: float = 0.0

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width/height phải > 0")

    @property
    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Hai vector đơn vị (u, v) trong tọa độ ảnh."""
        a = np.deg2rad(self.angle_deg)
        return np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])

    def to_image(self, u, v) -> tuple[np.ndarray, np.ndarray]:
        """Tọa độ cục bộ (u, v) của ROI → tọa độ ảnh (x, y). Nhận số hoặc mảng."""
        eu, ev = self.axes
        u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
        return self.cx + u * eu[0] + v * ev[0], self.cy + u * eu[1] + v * ev[1]

    def to_local(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Ngược lại: tọa độ ảnh (x, y) → (u, v). Ma trận xoay trực giao nên nghịch đảo = chuyển vị."""
        eu, ev = self.axes
        dx, dy = np.asarray(x, np.float64) - self.cx, np.asarray(y, np.float64) - self.cy
        return dx * eu[0] + dy * eu[1], dx * ev[0] + dy * ev[1]

    def corners(self) -> np.ndarray:
        """4 góc (x, y) theo thứ tự: (−u,−v), (+u,−v), (+u,+v), (−u,+v)."""
        su = np.array([-1, 1, 1, -1]) * self.width / 2
        sv = np.array([-1, -1, 1, 1]) * self.height / 2
        return np.stack(self.to_image(su, sv), axis=1)

    def bounding_box(self):
        c = self.corners()
        x0, y0 = np.floor(c.min(axis=0)).astype(int)
        x1, y1 = np.ceil(c.max(axis=0)).astype(int) + 1
        return int(x0), int(y0), int(x1 - x0), int(y1 - y0)

    def mask(self, shape):
        H, W = shape[:2]
        yy, xx = np.mgrid[:H, :W]
        return self.contains(xx, yy)

    def contains(self, x, y):
        u, v = self.to_local(x, y)
        return (np.abs(u) <= self.width / 2) & (np.abs(v) <= self.height / 2)

    def transformed(self, t):
        """Tâm đi theo t, góc cộng thêm góc của t, kích thước nhân scale."""
        cx, cy = t.apply(self.cx, self.cy)
        return RotatedRectROI(float(cx), float(cy), self.width * t.scale, self.height * t.scale,
                              self.angle_deg + t.angle_deg)

    def sample_grid(self, step: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Lưới điểm cách đều `step` px, đối xứng quanh tâm.

        Trả về (us, vs, X, Y): us (n_u,), vs (n_v,) là tọa độ cục bộ; X, Y (n_v, n_u) là tọa độ ảnh.
        Hàng = v, cột = u, nên với angle 0 lưới trùng đúng cách xếp pixel của ảnh.
        """
        n_u = max(int(round(self.width / step)), 1)
        n_v = max(int(round(self.height / step)), 1)
        us = (np.arange(n_u) - (n_u - 1) / 2) * step
        vs = (np.arange(n_v) - (n_v - 1) / 2) * step
        X, Y = self.to_image(us[None, :], vs[:, None])
        return us, vs, X, Y

    def sample(self, image: np.ndarray, step: float = 1.0) -> np.ndarray:
        """Ảnh con đã "xoay thẳng": patch[j, i] = ảnh tại điểm lưới (us[i], vs[j]), nội suy song tuyến."""
        _, _, X, Y = self.sample_grid(step)
        return bilinear(image, X, Y)


@dataclass(frozen=True)
class AnnulusROI(ROI):
    """Vành khuyên tâm (cx, cy) giữa hai bán kính r_inner < r_outer, có thể chỉ là một cung.

    Cung bắt đầu ở start_deg và quét span_deg (0 < span ≤ 360). Góc đo từ trục +x, cùng quy ước với
    RotatedRectROI: trục y của ảnh hướng xuống nên góc tăng = thuận chiều kim đồng hồ trên màn hình.
    Ví dụ start_deg = 0, span_deg = 90: cung phần tư từ hướng 3 giờ xuống hướng 6 giờ.

    Vì sao là một ROI chứ không phải tham số của CircleFinder: giữ nguyên tắc "Tool = ảnh + ROI + tham số".
    Sau này Fixture chỉ cần dịch/xoay ROI theo vật, không cần biết tham số riêng của từng tool.
    """
    cx: float
    cy: float
    r_inner: float
    r_outer: float
    start_deg: float = 0.0
    span_deg: float = 360.0

    def __post_init__(self):
        if self.r_inner < 0 or self.r_outer <= self.r_inner:
            raise ValueError("cần 0 ≤ r_inner < r_outer")
        if not 0 < self.span_deg <= 360:
            raise ValueError("span_deg phải trong (0, 360]")

    @property
    def is_full(self) -> bool:
        return self.span_deg >= 360

    def outline(self, r: float, n: int | None = None) -> list[tuple[float, float]]:
        """Các điểm (x, y) trên cung bán kính r, từ start tới start + span (để vẽ)."""
        n = n or max(int(self.span_deg / 2), 8) + 1
        t = np.deg2rad(self.start_deg + np.linspace(0, self.span_deg, n))
        return [(float(self.cx + r * np.cos(a)), float(self.cy + r * np.sin(a))) for a in t]

    def bounding_box(self):
        # Bao cả vòng ngoài cho đơn giản (cung ngắn thì hơi rộng, không sao: chỉ dùng để cắt ảnh).
        x0 = int(np.floor(self.cx - self.r_outer))
        y0 = int(np.floor(self.cy - self.r_outer))
        x1 = int(np.ceil(self.cx + self.r_outer)) + 1
        y1 = int(np.ceil(self.cy + self.r_outer)) + 1
        return x0, y0, x1 - x0, y1 - y0

    def mask(self, shape):
        H, W = shape[:2]
        yy, xx = np.ogrid[:H, :W]
        return self.contains(xx, yy)

    def contains(self, x, y):
        dx, dy = np.asarray(x, np.float64) - self.cx, np.asarray(y, np.float64) - self.cy
        d2 = dx ** 2 + dy ** 2
        m = (d2 >= self.r_inner ** 2) & (d2 <= self.r_outer ** 2)
        if not self.is_full:
            ang = np.degrees(np.arctan2(dy, dx))
            m &= np.mod(ang - self.start_deg, 360.0) <= self.span_deg
        return m

    def transformed(self, t):
        """Tâm đi theo t, bán kính nhân scale, cung quay thêm góc của t (độ dài cung giữ nguyên)."""
        cx, cy = t.apply(self.cx, self.cy)
        return AnnulusROI(float(cx), float(cy), self.r_inner * t.scale, self.r_outer * t.scale,
                          self.start_deg + t.angle_deg, self.span_deg)


@dataclass(frozen=True)
class PolygonROI(ROI):
    """Đa giác bất kỳ (lồi hoặc lõm), đỉnh (x, y) theo thứ tự đi quanh biên. Tự khép kín (không lặp đỉnh đầu).

    Dùng cho kiểm tra ngoại quan vùng có hình dạng lạ (Blob, Histogram). Đây là ROI duy nhất vẫn đúng sau một
    phép affine bất kỳ, nhưng Caliper/Finder không quét trên đa giác được (không có "hướng quét").

    Điểm trong đa giác: thuật "bắn tia" (ray casting, quy tắc chẵn–lẻ). Từ điểm P bắn một tia sang phải (+x),
    đếm số lần tia cắt các cạnh: lẻ ⇒ P ở trong, chẵn ⇒ ở ngoài. Đúng với cả đa giác lõm.

           ┌──────────┐
           │  P ●─────┼──▶   cắt 1 lần ⇒ trong
           │     ┌────┘
           │     │  Q ●───▶  cắt 0 lần ⇒ ngoài   (chỗ lõm)
           └─────┘
    """
    points: tuple[tuple[float, float], ...]

    def __post_init__(self):
        pts = tuple((float(x), float(y)) for x, y in self.points)
        object.__setattr__(self, "points", pts)          # frozen dataclass: phải gán kiểu này
        if len(pts) < 3:
            raise ValueError("PolygonROI cần ít nhất 3 đỉnh")
        if abs(self.area) < 1e-9:
            raise ValueError("PolygonROI có diện tích bằng 0 (các đỉnh thẳng hàng?)")

    @property
    def area(self) -> float:
        """Công thức dây giày (shoelace): ½·|Σ (x_i·y_{i+1} − x_{i+1}·y_i)|."""
        p = np.asarray(self.points)
        x, y = p[:, 0], p[:, 1]
        return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) / 2)

    def bounding_box(self):
        p = np.asarray(self.points)
        x0, y0 = np.floor(p.min(axis=0)).astype(int)
        x1, y1 = np.ceil(p.max(axis=0)).astype(int) + 1
        return int(x0), int(y0), int(x1 - x0), int(y1 - y0)

    def contains(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
        inside = np.zeros(x.shape, bool)
        p = self.points
        for (xa, ya), (xb, yb) in zip(p, p[1:] + p[:1]):
            # Cạnh A→B cắt đường ngang qua y khi y nằm giữa ya và yb (một đầu ≤, một đầu >: không đếm đỉnh 2 lần).
            crosses = (ya > y) != (yb > y)
            with np.errstate(divide="ignore", invalid="ignore"):
                x_cross = xa + (y - ya) * (xb - xa) / (yb - ya)    # hoành độ giao điểm
            inside ^= crosses & (x < x_cross)                         # giao điểm ở bên phải P ⇒ đảo trạng thái
        return inside

    def mask(self, shape):
        m = np.zeros(shape[:2], bool)
        x, y, w, h = self.clipped_bbox(shape)          # chỉ tính trong khung bao: nhanh hơn cả ảnh
        yy, xx = np.mgrid[y:y + h, x:x + w]
        m[y:y + h, x:x + w] = self.contains(xx, yy)
        return m

    def transformed(self, t):
        p = np.asarray(self.points)
        xs, ys = t.apply(p[:, 0], p[:, 1])
        return PolygonROI(tuple(zip(xs.tolist(), ys.tolist())))


def bilinear(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Nội suy song tuyến tại các điểm (x, y) lẻ, tính bằng float64.

    Điểm nằm giữa 4 tâm pixel; trọng số mỗi pixel = diện tích hình chữ nhật đối diện:
        I = (1−fx)(1−fy)·I00 + fx(1−fy)·I10 + (1−fx)fy·I01 + fx·fy·I11
    Không dùng cv2.remap: OpenCV làm tròn fx, fy về bội số 1/32 px (sai tới 1/64 px mỗi mẫu).
    Điểm nào ngoài vùng [0, W−1] × [0, H−1] thì báo lỗi, không tự chèn giá trị biên.
    """
    H, W = image.shape[:2]
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    eps = 1e-9
    if x.min() < -eps or y.min() < -eps or x.max() > W - 1 + eps or y.max() > H - 1 + eps:
        raise ValueError(f"ROI vượt ra ngoài ảnh {W}x{H}")
    x0 = np.clip(np.floor(x).astype(int), 0, max(W - 2, 0))
    y0 = np.clip(np.floor(y).astype(int), 0, max(H - 2, 0))
    fx, fy = x - x0, y - y0
    img = image.astype(np.float64, copy=False)
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    return ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x1]
            + (1 - fx) * fy * img[y1, x0] + fx * fy * img[y1, x1])
