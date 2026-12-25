"""Đổi pixel ↔ mm bằng các cặp điểm biết trước (buổi 18). Module này chỉ cần NumPy, không biết ảnh là gì.

    tấm mẫu ──target.py──▶ cặp điểm (px, mm) ──calibrate()──▶ Calibration ──to_mm()──▶ mọi phép đo

Hai mô hình, đều viết được thành ma trận H 3×3 (px → mm):

    "scale"       X = s·R·x + t           4 ẩn. Một tỷ lệ mm/px cho cả ảnh ⇒ chỉ đúng khi camera nhìn VUÔNG GÓC.
    "homography"  X = (H·x) / w           8 ẩn. w đổi theo vị trí nên tỷ lệ cũng đổi: đúng cả khi camera nghiêng.

Vì sao homography là đủ cho camera nghiêng: qua ống kính lý tưởng, đường thẳng vẫn là đường thẳng. Phép biến đổi mặt phẳng →
mặt phẳng giữ được đường thẳng thì luôn có dạng H. Méo ống kính làm cong đường thẳng, nên H KHÔNG bù được méo.

Kết quả chỉ đúng cho các điểm nằm TRÊN MẶT PHẲNG của tấm mẫu. Mặt đo cao hơn tấm h mm, camera cách Z mm: mọi số đo to hơn khoảng h/Z.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SCALE, HOMOGRAPHY = "scale", "homography"
MODELS = (HOMOGRAPHY, SCALE)
MIN_POINTS = {SCALE: 4, HOMOGRAPHY: 12}      # toán chỉ cần 2 và 4 cặp; lấy dư để sai số còn lại (residual) có ý nghĩa
FORMAT = "vision_toolkit.calibration"
VERSION = 1


class CalibrationError(ValueError):
    pass


def apply_h(H: np.ndarray, pts) -> np.ndarray:
    """Nhân H với các điểm (N, 2): thêm số 1, nhân, rồi chia cho thành phần thứ ba."""
    p = np.atleast_2d(np.asarray(pts, np.float64))
    q = p @ H[:, :2].T + H[:, 2]
    return q[:, :2] / q[:, 2:]


def _normalizer(p: np.ndarray) -> np.ndarray:
    """Dời trọng tâm về 0, co cho khoảng cách trung bình = √2 (Hartley). Không có bước này thì trong ma trận có số cỡ 1
    đứng cạnh số cỡ 1 000 000 (x·X) và nghiệm bình phương tối thiểu lệch về phía các cột lớn."""
    c = p.mean(axis=0)
    d = np.hypot(*(p - c).T).mean()
    if d < 1e-12:
        raise CalibrationError("Các điểm trùng nhau")
    s = math.sqrt(2) / d
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def fit_homography(px, mm) -> np.ndarray:
    """H (px → mm) bình phương tối thiểu: DLT đã chuẩn hóa, rồi tinh chỉnh Gauss–Newton.

    DLT: từ X = (h1·x)/(h3·x) nhân chéo được h1·x − X·(h3·x) = 0, tuyến tính theo 9 số của H. Mỗi điểm cho 2 phương trình; nghiệm
    là véc-tơ kỳ dị ứng với giá trị kỳ dị nhỏ nhất. Nhân chéo làm sai số bị nhân thêm w, nên 5 vòng Gauss–Newton sau đó cực tiểu
    đúng khoảng cách hình học.
    """
    px, mm = np.asarray(px, np.float64), np.asarray(mm, np.float64)
    if len(px) < 4:
        raise CalibrationError("Homography cần ít nhất 4 điểm")
    T, U = _normalizer(px), _normalizer(mm)
    a, b = apply_h(T, px), apply_h(U, mm)
    one, zero = np.ones(len(a)), np.zeros((len(a), 3))
    q = np.column_stack([a, one])
    A = np.vstack([np.hstack([q, zero, -b[:, :1] * q]), np.hstack([zero, q, -b[:, 1:] * q])])
    _, sv, Vt = np.linalg.svd(A, full_matrices=len(A) < 9)
    if sv[7] < 1e-6 * sv[0]:                 # có hơn một nghiệm: các điểm nằm trên cùng một đường thẳng
        raise CalibrationError("Các điểm thẳng hàng, không xác định được mặt phẳng")
    H = Vt[-1].reshape(3, 3)
    H = H / H[2, 2]
    for _ in range(5):
        w = q @ H[2]
        pred = (q @ H[:2].T) / w[:, None]
        qw = q / w[:, None]
        J = np.vstack([np.hstack([qw, zero, -pred[:, :1] * qw[:, :2]]), np.hstack([zero, qw, -pred[:, 1:] * qw[:, :2]])])
        step = np.linalg.lstsq(J, (b - pred).T.ravel(), rcond=None)[0]
        H = H + np.append(step, 0.0).reshape(3, 3)
    H = np.linalg.inv(U) @ H @ T
    return H / H[2, 2]


def fit_scale(px, mm) -> np.ndarray:
    """Một tỷ lệ + xoay + dời, bình phương tối thiểu, có nghiệm viết thẳng. a = s·cosθ, b = s·sinθ."""
    px, mm = np.asarray(px, np.float64), np.asarray(mm, np.float64)
    if len(px) < 2:
        raise CalibrationError("Mô hình một tỷ lệ cần ít nhất 2 điểm")
    cp, cm = px.mean(axis=0), mm.mean(axis=0)
    p, m = px - cp, mm - cm
    n = (p ** 2).sum()
    if n < 1e-12:
        raise CalibrationError("Các điểm trùng nhau")
    a = (p * m).sum() / n
    b = (p[:, 0] * m[:, 1] - p[:, 1] * m[:, 0]).sum() / n
    R = np.array([[a, -b], [b, a]])
    H = np.eye(3)
    H[:2, :2], H[:2, 2] = R, cm - R @ cp
    return H


@dataclass(frozen=True)
class Calibration:
    """Phép đổi px ↔ mm đã tính xong. Không sửa được sau khi tạo (frozen): muốn khác thì hiệu chuẩn lại.

    rms_mm, max_mm   khoảng cách từ các chấm (đã đổi sang mm) tới vị trí thật trên tấm mẫu
    image_size       (rộng, cao) ảnh lúc hiệu chuẩn. Ảnh cỡ khác ⇒ từ chối đo.
    area_mm          (x0, y0, x1, y1) vùng có chấm: ngoài vùng này là ngoại suy
    """
    H: np.ndarray
    model: str = HOMOGRAPHY
    n_points: int = 0
    rms_mm: float = 0.0
    max_mm: float = 0.0
    image_size: tuple[int, int] | None = None
    area_mm: tuple[float, float, float, float] | None = None
    source: str = ""

    def __post_init__(self):
        H = np.array(self.H, np.float64)
        if H.shape != (3, 3) or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-15:
            raise CalibrationError("Ma trận hiệu chuẩn hỏng (cần 3×3, hữu hạn, nghịch đảo được)")
        if self.model not in MODELS:
            raise CalibrationError(f"Mô hình {self.model!r} không có. Chọn: {MODELS}")
        H.setflags(write=False)
        object.__setattr__(self, "H", H)
        object.__setattr__(self, "_inv", np.linalg.inv(H))

    # --- đổi đơn vị ------------------------------------------------------------------------------
    def to_mm(self, pts) -> np.ndarray:
        return apply_h(self.H, pts)

    def to_px(self, pts) -> np.ndarray:
        return apply_h(self._inv, pts)

    def scale_at(self, x: float, y: float) -> float:
        """mm trên 1 px QUANH điểm (x, y) = √|det J|, J = đạo hàm của phép đổi tại đó (tỷ lệ diện tích, lấy căn)."""
        h, (X, Y) = self.H, self.to_mm((x, y))[0]
        w = h[2] @ (x, y, 1.0)
        J = np.array([[h[0, 0] - X * h[2, 0], h[0, 1] - X * h[2, 1]],
                      [h[1, 0] - Y * h[2, 0], h[1, 1] - Y * h[2, 1]]]) / w
        return math.sqrt(abs(np.linalg.det(J)))

    def distance(self, p, q) -> float:
        """Khoảng cách thật (mm). Đổi HAI ĐIỂM trước rồi mới trừ: không có một hệ số chung để nhân vào khoảng cách px."""
        a, b = self.to_mm([p, q])
        return float(math.hypot(*(b - a)))

    def circle_center(self, x: float, y: float, r: float) -> tuple[float, float]:
        """Tâm THẬT (px) của một vòng tròn mà trên ảnh đo được tâm (x, y), bán kính r: bù lệch tâm elip khi camera nghiêng."""
        c = self.to_mm((x, y))
        dx, dy = ellipse_shift(self.H, c, np.array([2 * r * self.scale_at(x, y)]))[0]
        return float(x - dx), float(y - dy)

    def scale_range(self) -> tuple[float, float]:
        """mm/px nhỏ nhất và lớn nhất ở bốn góc vùng đã hiệu chuẩn: chênh nhiều = camera nghiêng nhiều."""
        if self.area_mm is None:
            s = self.scale_at(0, 0)
            return s, s
        x0, y0, x1, y1 = self.area_mm
        s = [self.scale_at(*p) for p in self.to_px([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])]
        return min(s), max(s)

    # --- kiểm tra an toàn --------------------------------------------------------------------------
    def check_image(self, shape) -> None:
        if self.image_size is not None and (shape[1], shape[0]) != tuple(self.image_size):
            w, h = self.image_size
            raise CalibrationError(f"Ảnh {shape[1]}×{shape[0]} khác cỡ ảnh lúc hiệu chuẩn ({w}×{h}): "
                                   "tỷ lệ mm/px không còn đúng, cần hiệu chuẩn lại")

    def covers(self, pts, margin: float = 0.1) -> bool:
        """Mọi điểm (px) nằm trong vùng có chấm, nới thêm `margin` × kích thước vùng?"""
        if self.area_mm is None:
            return True
        x0, y0, x1, y1 = self.area_mm
        mx, my = margin * (x1 - x0), margin * (y1 - y0)
        X, Y = self.to_mm(pts).T
        return bool(((X >= x0 - mx) & (X <= x1 + mx) & (Y >= y0 - my) & (Y <= y1 + my)).all())

    def summary(self) -> str:
        lo, hi = self.scale_range()
        name = "homography (bù góc nghiêng)" if self.model == HOMOGRAPHY else "một tỷ lệ chung"
        s = f"{lo:.4f}" if hi - lo < 5e-5 else f"{lo:.4f} đến {hi:.4f}"
        return f"{name}: {s} mm/px, {self.n_points} chấm, sai số còn lại RMS {self.rms_mm:.4f} mm, lớn nhất {self.max_mm:.4f} mm"

    # --- lưu / nạp -------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"format": FORMAT, "version": VERSION, "model": self.model, "H": self.H.tolist(),
                "n_points": int(self.n_points), "rms_mm": float(self.rms_mm), "max_mm": float(self.max_mm),
                "image_size": list(self.image_size) if self.image_size else None,
                "area_mm": [float(v) for v in self.area_mm] if self.area_mm else None, "source": self.source}

    @staticmethod
    def from_dict(d: dict) -> "Calibration":
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise CalibrationError("Không phải dữ liệu hiệu chuẩn của Vision Toolkit")
        if d.get("version", 0) > VERSION:
            raise CalibrationError(f"Hiệu chuẩn version {d['version']} mới hơn phần mềm (đọc được tới {VERSION})")
        try:
            return Calibration(np.array(d["H"], np.float64), d["model"], d.get("n_points", 0), d.get("rms_mm", 0.0),
                               d.get("max_mm", 0.0), tuple(d["image_size"]) if d.get("image_size") else None,
                               tuple(d["area_mm"]) if d.get("area_mm") else None, d.get("source", ""))
        except (KeyError, TypeError) as exc:
            raise CalibrationError(f"Dữ liệu hiệu chuẩn thiếu hoặc sai: {exc}") from None


def ellipse_shift(H: np.ndarray, centers_mm: np.ndarray, diameters: np.ndarray) -> np.ndarray:
    """(tâm elip trên ảnh) − (ảnh của tâm chấm), px. H: px → mm.

    Dùng cho chấm của tấm mẫu và cho lỗ tròn trên vật cần đo. Chụp nghiêng thì nửa gần của chấm nở to hơn nửa xa, nên tâm elip bị kéo về phía gần. Vòng tròn viết thành ma trận C
    (xᵀCx = 0); trên ảnh nó là HᵀCH, và tâm của một conic Q là nghiệm Q[:2,:2]·p = −Q[:2,2].
    """
    inv = np.linalg.inv(H)
    out = np.empty_like(centers_mm)
    for k, ((x, y), d) in enumerate(zip(centers_mm, diameters)):
        C = np.array([[1, 0, -x], [0, 1, -y], [-x, -y, x * x + y * y - d * d / 4]])
        Q = H.T @ C @ H
        out[k] = np.linalg.solve(Q[:2, :2], -Q[:2, 2]) - apply_h(inv, (x, y))[0]
    return out


def residuals(calib: Calibration, px, mm) -> np.ndarray:
    """(đo − thật) của từng chấm, mm. Nhìn HÌNH DẠNG của nó: rải ngẫu nhiên = nhiễu; cong có quy luật = méo ống kính."""
    return calib.to_mm(px) - np.asarray(mm, np.float64)


def calibrate(px, mm, model: str = HOMOGRAPHY, image_size=None, source: str = "") -> Calibration:
    """Tìm phép đổi từ các cặp điểm: px[i] trên ảnh ứng với mm[i] trên tấm mẫu."""
    px, mm = np.asarray(px, np.float64), np.asarray(mm, np.float64)
    if px.shape != mm.shape or px.ndim != 2 or px.shape[1] != 2:
        raise CalibrationError("Cần hai danh sách điểm (x, y) dài bằng nhau")
    if model not in MODELS:
        raise CalibrationError(f"Mô hình {model!r} không có. Chọn: {MODELS}")
    if len(px) < MIN_POINTS[model]:
        raise CalibrationError(f"Chỉ có {len(px)} điểm, mô hình {model} cần ít nhất {MIN_POINTS[model]}")
    H = fit_homography(px, mm) if model == HOMOGRAPHY else fit_scale(px, mm)
    e = np.hypot(*(apply_h(H, px) - mm).T)
    area = (*mm.min(axis=0), *mm.max(axis=0))
    return Calibration(H, model, len(px), float(np.sqrt((e ** 2).mean())), float(e.max()),
                       tuple(int(v) for v in image_size) if image_size else None, tuple(float(v) for v in area), source)
