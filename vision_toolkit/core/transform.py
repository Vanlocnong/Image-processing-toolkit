"""Transform2D — phép biến đổi đồng dạng 2D (dời + xoay + phóng đều), nền móng cho Fixture (Giai đoạn 4).

    p' = s · R(θ) · p + t          R(θ) = [[cos θ, −sin θ],
                                           [sin θ,  cos θ]]

Cùng quy ước góc với RotatedRectROI: trục y của ảnh hướng xuống nên θ > 0 = thuận chiều kim đồng hồ trên màn hình.

Vì sao chỉ "đồng dạng" (similarity) mà không phải affine tổng quát:
    - Đồng dạng biến chữ nhật xoay thành chữ nhật xoay, vành khuyên thành vành khuyên. Mọi ROI của ta biến đổi
      xong vẫn là ROI cùng họ ⇒ Caliper/Finder chạy y như cũ.
    - Affine có thêm "xô nghiêng" (shear) và co giãn khác nhau theo x, y: chữ nhật thành hình bình hành, tròn thành
      elip. Lúc đó chỉ còn PolygonROI biểu diễn được, mà Caliper không quét trên hình bình hành được.
    - Thực tế dây chuyền: vật nằm phẳng trên băng tải, camera cố định ⇒ chỉ dời + xoay (scale = 1). Scale để dành
      cho sau này (đổi pixel → mm, vật ở độ cao khác).

Ghép hai phép: (A @ B)(p) = A(B(p)) — làm B trước rồi A, giống nhân ma trận.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transform2D:
    tx: float = 0.0
    ty: float = 0.0
    angle_deg: float = 0.0
    scale: float = 1.0

    def __post_init__(self):
        if not self.scale > 0:
            raise ValueError("scale phải > 0 (scale âm = lật gương, không hỗ trợ)")

    @staticmethod
    def identity() -> "Transform2D":
        return Transform2D()

    @staticmethod
    def rotation_about(cx: float, cy: float, angle_deg: float) -> "Transform2D":
        """Xoay quanh điểm (cx, cy) thay vì quanh gốc (0, 0): t = c − R·c."""
        a = np.deg2rad(angle_deg)
        c, s = np.cos(a), np.sin(a)
        return Transform2D(cx - (c * cx - s * cy), cy - (s * cx + c * cy), angle_deg)

    @property
    def matrix(self) -> np.ndarray:
        """Ma trận 2×3 [sR | t], dùng được với cv2.warpAffine."""
        a = np.deg2rad(self.angle_deg)
        c, s = self.scale * np.cos(a), self.scale * np.sin(a)
        return np.array([[c, -s, self.tx], [s, c, self.ty]])

    def apply(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Biến đổi điểm (x, y). Nhận số hoặc mảng, trả về (x', y') cùng dạng."""
        m = self.matrix
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        return m[0, 0] * x + m[0, 1] * y + m[0, 2], m[1, 0] * x + m[1, 1] * y + m[1, 2]

    def apply_vector(self, dx, dy) -> tuple[np.ndarray, np.ndarray]:
        """Biến đổi một HƯỚNG (không có phần dời t): dùng cho trục của ROI."""
        m = self.matrix
        dx, dy = np.asarray(dx, np.float64), np.asarray(dy, np.float64)
        return m[0, 0] * dx + m[0, 1] * dy, m[1, 0] * dx + m[1, 1] * dy

    def inverse(self) -> "Transform2D":
        """Phép ngược: p = R(−θ)·(p' − t) / s  ⇒  t_ngược = −R(−θ)·t / s.

        Chú ý: KHÔNG phải Transform2D(−tx, −ty, −θ). Phải xoay ngược cả vector dời t (bài tập buổi 10).
        """
        a = np.deg2rad(-self.angle_deg)
        c, s = np.cos(a), np.sin(a)
        inv_s = 1.0 / self.scale
        tx = -(c * self.tx - s * self.ty) * inv_s
        ty = -(s * self.tx + c * self.ty) * inv_s
        return Transform2D(float(tx), float(ty), -self.angle_deg, inv_s)

    def __matmul__(self, other: "Transform2D") -> "Transform2D":
        """self @ other = làm other trước, rồi self."""
        tx, ty = self.apply(other.tx, other.ty)
        return Transform2D(float(tx), float(ty), self.angle_deg + other.angle_deg, self.scale * other.scale)

    def to_dict(self) -> dict:
        return {"tx": self.tx, "ty": self.ty, "angle_deg": self.angle_deg, "scale": self.scale}
