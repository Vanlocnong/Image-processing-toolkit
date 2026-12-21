"""Xoay ảnh mẫu một góc quanh tâm, bằng ánh xạ ngược + nội suy song tuyến.

THỬ THÁCH buổi 8 — bài 1: file này CỐ Ý có lỗi. Đọc README.md cùng thư mục.
"""
import numpy as np


def xoay_mau(mau: np.ndarray, goc_do: float) -> np.ndarray:
    """Ảnh mẫu xoay goc_do độ quanh tâm, cùng kích thước. goc_do > 0 = THUẬN chiều kim đồng hồ trên màn hình
    (trục y của ảnh hướng xuống). Pixel rơi ra ngoài mẫu gốc = 0.

    Ánh xạ ngược: với mỗi pixel đích p', tìm điểm nguồn p trong mẫu gốc rồi nội suy tại đó.
    """
    t = np.asarray(mau, np.float64)
    h, w = t.shape
    cx, cy = (w - 1) / 2, (h - 1) / 2
    a = np.deg2rad(goc_do)
    c, s = np.cos(a), np.sin(a)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dx, dy = xx - cx, yy - cy
    # LỜI GIẢI: ánh xạ NGƯỢC (đích → nguồn) phải dùng phép xoay nghịch đảo R(−a) = Rᵀ:
    # p = R(−a)·(p' − c) + c  ⇒ đổi dấu hai số hạng sin.
    sx = c * dx + s * dy + cx
    sy = -s * dx + c * dy + cy
    ok = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    x0 = np.clip(np.floor(sx).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(sy).astype(int), 0, h - 2)
    fx, fy = sx - x0, sy - y0
    out = ((1 - fx) * (1 - fy) * t[y0, x0] + fx * (1 - fy) * t[y0, x0 + 1]
           + (1 - fx) * fy * t[y0 + 1, x0] + fx * fy * t[y0 + 1, x0 + 1])
    return np.where(ok, out, 0.0)
