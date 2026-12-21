"""Đỉnh subpixel của bản đồ điểm NCC: fit mặt bậc hai qua 3×3 ô quanh đỉnh.

THỬ THÁCH buổi 7 — bài 2: file này CỐ Ý có lỗi. Đọc README.md cùng thư mục.
"""
import numpy as np


def dinh_subpixel(S: np.ndarray, v: int, u: int) -> tuple[float, float]:
    """Độ lệch (du, dv) của đỉnh thật so với ô (hàng v, cột u). du theo cột (x), dv theo hàng (y).

    Fit f(x, y) = a + b·x + c·y + d·x² + e·x·y + f·y² bằng bình phương tối thiểu qua 9 ô,
    đỉnh là nghiệm của  [2d  e; e  2f] · [x; y] = −[b; c].
    """
    z = S[v - 1:v + 2, u - 1:u + 2].astype(np.float64)
    # LỜI GIẢI: np.mgrid trả về (chỉ số hàng, chỉ số cột) = (y, x), cùng thứ tự với z[hàng, cột].
    ys, xs = np.mgrid[-1:2, -1:2]
    x, y, f = xs.ravel(), ys.ravel(), z.ravel()
    A = np.stack([np.ones(9), x, y, x * x, x * y, y * y], axis=1)
    a, b, c, d, e, ff = np.linalg.lstsq(A, f, rcond=None)[0]
    du, dv = np.linalg.solve([[2 * d, e], [e, 2 * ff]], [-b, -c])
    return float(du), float(dv)
