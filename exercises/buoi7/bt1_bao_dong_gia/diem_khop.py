"""Điểm giống nhau giữa một cửa sổ ảnh và mẫu (template).

THỬ THÁCH buổi 7 — bài 1: file này CỐ Ý có lỗi. Đọc README.md cùng thư mục.
"""
import numpy as np


def diem_khop(cua_so: np.ndarray, mau: np.ndarray) -> float:
    """Điểm NCC giữa cửa sổ ảnh và mẫu (cùng kích thước), trong [−1, 1]. 1 = giống hệt.

    Phải bất biến khi ảnh đổi độ sáng kiểu I' = a·I + b (a > 0): đèn yếu/mạnh, offset sensor khác.
    Vùng phẳng (không có chi tiết) cho điểm 0.
    """
    # LỜI GIẢI: trừ trung bình của MỖI bên (cửa sổ và mẫu) trước khi nhân ⇒ bất biến với offset b,
    # và vùng phẳng cho mẫu số 0 ⇒ điểm 0. Thiếu bước này là cosine similarity (TM_CCORR_NORMED).
    a = cua_so.astype(np.float64)
    t = mau.astype(np.float64)
    a = a - a.mean()
    t = t - t.mean()
    den = np.sqrt((a * a).sum() * (t * t).sum())
    return 0.0 if den == 0 else float((a * t).sum() / den)
