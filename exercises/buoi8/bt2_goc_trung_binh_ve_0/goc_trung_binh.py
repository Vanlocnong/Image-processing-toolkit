"""Góc trung bình của nhiều lần đo (vd 5 ảnh chụp liên tiếp cùng một vật) để kiểm tra độ lặp lại.

THỬ THÁCH buổi 8 — bài 2: file này CỐ Ý có lỗi. Đọc README.md cùng thư mục.
"""
import numpy as np


def goc_trung_binh(goc_do: list[float]) -> float:
    """Góc trung bình (độ), kết quả trong (−180, 180]."""
    a = np.asarray(goc_do, np.float64)
    a = (a + 180) % 360 - 180                      # đưa mọi góc về (−180, 180] trước cho chắc
    return float(a.mean())


def do_lech_chuan_goc(goc_do: list[float]) -> float:
    """Độ lệch chuẩn (độ) của các lần đo quanh góc trung bình."""
    a = np.asarray(goc_do, np.float64)
    return float(np.sqrt(np.mean((a - goc_trung_binh(goc_do)) ** 2)))
