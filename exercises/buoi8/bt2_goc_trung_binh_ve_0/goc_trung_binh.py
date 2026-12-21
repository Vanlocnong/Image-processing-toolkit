"""Góc trung bình của nhiều lần đo (vd 5 ảnh chụp liên tiếp cùng một vật) để kiểm tra độ lặp lại.

THỬ THÁCH buổi 8 — bài 2: file này CỐ Ý có lỗi. Đọc README.md cùng thư mục.
"""
import numpy as np


def goc_trung_binh(goc_do: list[float]) -> float:
    """Góc trung bình (độ), kết quả trong (−180, 180]."""
    # LỜI GIẢI: trung bình tròn. Mỗi góc là vector đơn vị (cos, sin); góc của vector trung bình là góc trung bình.
    a = np.deg2rad(np.asarray(goc_do, np.float64))
    m = float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())))
    return 180.0 if m == -180.0 else m


def do_lech_chuan_goc(goc_do: list[float]) -> float:
    """Độ lệch chuẩn (độ) của các lần đo quanh góc trung bình."""
    a = np.asarray(goc_do, np.float64)
    d = (a - goc_trung_binh(goc_do) + 180) % 360 - 180     # LỜI GIẢI: hiệu hai góc cũng là góc ⇒ quấn về (−180, 180]
    return float(np.sqrt(np.mean(d ** 2)))
