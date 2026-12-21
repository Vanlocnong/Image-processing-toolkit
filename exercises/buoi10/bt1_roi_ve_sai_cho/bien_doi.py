"""Phép biến đổi đồng dạng tối giản (bản tự viết cho bài tập, giống Transform2D buổi 10).

Một phép biến đổi là bộ ba (tx, ty, goc_do):   p' = R(goc)·p + t
Góc > 0 = thuận chiều kim đồng hồ trên màn hình (trục y hướng xuống), như mọi nơi trong dự án.

Dùng trong Fixture: vật lúc train ở tọa độ p, lúc chạy ở p' = T(p). Muốn đổi một điểm đo được trên ảnh
mới VỀ hệ tọa độ lúc train (để so với dung sai đã đặt), ta dùng phép NGƯỢC: p = T⁻¹(p').
"""
import math


def ap_dung(T, x, y):
    """Biến đổi điểm (x, y) bằng T = (tx, ty, goc_do)."""
    tx, ty, goc = T
    a = math.radians(goc)
    c, s = math.cos(a), math.sin(a)
    return c * x - s * y + tx, s * x + c * y + ty


def nghich_dao(T):
    """Phép ngược của T: nghich_dao(T) áp lên T(p) phải trả lại đúng p."""
    # LỜI GIẢI: p' = R·p + t  ⇒  p = R(−θ)·(p' − t) = R(−θ)·p' − R(−θ)·t.
    # Phần dời của phép ngược là −R(−θ)·t (vector t cũng phải xoay ngược), không phải −t.
    tx, ty, goc = T
    rx, ry = ap_dung((0.0, 0.0, -goc), tx, ty)
    return (-rx, -ry, -goc)
