"""Ảnh tự sinh cho test: cạnh và thanh sáng ở vị trí lẻ bất kỳ, theo đúng thứ tự vật lý của camera.

    cạnh lý tưởng ─▶ ống kính làm mờ (PSF Gauss, liên tục) ─▶ pixel tích phân ─▶ nhiễu ─▶ làm tròn

Thứ tự này quan trọng. Nếu lấy mẫu pixel trước rồi mới GaussianBlur thì ảnh ở vị trí lẻ chỉ là
trộn tuyến tính của hai ảnh ở vị trí nguyên; với ảnh kiểu đó parabol 3 điểm cho sai số đúng bằng 0,
tức là test dễ hơn thực tế và giấu mất sai số hệ thống của thuật toán.

Pixel cột c phủ [c − 0.5, c + 0.5]. Tích phân tính bằng công thức nên vị trí cạnh chính xác.
"""
from __future__ import annotations

from math import erf, exp, pi, sqrt

import numpy as np

DARK, LIGHT = 40, 200


def _right_of(edge: float, width: int, blur: float) -> np.ndarray:
    """Phần ánh sáng mỗi pixel nhận được từ nửa mặt phẳng sáng bên phải vị trí edge."""
    borders = np.arange(width + 1) - 0.5 - edge
    if blur == 0:
        integral = np.maximum(borders, 0)
    else:
        # Nguyên hàm của cạnh mờ Φ(u/blur) là blur·(z·Φ(z) + φ(z)), với z = u/blur.
        integral = np.array([blur * (z * 0.5 * (1 + erf(z / sqrt(2))) + exp(-z * z / 2) / sqrt(2 * pi))
                             for z in borders / blur])
    return np.diff(integral)


def _finish(light: np.ndarray, height: int, noise: float, seed: int, dtype) -> np.ndarray:
    img = np.tile(DARK + (LIGHT - DARK) * light, (height, 1))
    if noise > 0:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    if dtype == np.uint16:
        img = img * 256  # cùng cảnh, bước làm tròn nhỏ hơn 256 lần
    return np.clip(np.rint(img), 0, np.iinfo(dtype).max).astype(dtype)


def make_edge(edge_x: float, width=320, height=240, blur=1.0, noise=3.0, seed=0, dtype=np.uint8) -> np.ndarray:
    """Cạnh dọc tối→sáng tại edge_x. blur = sigma của PSF (px)."""
    return _finish(_right_of(edge_x, width, blur), height, noise, seed, dtype)


def make_bars(bars: list[tuple[float, float]], width=320, height=240, blur=1.0, noise=3.0, seed=0,
              dtype=np.uint8) -> np.ndarray:
    """Các thanh sáng dọc (trái, phải) trên nền tối."""
    light = sum(_right_of(a, width, blur) - _right_of(b, width, blur) for a, b in bars)
    return _finish(light, height, noise, seed, dtype)
