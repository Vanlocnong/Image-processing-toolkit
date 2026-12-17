"""Ảnh tự sinh cho test: cạnh và thanh sáng ở vị trí lẻ bất kỳ, theo đúng thứ tự vật lý của camera.

    cạnh lý tưởng ─▶ ống kính làm mờ (PSF Gauss, liên tục) ─▶ pixel tích phân ─▶ nhiễu ─▶ làm tròn

Thứ tự này quan trọng. Nếu lấy mẫu pixel trước rồi mới GaussianBlur thì ảnh ở vị trí lẻ chỉ là
trộn tuyến tính của hai ảnh ở vị trí nguyên; với ảnh kiểu đó parabol 3 điểm cho sai số đúng bằng 0,
tức là test dễ hơn thực tế và giấu mất sai số hệ thống của thuật toán.

Pixel cột c phủ [c − 0.5, c + 0.5]. Tích phân tính bằng công thức nên vị trí cạnh chính xác.
"""
from __future__ import annotations

from math import erf, exp, pi, sqrt

import cv2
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


# --- Cạnh / thanh nghiêng góc bất kỳ ---------------------------------------------------------
#
# Cạnh nghiêng không có công thức tích phân pixel gọn như cạnh dọc, nên làm số theo đúng thứ tự vật lý:
#   1. vẽ cảnh sắc nét trên lưới mịn gấp ss lần (pixel con bị cạnh cắt lấy theo tỉ lệ diện tích)
#   2. làm mờ PSF ở chính lưới mịn đó (σ = blur·ss pixel con)   ← mờ trước, như ống kính
#   3. gộp mỗi khối ss×ss thành 1 pixel (lấy trung bình)          ← rồi mới tích phân pixel
# Kiểm tra trong test: với góc 0 kết quả khớp công thức chính xác của make_edge tới < 0.02 mức xám.

SS = 8


def _render(coverage_fn, width: int, height: int, blur: float, ss: int = SS) -> np.ndarray:
    """coverage_fn(x, y, ss) → phần sáng (0..1) của pixel con tâm (x, y), tọa độ pixel gốc."""
    import cv2  # chỉ cần ở đây; giữ phần trên của file chạy được không có OpenCV

    yy, xx = np.mgrid[0:height * ss, 0:width * ss].astype(np.float64)
    fine = coverage_fn((xx + 0.5) / ss - 0.5, (yy + 0.5) / ss - 0.5, ss)
    if blur > 0:
        fine = cv2.GaussianBlur(fine, (0, 0), blur * ss, borderType=cv2.BORDER_REPLICATE)
    return fine.reshape(height, ss, width, ss).mean(axis=(1, 3))


def _band(d: np.ndarray, a: float, b: float, ss: int) -> np.ndarray:
    """Phần pixel con nằm trong dải a ≤ d ≤ b (d = khoảng cách có dấu, đơn vị px).

    Coi cạnh cắt pixel con như một dốc tuyến tính rộng 1/ss px: đúng tuyệt đối với cạnh song song
    trục, gần đúng (sai ≪ 1/ss²) với cạnh nghiêng, và sai số này bị bước làm mờ xóa gần hết.
    """
    return np.clip((d - a) * ss + 0.5, 0, 1) - np.clip((d - b) * ss + 0.5, 0, 1)


def make_slanted_bars(bars: list[tuple[float, float]], angle_deg: float, center=None, width=320, height=240,
                      blur=1.0, noise=3.0, seed=0, dtype=np.uint8) -> np.ndarray:
    """Các thanh sáng nghiêng trên nền tối.

    Đo dọc pháp tuyến n = (cos a, sin a), cùng quy ước góc với RotatedRectROI: d = (P − center)·n.
    Mỗi thanh (a, b) là dải a ≤ d ≤ b. Vì vậy RotatedRectROI(center, ..., angle_deg) quét đúng theo n
    và cạnh nằm ở pos = a và pos = b.
    """
    cx, cy = center if center is not None else ((width - 1) / 2, (height - 1) / 2)
    t = np.deg2rad(angle_deg)

    def coverage(x, y, ss):
        d = (x - cx) * np.cos(t) + (y - cy) * np.sin(t)
        return sum(_band(d, a, b, ss) for a, b in bars)
    return _finish_2d(_render(coverage, width, height, blur), noise, seed, dtype)


def make_slanted_edge(angle_deg: float, offset=0.0, center=None, **kw) -> np.ndarray:
    """Cạnh tối→sáng nghiêng: sáng ở phía d > offset (theo pháp tuyến n như make_slanted_bars)."""
    return make_slanted_bars([(offset, 1e6)], angle_deg, center, **kw)


def _finish_2d(light: np.ndarray, noise: float, seed: int, dtype) -> np.ndarray:
    img = DARK + (LIGHT - DARK) * light
    if noise > 0:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    if dtype == np.uint16:
        img = img * 256
    return np.clip(np.rint(img), 0, np.iinfo(dtype).max).astype(dtype)


# --- Blob: đĩa, elip xoay, vành khuyên ở vị trí lẻ (buổi 6) ------------------------------------
#
# Diện tích thật biết chính xác bằng công thức (πr², πab, π(R² − r²)). Làm mờ không đổi tổng ánh sáng,
# nên Σ (I − nền)/(vật − nền) trên cả ảnh vẫn bằng diện tích thật: đó là đích của đo diện tích "mềm".

def _ellipse_coverage(x, y, cx, cy, a, b, angle_deg, ss):
    """Phần pixel con nằm trong elip bán trục a (dọc góc angle_deg), b. Khoảng cách có dấu gần đúng
    bằng (1 − ρ)·bán trục theo hướng đó, đủ để khử răng cưa ở mức 1/ss px."""
    t = np.deg2rad(angle_deg)
    dx, dy = x - cx, y - cy
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    rho = np.sqrt((u / a) ** 2 + (v / b) ** 2)
    phi = np.arctan2(v / b, u / a)
    radius = np.hypot(a * np.cos(phi), b * np.sin(phi))
    return np.clip((1 - rho) * radius * ss + 0.5, 0, 1)


def make_blobs(shapes: list[dict], width=320, height=240, blur=1.0, noise=3.0, seed=0, dtype=np.uint8,
               dark_on_light=False) -> np.ndarray:
    """Các vật sáng trên nền tối (dark_on_light=True: đảo lại). Mỗi shape là dict:
        {"kind": "disc", "cx", "cy", "r"}
        {"kind": "ellipse", "cx", "cy", "a", "b", "angle"}
        {"kind": "ring", "cx", "cy", "r_in", "r_out"}            (vòng đệm: blob có 1 lỗ)
    """
    def coverage(x, y, ss):
        light = np.zeros_like(x)
        for s in shapes:
            if s["kind"] == "disc":
                c = np.clip((s["r"] - np.hypot(x - s["cx"], y - s["cy"])) * ss + 0.5, 0, 1)
            elif s["kind"] == "ellipse":
                c = _ellipse_coverage(x, y, s["cx"], s["cy"], s["a"], s["b"], s.get("angle", 0.0), ss)
            elif s["kind"] == "ring":
                d = np.hypot(x - s["cx"], y - s["cy"])
                c = _band(d, s["r_in"], s["r_out"], ss)
            else:
                raise ValueError(s["kind"])
            light = np.maximum(light, c)
        return 1 - light if dark_on_light else light
    return _finish_2d(_render(coverage, width, height, blur), noise, seed, dtype)


def shape_area(s: dict) -> float:
    if s["kind"] == "disc":
        return float(np.pi * s["r"] ** 2)
    if s["kind"] == "ellipse":
        return float(np.pi * s["a"] * s["b"])
    return float(np.pi * (s["r_out"] ** 2 - s["r_in"] ** 2))


def fourier_shift(image: np.ndarray, dx: float, dy: float, pad: int = 64) -> np.ndarray:
    """Dịch ảnh THẬT đi (dx, dy) pixel lẻ, trả về float64 (chưa làm tròn). Dùng để kiểm chứng trên ảnh thật.

    Ảnh thật không có ground truth vị trí tuyệt đối, nhưng có thể có ground truth TƯƠNG ĐỐI: dịch ảnh một
    lượng biết trước rồi xem tool đo ra đúng lượng dịch đó không. Dịch bằng pha Fourier (định lý dịch:
    f(x − d) ⇔ F(k)·e^(−2πi·k·d)) là phép dịch "lý tưởng" cho ảnh giới hạn băng tần, không làm mờ như
    nội suy song tuyến (song tuyến tại 0.5 px = trung bình 2 pixel = một bộ lọc thông thấp).
    Đệm phản xạ `pad` px để chỗ nối vòng (FFT coi ảnh tuần hoàn) nằm ngoài vùng trả về.
    """
    p = np.pad(np.asarray(image, np.float64), pad, mode="reflect")
    fy = np.fft.fftfreq(p.shape[0])[:, None]
    fx = np.fft.fftfreq(p.shape[1])[None, :]
    out = np.real(np.fft.ifft2(np.fft.fft2(p) * np.exp(-2j * np.pi * (fx * dx + fy * dy))))
    return out[pad:-pad, pad:-pad]


def to_uint8(img: np.ndarray, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Thêm nhiễu Gauss rồi làm tròn (rint, không cắt cụt) về uint8."""
    if noise > 0:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def rotate_about(image: np.ndarray, angle_deg: float, center: tuple[float, float],
                 shift: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Xoay ảnh THẬT angle_deg quanh `center` rồi dịch `shift`: điểm center → center + shift. Trả float64.

    angle > 0 = thuận chiều kim đồng hồ trên màn hình (như RotatedRectROI). Ground truth của PatternMatch:
    vật có tâm tại `center` lúc train ⇒ ở ảnh mới tâm = center + shift, góc = angle_deg.
    Nội suy Lanczos 8×8 (gần "lý tưởng" như phép dịch Fourier, ít làm mờ hơn song tuyến/bicubic) và biên
    phản xạ. OpenCV làm tròn vị trí lẻ về 1/32 px ⇒ sai số ground truth ≤ 1/64 px, đủ nhỏ để kiểm 0.1 px.
    """
    a = np.deg2rad(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(center, np.float64)
    t = c + np.asarray(shift, np.float64) - R @ c
    M = np.hstack([R, t[:, None]])
    h, w = image.shape
    return cv2.warpAffine(np.asarray(image, np.float32), M, (w, h), flags=cv2.INTER_LANCZOS4,
                          borderMode=cv2.BORDER_REFLECT).astype(np.float64)
