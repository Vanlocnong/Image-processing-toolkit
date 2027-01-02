"""ImageConvertTool — ảnh Bayer một kênh ↔ ảnh xám (buổi 26). Tương đương CogImageConvertTool của VisionPro, phần ảnh Bayer.

Cảm biến màu chỉ đo MỘT màu ở mỗi pixel, vì mỗi pixel nằm dưới một kính lọc R, G hoặc B. Bốn chữ của kiểu Bayer là ô 2×2 ở góc trên trái:

    RGGB: R G    BGGR: B G    GBRG: G B    GRBG: G R
          G B          G R          R G          B G

Coi thẳng ảnh Bayer là ảnh xám thì vùng có màu thành bàn cờ: hai pixel cạnh nhau sáng khác nhau vì khác kính lọc, không phải vì vật.

    Bayer → xám   1. trừ mức đen  2. nhân cân bằng trắng  3. nội suy hai màu còn thiếu  4. xám = 0.299 R + 0.587 G + 0.114 B  5. đổi số bit
    xám → Bayer   làm ngược bước 5, 2, 1. Mỗi pixel nhận đúng mức xám của nó, coi vật là xám trung tính (R = G = B).

Bayer → xám là phép MẤT thông tin (ba số gộp thành một). Vì vậy xám → Bayer KHÔNG khôi phục được màu gốc: kết quả là ảnh mà một cảm biến Bayer
sẽ chụp được nếu vật không có màu.

Bước 3 có bốn cách (tham số method), đánh đổi giữa độ nét, răng cưa ở cạnh và giả định về màu:
    edge_aware   nội suy DỌC theo cạnh chứ không cắt ngang cạnh (kiểu Hamilton–Adams). Mặc định
    bilinear     trung bình các pixel cùng màu xung quanh: đơn giản, nhưng làm nhòe ảnh, MTF50 tụt 13 tới 30 % (scripts/validate_bayer.py)
    green        chỉ lấy kênh lục: không lẫn sắc sai giữa các màu; cũng nhòe, và cạnh đỏ / lam thuần thì gần như không thấy
    neutral      không nội suy: chỉ đúng khi vật KHÔNG có màu và cân bằng trắng đúng (chart đen trắng). Giữ trọn độ nét, nên dùng khi đo MTF

Kích thước ảnh giữ nguyên ở mọi cách, nên tọa độ ROI không đổi.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from ..core.params import Param
from ..core.terminals import IMAGE, NUMBER, Terminal
from ..core.tool import Tool, ToolResult

PATTERNS = ("RGGB", "BGGR", "GBRG", "GRBG")
TO_GRAY, TO_BAYER = "bayer_to_gray", "gray_to_bayer"
METHODS = ("edge_aware", "bilinear", "green", "neutral")
LUMA = {"R": 0.299, "G": 0.587, "B": 0.114}              # cùng hệ số với load_gray khi đọc ảnh màu
MISMATCH_WARN = 8.0                                      # %, hai nửa lục của cảm biến thật chỉ lệch nhau vài %

_K_GREEN = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
_K_COLOR = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4


def check_pattern(pattern: str) -> str:
    if pattern not in PATTERNS:
        raise ValueError(f"Kiểu Bayer {pattern!r} không có. Chọn: {', '.join(PATTERNS)}")
    return pattern


def sites(pattern: str) -> list[tuple[str, int, int]]:
    """(màu, hàng, cột) của bốn pixel trong ô 2×2. Mọi pixel cùng loại: image[hàng::2, cột::2]."""
    return [(c, i // 2, i % 2) for i, c in enumerate(check_pattern(pattern))]


def _filter(a: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    # REFLECT_101 (gương không lặp pixel mép) giữ đúng chẵn / lẻ nên ngoài mép vẫn đúng kiểu Bayer; gương thường thì lệch một pixel và sai màu
    return cv2.filter2D(a, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT_101)


def _only(m: np.ndarray, pattern: str, color: str) -> np.ndarray:
    """Ảnh chỉ còn các pixel của một màu, chỗ khác bằng 0."""
    out = np.zeros_like(m)
    for c, r, k in sites(pattern):
        if c == color:
            out[r::2, k::2] = m[r::2, k::2]
    return out


def _green_along_edges(m: np.ndarray, pattern: str) -> np.ndarray:
    """Kênh lục ở chỗ pixel đỏ / lam. Đo xem ngang hay dọc thay đổi ít hơn rồi chỉ lấy trung bình theo chiều đó, nên không trộn hai phía của cạnh.
    Phần (2C − C trái − C phải) / 4 là độ cong của chính kênh đỏ / lam ở đó: chi tiết sáng tối gần như giống nhau ở mọi màu."""
    def along(k1, k2):
        mean = _filter(m, np.array(k1, np.float32) / 2)
        curve = _filter(m, np.array(k2, np.float32))
        return mean, curve
    gh, ch = along([[1, 0, 1]], [[-1, 0, 2, 0, -1]])
    gv, cv = along([[1], [0], [1]], [[-1], [0], [2], [0], [-1]])
    dh = np.abs(_filter(m, np.array([[-1, 0, 1]], np.float32))) + np.abs(ch)
    dv = np.abs(_filter(m, np.array([[-1], [0], [1]], np.float32))) + np.abs(cv)
    horizontal, vertical = gh + ch / 4, gv + cv / 4
    g = np.where(dh < dv, horizontal, np.where(dv < dh, vertical, (horizontal + vertical) / 2))
    for c, r, k in sites(pattern):
        if c == "G":
            g[r::2, k::2] = m[r::2, k::2]
    return g


def demosaic(mosaic: np.ndarray, pattern: str, method: str = "edge_aware") -> dict[str, np.ndarray]:
    """Ảnh Bayer → ba kênh đủ pixel {"R", "G", "B"} (float32). method: "edge_aware" hoặc "bilinear"."""
    m = mosaic.astype(np.float32)
    if method == "bilinear":
        return {"G": _filter(_only(m, pattern, "G"), _K_GREEN), **{c: _filter(_only(m, pattern, c), _K_COLOR) for c in "RB"}}
    g = _green_along_edges(m, pattern)
    # nội suy HIỆU màu (R − G) thay vì R: hiệu đổi chậm hơn nhiều, kể cả ngay tại cạnh
    return {"G": g, **{c: g + _filter(_only(m - g, pattern, c), _K_COLOR) for c in "RB"}}


def container_bits(image: np.ndarray, bits: int | None) -> int:
    """Số bit thật của ảnh Bayer. Cảm biến 10 bit được cất trong số 16 bit, nên kiểu của mảng không nói lên mức trắng."""
    room = 8 if image.dtype == np.uint8 else 16
    if bits is None:
        return room
    if bits > room:
        raise ValueError(f"Ảnh {room} bit không thể chứa dữ liệu {bits} bit")
    return bits


def _levels(bits: int, black: float) -> tuple[float, float]:
    white = float((1 << bits) - 1)
    if black >= white:
        raise ValueError(f"Mức đen {black:g} phải nhỏ hơn mức trắng {white:g} của ảnh {bits} bit")
    return white, white - black


def _store(x: np.ndarray, bits: int) -> np.ndarray:
    return np.clip(np.rint(x), 0, (1 << bits) - 1).astype(np.uint8 if bits == 8 else np.uint16)


def bayer_to_gray(mosaic: np.ndarray, pattern: str | None, *, method: str = "edge_aware", bits: int | None = None, black_level: float = 0.0,
                  gain_r: float = 1.0, gain_b: float = 1.0, gray_bits: int = 8) -> tuple[np.ndarray, dict]:
    """(ảnh xám, số đo). pattern = None: cảm biến đen trắng, chỉ trừ mức đen và đổi số bit."""
    if mosaic.ndim != 2 or min(mosaic.shape) < 4:
        raise ValueError(f"Ảnh Bayer phải có một kênh và ít nhất 4×4 pixel, nhận {mosaic.shape}")
    if method not in METHODS:
        raise ValueError(f"Cách đổi {method!r} không có. Chọn: {METHODS}")
    bits = container_bits(mosaic, bits)
    white, span = _levels(bits, black_level)
    top = int(mosaic.max())
    if top > white:
        raise ValueError(f"Ảnh có mức {top}, vượt mức trắng {white:g} của {bits} bit: sai số bit, hoặc dữ liệu nằm ở các bit cao")
    info = {"clipped_pct": 100.0 * float(np.count_nonzero(mosaic == white)) / mosaic.size}
    m = mosaic.astype(np.float32) - black_level
    if pattern is None:
        gray = m
    else:
        means = [(c, float(m[r::2, k::2].mean())) for c, r, k in sites(pattern)]
        g1, g2 = (v for c, v in means if c == "G")
        by = dict(means)
        info |= {"mean_r": by["R"], "mean_g": (g1 + g2) / 2, "mean_b": by["B"],
                 "green_mismatch": 200.0 * abs(g1 - g2) / (g1 + g2) if g1 + g2 > 0 else 0.0}
        for c, r, k in sites(pattern):
            gain = {"R": gain_r, "B": gain_b}.get(c, 1.0)
            if gain != 1.0:
                m[r::2, k::2] *= gain
        if method == "neutral":
            gray = m
        elif method == "green":
            gray = _filter(_only(m, pattern, "G"), _K_GREEN)
        else:
            rgb = demosaic(m, pattern, method)
            gray = sum(LUMA[c] * rgb[c] for c in "RGB")
    return _store(gray * (((1 << gray_bits) - 1) / span), gray_bits), info


def gray_to_bayer(gray: np.ndarray, pattern: str | None, *, bits: int | None = None, black_level: float = 0.0, gain_r: float = 1.0,
                  gain_b: float = 1.0) -> tuple[np.ndarray, dict]:
    """(ảnh Bayer, số đo). Dữ liệu nằm ở các bit thấp: ảnh 10 bit có mức 0..1023 trong số 16 bit. pattern = None: RAW đen trắng."""
    full = 255.0 if gray.dtype == np.uint8 else 65535.0
    bits = bits or (8 if gray.dtype == np.uint8 else 16)
    white, span = _levels(bits, black_level)
    m = gray.astype(np.float32) * (span / full)
    for c, r, k in sites(pattern) if pattern else ():
        m[r::2, k::2] /= {"R": gain_r, "B": gain_b}.get(c, 1.0)
    m += black_level
    return _store(m, bits), {"clipped_pct": 100.0 * float(np.count_nonzero(m > white + 0.5)) / m.size}


class ImageConvertTool(Tool):
    """Trong job: các bước nhìn ảnh nằm DƯỚI bước này nhận ảnh đã đổi, bước nằm trên vẫn nhận ảnh gốc (core/pipeline.py)."""
    name = "ImageConvert"
    changes_image = True
    PARAMS = (
        Param("direction", "choice", TO_GRAY, label="Chiều đổi", choices=(TO_GRAY, TO_BAYER),
              tooltip="bayer_to_gray: ảnh Bayer → ảnh xám. gray_to_bayer: ảnh xám → ảnh Bayer (không khôi phục được màu)"),
        Param("pattern", "choice", "RGGB", label="Kiểu Bayer", choices=PATTERNS, tooltip="Màu của ô 2×2 ở góc trên trái ảnh, đọc theo hàng"),
        Param("method", "choice", "edge_aware", label="Cách nội suy", choices=METHODS, used_when=("direction", TO_GRAY),
              tooltip="edge_aware: theo cạnh, mặc định. bilinear: trung bình, làm nhòe ảnh. green: chỉ kênh lục, cũng nhòe.\n"
                      "neutral: không nội suy, chỉ cho vật không màu (chart đen trắng) và cân bằng trắng đúng"),
        Param("bits", "int", None, label="Số bit của ảnh Bayer", minimum=7, maximum=16, optional=True, none_text="Theo kiểu ảnh",
              tooltip="Cảm biến 10 bit cất trong ảnh 16 bit thì gõ 10. Theo kiểu ảnh: 8 hoặc 16"),
        Param("black_level", "float", 0.0, label="Mức đen", minimum=0, maximum=65535, decimals=1,
              tooltip="Giá trị cảm biến trả về khi không có ánh sáng, theo thang của ảnh Bayer"),
        Param("gain_r", "float", 1.0, label="Hệ số kênh đỏ", minimum=0.05, maximum=20, step=0.05, decimals=3,
              tooltip="Cân bằng trắng: mean_g / mean_r đo trên một vùng xám trung tính"),
        Param("gain_b", "float", 1.0, label="Hệ số kênh lam", minimum=0.05, maximum=20, step=0.05, decimals=3,
              tooltip="Cân bằng trắng: mean_g / mean_b đo trên một vùng xám trung tính"),
        Param("gray_bits", "choice", 8, label="Số bit của ảnh xám", choices=(8, 16), used_when=("direction", TO_GRAY),
              tooltip="8: ngưỡng và tương phản của các tool khác giữ thang 0..255. 16: giữ trọn độ mịn của RAW, thang 0..65535"),
    )
    OUTPUTS = (Terminal("image", IMAGE, "Ảnh xám", tip="Mọi tool nhìn ảnh nằm dưới bước này nhận ảnh này"),
               Terminal("mean_r", NUMBER, tip="Trung bình kênh đỏ, đã trừ mức đen, chưa nhân cân bằng trắng"),
               Terminal("mean_g", NUMBER, tip="Trung bình kênh lục"), Terminal("mean_b", NUMBER, tip="Trung bình kênh lam"),
               Terminal("green_mismatch", NUMBER, "Hai nửa lục lệch", "%", "Lớn thì có thể đã chọn sai kiểu Bayer"),
               Terminal("clipped_pct", NUMBER, "Pixel bão hòa", "%", "Phần pixel ở mức trắng: ở đó số đo không còn đúng"))

    @property
    def wants_bayer(self) -> bool:
        return self.direction == TO_GRAY

    def _configure(self):
        if self.bits is not None:
            _levels(self.bits, self.black_level)

    def check_roi(self, roi):
        if roi is not None:
            raise TypeError("ImageConvert đổi cả ảnh, không nhận ROI")

    def outputs(self, field=None):
        if self.direction == TO_BAYER:
            return replace(self.OUTPUTS[0], label="Ảnh Bayer"), self.OUTPUTS[-1]
        return self.OUTPUTS

    def _process(self, image, roi):
        if self.direction == TO_BAYER:
            out, info = gray_to_bayer(image, self.pattern, bits=self.bits, black_level=self.black_level, gain_r=self.gain_r, gain_b=self.gain_b)
            return ToolResult(self.name, values=info, image=out)
        out, info = bayer_to_gray(image, self.pattern, method=self.method, bits=self.bits, black_level=self.black_level,
                                  gain_r=self.gain_r, gain_b=self.gain_b, gray_bits=self.gray_bits)
        bad = info["green_mismatch"] > MISMATCH_WARN
        return ToolResult(self.name, values=info, image=out,
                          message=f"Hai nửa kênh lục lệch nhau {info['green_mismatch']:.0f} %: kiểm tra lại kiểu Bayer" if bad else "")
