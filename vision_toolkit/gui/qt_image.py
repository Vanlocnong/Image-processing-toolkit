"""Đổi ảnh NumPy ↔ QImage để hiển thị."""
from __future__ import annotations

import numpy as np
from PySide6.QtGui import QImage


def to_display_u8(image: np.ndarray) -> np.ndarray:
    """Ảnh để HIỂN THỊ (không dùng để đo): uint8 giữ nguyên, uint16 kéo min..max về 0..255."""
    if image.dtype == np.uint8:
        return image
    lo, hi = float(image.min()), float(image.max())
    scale = 255.0 / (hi - lo) if hi > lo else 0.0
    return ((image.astype(np.float32) - lo) * scale).round().astype(np.uint8)


def gray_to_qimage(gray: np.ndarray) -> QImage:
    """Ảnh xám uint8 (H, W) → QImage Format_Grayscale8 (bản sao riêng, an toàn khi mảng bị xóa).

    Phải truyền bytesPerLine = số byte mỗi hàng (stride). Không truyền thì Qt tự cho rằng mỗi hàng
    được đệm tới bội số 4 byte: ảnh rộng 321 px sẽ bị đọc lệch dần từng hàng, nhìn như bị xô nghiêng.
    """
    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError("gray_to_qimage cần mảng uint8 2D")
    a = np.ascontiguousarray(gray)
    h, w = a.shape
    # QImage chỉ "mượn" bộ nhớ của mảng NumPy; .copy() để QImage có bộ nhớ riêng.
    return QImage(a.data, w, h, a.strides[0], QImage.Format.Format_Grayscale8).copy()


def qimage_to_gray(img: QImage) -> np.ndarray:
    """Ngược lại (dùng trong test): QImage → mảng uint8 (H, W)."""
    img = img.convertToFormat(QImage.Format.Format_Grayscale8)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    buf = np.frombuffer(img.constBits(), np.uint8, count=bpl * h).reshape(h, bpl)
    return buf[:, :w].copy()
