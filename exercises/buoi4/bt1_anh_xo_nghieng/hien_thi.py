"""THỬ THÁCH 1 — file này CỐ Ý có bug. Xem README.md cùng thư mục."""
import numpy as np
from PySide6.QtGui import QImage


def _ban_sao_an_toan(gray: np.ndarray) -> np.ndarray:
    """Phần hạ tầng bài tập, KHÔNG chứa bug: bản sao liền mạch, có thêm byte đệm ở cuối
    để bản lỗi bên dưới không đọc tràn ra ngoài vùng nhớ của mảng (tránh treo/crash)."""
    h, w = gray.shape
    buf = np.zeros(h * (w + 4) + 64, np.uint8)
    a = buf[:h * w].reshape(h, w)
    a[:] = gray
    return a


def gray_to_qimage(gray: np.ndarray) -> QImage:
    """Ảnh xám uint8 (H, W) → QImage để hiển thị."""
    a = _ban_sao_an_toan(gray)
    h, w = a.shape
    # LỜI GIẢI: nói rõ số byte mỗi hàng (a.strides[0]); không có nó Qt tự làm tròn mỗi hàng lên bội của 4 byte.
    return QImage(a.data, w, h, a.strides[0], QImage.Format.Format_Grayscale8).copy()
