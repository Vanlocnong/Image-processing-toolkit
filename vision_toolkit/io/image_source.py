"""Đọc ảnh từ file; sau mở rộng camera/ADB."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_gray(path: str | Path) -> np.ndarray:
    """Đọc ảnh thành ảnh xám 2D, giữ nguyên độ sâu bit (uint8 hoặc uint16).

    Không dùng cv2.imread(path): trên Windows nó không mở được đường dẫn có dấu tiếng Việt
    hay ký tự Unicode (vd. D:\\Ảnh mẫu\\a.png) và chỉ trả về None, không báo lỗi.
    Cách an toàn: NumPy đọc bytes của file (Python lo phần Unicode), rồi cv2.imdecode giải mã.

    File không tồn tại (hoặc là thư mục): FileNotFoundError. File hỏng / không phải ảnh: ValueError.
    Ảnh màu được đổi sang xám (cv2 dùng Y = 0.299R + 0.587G + 0.114B). Kênh alpha bị bỏ.
    """
    path = Path(path)
    if not path.is_file():
        # Tự báo bằng tiếng Việt, kèm đường dẫn tuyệt đối: lỗi hay gặp là chạy lệnh từ sai thư mục
        # nên đường dẫn tương đối trỏ đi chỗ khác.
        raise FileNotFoundError(f"Không tìm thấy file ảnh: {path} (đường dẫn đầy đủ: {path.resolve()})")
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    if img.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    if img.dtype not in (np.uint8, np.uint16):
        raise TypeError(f"Chỉ hỗ trợ ảnh 8 hoặc 16 bit, file có kiểu {img.dtype}")
    return img
