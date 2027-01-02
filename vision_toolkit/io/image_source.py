"""Nguồn ảnh: đọc ảnh từ file, chạy qua cả thư mục (buổi 15); sau này thêm camera.

    load_gray(path)          một file → ảnh xám 2D
    list_images(folder)      các file ảnh trong thư mục, theo thứ tự người đọc mong đợi (anh_2 trước anh_10)
    ImageSource              giao diện chung "cho tôi ảnh kế tiếp": lặp ra từng Frame
    FolderSource(folder)     ImageSource đọc từ thư mục

Vì sao cần ImageSource thay vì truyền thẳng danh sách file: phần chạy hàng loạt (core/batch.py) chỉ biết "lặp qua Frame".
Khi có camera, viết CameraSource trả Frame là dùng được ngay, không phải sửa phần chạy và phần ghi kết quả.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .raw_file import RAW_EXTS, is_raw, load_raw_gray

IMAGE_EXTS = {".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg"} | RAW_EXTS


@dataclass
class Frame:
    """Một lần lấy ảnh. Lấy lỗi thì image = None và error nói lý do: nguồn KHÔNG ném lỗi, để một file hỏng
    không làm dừng cả lô, nhưng cũng không bị bỏ qua im lặng."""
    name: str
    image: np.ndarray | None = None
    path: Path | None = None
    error: str = ""
    from_raw: bool = False                # file RAW: ảnh đã được đổi sang xám theo cấu hình đi kèm (buổi 26)


class ImageSource(ABC):
    """Lặp ra từng Frame. `total` = số ảnh sẽ có (camera chạy liên tục thì None)."""

    description: str = ""

    @property
    @abstractmethod
    def total(self) -> int | None:
        """Tổng số ảnh, None nếu không biết trước."""

    @abstractmethod
    def __iter__(self) -> Iterator[Frame]:
        ...


def natural_key(path: str | Path) -> list:
    """Khóa sắp xếp coi cụm chữ số là số: anh_2 < anh_10. Sắp theo chữ thường thì "10" < "2" vì so từng ký tự."""
    name = Path(path).name
    return [(0, int(s), "") if s.isdecimal() else (1, 0, s.lower()) for s in re.split(r"(\d+)", name) if s] + [(2, 0, name)]


def list_images(folder: str | Path) -> list[Path]:
    """File ảnh nằm ngay trong thư mục (không vào thư mục con), theo thứ tự tự nhiên."""
    return sorted((f for f in Path(folder).iterdir() if f.suffix.lower() in IMAGE_EXTS and f.is_file()),
                  key=natural_key)


class FolderSource(ImageSource):
    """Danh sách file được chốt lúc tạo: ảnh chép thêm vào giữa chừng không làm đổi lô đang chạy.
    Ảnh chỉ được đọc khi tới lượt (không nạp hết vào RAM)."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục: {self.folder}")
        self.files = list_images(self.folder)
        if not self.files:
            raise ValueError(f"Thư mục không có ảnh ({', '.join(sorted(IMAGE_EXTS))}): {self.folder}")
        self.description = str(self.folder.resolve())

    @property
    def total(self) -> int:
        return len(self.files)

    def __iter__(self) -> Iterator[Frame]:
        for f in self.files:
            try:
                yield Frame(f.name, load_gray(f), f, from_raw=is_raw(f))
            except (OSError, ValueError, TypeError, cv2.error) as exc:
                yield Frame(f.name, None, f, f"Không đọc được ảnh: {exc}")


def load_gray(path: str | Path) -> np.ndarray:
    """Đọc ảnh thành ảnh xám 2D, giữ nguyên độ sâu bit (uint8 hoặc uint16).

    Không dùng cv2.imread(path): trên Windows nó không mở được đường dẫn có dấu tiếng Việt
    hay ký tự Unicode (vd. D:\\Ảnh mẫu\\a.png) và chỉ trả về None, không báo lỗi.
    Cách an toàn: NumPy đọc bytes của file (Python lo phần Unicode), rồi cv2.imdecode giải mã.

    File không tồn tại (hoặc là thư mục): FileNotFoundError. File hỏng / không phải ảnh: ValueError.
    File .raw (buổi 26) được đổi sang xám theo file cấu hình .json đi kèm (io/raw_file.py), 8 bit trừ khi cấu hình ghi gray_bits = 16.
    Ảnh Bayer cất trong PNG / TIFF / BMP thì trả về nguyên như vậy: không có gì trong file nói rằng nó là Bayer.
    Ảnh màu được đổi sang xám (cv2 dùng Y = 0.299R + 0.587G + 0.114B). Kênh alpha bị bỏ.
    """
    path = Path(path)
    if not path.is_file():
        # Tự báo bằng tiếng Việt, kèm đường dẫn tuyệt đối: lỗi hay gặp là chạy lệnh từ sai thư mục
        # nên đường dẫn tương đối trỏ đi chỗ khác.
        raise FileNotFoundError(f"Không tìm thấy file ảnh: {path} (đường dẫn đầy đủ: {path.resolve()})")
    if is_raw(path):
        return load_raw_gray(path)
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
