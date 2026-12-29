"""Mọi câu hỏi "file nằm ở đâu" của viewer, trả lời ở một chỗ (buổi 13).

Hai loại thư mục, khi chạy từ mã nguồn thì trùng nhau, khi đóng gói thành .exe thì KHÁC nhau:

  - tài nguyên đi kèm (ảnh mẫu, job mẫu): chỉ đọc. Bản .exe: thư mục `_internal` cạnh file .exe.
  - thư mục của người dùng (job tự lưu): ghi được. Bản .exe: Documents\\VisionToolkit.

Vì sao phải tách: thư mục chương trình có thể không ghi được (Program Files), và bị thay trọn khi cập nhật
bản mới. Job người dùng lưu vào đó sẽ mất.

PyInstaller đặt sys.frozen = True và sys._MEIPASS = thư mục chứa tài nguyên khi chạy bản đóng gói.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

APP_NAME = "VisionToolkit"


def is_frozen() -> bool:
    """True nếu đang chạy từ bản .exe đã đóng gói, False nếu chạy từ mã nguồn."""
    return bool(getattr(sys, "frozen", False))


def resource_root() -> Path:
    """Gốc của tài nguyên đi kèm: bên trong có samples/ và vision_toolkit/jobs/ (giống cấu trúc dự án)."""
    if is_frozen():
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[2]


def bundled_jobs_dir() -> Path:
    return resource_root() / "vision_toolkit" / "jobs"


def user_jobs_dir() -> Path:
    """Nơi lưu job. Chạy từ mã nguồn: thư mục jobs của dự án (như trước). Bản .exe: Documents\\VisionToolkit\\jobs.

    Hỏi Qt thay vì ghép "Documents" vào thư mục home: OneDrive thường dời Documents đi chỗ khác.
    """
    if not is_frozen():
        return bundled_jobs_dir()
    from PySide6.QtCore import QStandardPaths
    docs = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    return Path(docs or Path.home()) / APP_NAME / "jobs"


def is_sample_job(path: str | Path) -> bool:
    """Job mẫu đi kèm phần mềm (buổi 21): bản .exe là mọi thứ trong gói; mã nguồn là file buoi<số>_… / vidu_… trong thư mục jobs,
    vì ở đó job mẫu nằm chung thư mục với job người dùng tự lưu. Các file mẫu này còn là dữ liệu cho test."""
    p = Path(path).resolve()
    if is_frozen():
        return p.is_relative_to(resource_root().resolve())
    return p.parent == bundled_jobs_dir().resolve() and re.match(r"(buoi\d+|vidu)_", p.name) is not None


def results_dir() -> Path:
    """Nơi ghi kết quả chạy hàng loạt (buổi 15). Mã nguồn: output/ket_qua (git bỏ qua). Bản .exe: Documents."""
    if not is_frozen():
        return resource_root() / "output" / "ket_qua"
    return user_jobs_dir().parent / "ket_qua"


def open_jobs_dir() -> Path:
    """Thư mục hiện ra đầu tiên khi mở job: của người dùng nếu đã có file trong đó, không thì job mẫu."""
    d = user_jobs_dir()
    return d if d.is_dir() and any(d.glob("*.json")) else bundled_jobs_dir()


def log_file() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / ".local" / "state"
    return root / APP_NAME / "viewer.log"


def trusted_code_file() -> Path:
    """Mã băm của những đoạn code người dùng đã cho chạy (buổi 23)."""
    return log_file().parent / "code_da_cho_phep.json"


def resolve_image(ref: str | Path | None) -> Path | None:
    """Đường dẫn ảnh ghi trong file job → đường dẫn thật. Tương đối thì tính từ gốc tài nguyên, KHÔNG từ thư mục
    hiện tại: bấm đúp .exe thì thư mục hiện tại là bất kỳ."""
    if not ref:
        return None
    p = Path(ref)
    return p if p.is_absolute() else resource_root() / p


def image_ref(path: str | Path | None) -> str | None:
    """Ngược lại: đường dẫn để ghi vào file job. Ảnh mẫu đi kèm thì ghi tương đối để file dùng được trên máy khác."""
    if path is None:
        return None
    try:
        return Path(path).resolve().relative_to(resource_root().resolve()).as_posix()
    except ValueError:
        return str(path)
