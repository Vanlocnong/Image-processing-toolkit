"""Nhớ những đoạn code người dùng đã cho phép chạy (buổi 23), để job của chính mình không bị hỏi lại mỗi lần mở.

Nhớ mã băm SHA-256 của NỘI DUNG code, không nhớ tên file: file cũ mà code bên trong bị sửa thì phải hỏi lại, còn chép job sang thư mục khác thì không.
File nhớ nằm trên máy này (cạnh file log), không nằm trong job: người gửi job không tự đánh dấu "đã tin" thay mình được.
"""
from __future__ import annotations

import hashlib
import json

from . import app_paths


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _known() -> set[str]:
    try:
        data = json.loads(app_paths.trusted_code_file().read_text(encoding="utf-8"))
        return {x for x in data if isinstance(x, str)}
    except (OSError, ValueError, TypeError):
        return set()                                   # mất file nhớ: chỉ bị hỏi lại, không tự cho chạy


def trusted(texts) -> bool:
    return {_digest(t) for t in texts} <= _known()


def remember(texts) -> None:
    known = _known()
    new = known | {_digest(t) for t in texts}
    if new == known:
        return
    path = app_paths.trusted_code_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sorted(new), indent=0), encoding="utf-8")
    except OSError:
        pass                                           # không ghi được thì lần sau hỏi lại
