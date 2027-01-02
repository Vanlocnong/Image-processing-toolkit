"""Tên trường riêng cho file .json đi kèm RAW (buổi 26).

Máy khác đặt tên trường theo ý họ. Thay vì sửa code, người dùng khai tên trong MỘT file trên máy mình, nằm ngoài thư mục dự án nên không bao giờ
lên GitHub: %LOCALAPPDATA%\\VisionToolkit\\raw_ten_truong.json (biến môi trường VISION_RAW_NAMES đổi được chỗ này). Ví dụ với tên bịa:

    {"nhom": "khung_anh",
     "ten": {"so_cot": "width", "so_hang": "height", "kieu": "pattern", "bit_chua": "bits", "dich_bit": "shift", "thu_tu": "endian",
             "la_raw": {"phai_la": 1}, "ghi_chu": {"bo_qua": ""}, "vung": {"bo_qua": [1, 1, "$width", "$height"]}},
     "gia_tri": {"endian": {"nho_truoc": "little", "lon_truoc": "big"}}}

Mỗi tên ứng với: một trường của chương trình; {"phai_la": x}: khác x thì LỖI, vì chương trình chưa làm việc đó; {"bo_qua": x}: không ảnh hưởng
tới cách đọc, khi ghi file thì ghi x. Có file này thì RAW ghi ra cũng dùng các tên đó, theo đúng thứ tự đó.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path


def names_file() -> Path:
    if os.environ.get("VISION_RAW_NAMES"):
        return Path(os.environ["VISION_RAW_NAMES"])
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / ".local" / "state") / "VisionToolkit" / "raw_ten_truong.json"


@dataclass(frozen=True)
class UserNames:
    names: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)
    group: str = ""


def load_names(fields: set[str]) -> UserNames:
    """fields: những trường chương trình hiểu. Không có file thì trả về bảng trống; file hỏng thì LỖI, không âm thầm bỏ qua."""
    p = names_file()
    if not p.is_file():
        return UserNames()
    try:
        d = json.loads(p.read_text(encoding="utf-8-sig"))
        u = UserNames(dict(d["ten"]), {k: dict(v) for k, v in d.get("gia_tri", {}).items()}, str(d.get("nhom", "")))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f"Bảng tên trường {p} hỏng: {exc!r}") from None
    for name, to in u.names.items():
        ok = to in fields if isinstance(to, str) else isinstance(to, dict) and len(to) == 1 and next(iter(to)) in ("phai_la", "bo_qua")
        if not ok:
            raise ValueError(f"Bảng tên trường {p}: {name!r} ứng với {to!r}. Chọn một trong {', '.join(sorted(fields))}, hoặc phai_la, bo_qua")
    return u


def parse(text: str) -> dict:
    """JSON; nếu không phải thì nhận kiểu chép tay, mỗi dòng một mục `tên: giá trị`, thiếu ngoặc kép hay dấu phẩy. Dòng nào lạ thì LỖI."""
    try:
        return json.loads(text)
    except ValueError as exc:
        broken = exc
    out = {}
    for line in text.splitlines():
        s = line.strip()
        if s in ("", "{", "}", "},") or re.fullmatch(r'"?[\w-]+"?\s*:\s*\{?', s):
            continue
        m = re.fullmatch(r'"?([\w-]+)"?\s*:\s*(".*?"|\[[^\[\]]*\]|[\w.+-]+)\s*,?', s)
        if m is None or m[1] in out:
            raise broken
        try:
            out[m[1]] = json.loads(m[2])
        except ValueError:
            if m[2][0] in '"[':
                raise broken from None
            out[m[1]] = m[2]
    if not out:
        raise broken
    return out
