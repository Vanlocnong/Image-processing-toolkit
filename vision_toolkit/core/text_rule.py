"""Mẫu chuỗi (buổi 24): chuỗi đọc được phải có dạng nào. Dùng chung cho CodeReader và Ocr.

    #   một chữ số            @   một chữ cái in hoa A–Z        ?   một ký tự bất kỳ
    *   đoạn bất kỳ, kể cả rỗng                                 \\   ký tự đứng sau nó là chính nó, vd. \\# là dấu #
    ký tự khác: phải đúng y như vậy

    "SN-##@#####"  khớp "SN-24A01234", không khớp "SN-2401234" (thiếu chữ cái) hay "SN-24A0123" (thiếu một số)

Vì sao không dùng thẳng regex: người đặt job thường chỉ cần đếm số và chữ. Regex mạnh hơn nhưng gõ sai một dấu thì vẫn chạy và khớp nhầm.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

DIGITS = "0123456789"
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_CLASS = {"#": (DIGITS, "[0-9]"), "@": (UPPER, "[A-Z]"), "?": (None, "."), "*": (None, ".*")}
HELP = "# = một chữ số · @ = một chữ in hoa · ? = một ký tự bất kỳ · * = đoạn bất kỳ · ký tự khác phải đúng y vậy (\\# = dấu #)"


@dataclass(frozen=True)
class TextRule:
    pattern: str
    regex: re.Pattern
    slots: tuple[str | None, ...] | None      # từng vị trí: các ký tự được phép (None = bất kỳ); slots = None khi có *, không biết trước số ký tự

    def matches(self, text: str) -> bool:
        return self.regex.fullmatch(text) is not None


@lru_cache(maxsize=64)
def compile_rule(pattern: str) -> TextRule:
    """ValueError nếu mẫu viết dở dang."""
    regex, slots, fixed, i = "", [], True, 0
    while i < len(pattern):
        c = pattern[i]
        if c == "\\":
            i += 1
            if i == len(pattern):
                raise ValueError("Mẫu chuỗi kết thúc bằng dấu \\: sau nó phải có một ký tự")
            regex += re.escape(pattern[i])
            slots.append(None)
        elif c in _CLASS:
            allowed, piece = _CLASS[c]
            regex += piece
            slots.append(allowed)
            fixed = fixed and c != "*"
        else:
            regex += re.escape(c)
            slots.append(None)               # KHÔNG ép về đúng ký tự này: ép thì ảnh in sai cũng đọc thành đúng
        i += 1
    return TextRule(pattern, re.compile(regex, re.DOTALL), tuple(slots) if fixed else None)


def short(text: str, n: int = 32) -> str:
    """Chuỗi dài rút gọn để hiện trên ảnh và trên cây; giữ hai đầu vì số sê-ri hay khác nhau ở cuối."""
    return text if len(text) <= n else f"{text[:n // 2]}…{text[-(n - n // 2 - 1):]}"
