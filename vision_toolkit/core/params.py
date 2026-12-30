"""Param — mô tả một tham số của Tool, đủ để KIỂM TRA giá trị và để GUI tự dựng ô nhập (buổi 10).

Vì sao cần: trước buổi 10, mỗi tham số được "khai báo" ở hai nơi:
    1. Tool.__init__ : giá trị mặc định + một loạt `if ... raise ValueError` tự viết tay
    2. gui/tool_registry.py : Param(...) lặp lại tên, mặc định, khoảng cho phép, để viewer dựng form
Hai nơi lệch nhau là chuyện sớm muộn (đã xảy ra: PatternMatch angle mặc định 0..0 ở Tool, −180..180 ở viewer,
inlier_tol "> 0" ở Tool nhưng "≥ 0.01" ở viewer). Giờ mỗi Tool khai báo PARAMS một lần, mọi nơi khác đọc từ đó:

    Tool.PARAMS ──▶ Tool.__init__ / set_params : kiểm tra + ép kiểu (validate)
               ├──▶ viewer                     : tự dựng ô nhập (label, step, tooltip...)
               └──▶ to_dict / from_dict        : lưu / nạp file JSON (job sau này)

Đây đúng là cách VisionPro làm: mỗi tool có danh sách "property" có kiểu + khoảng hợp lệ, và edit control
của tool chỉ là một cái form đọc danh sách đó.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

KINDS = ("choice", "float", "int", "bool", "text")
MAX_TEXT = 500


@dataclass(frozen=True)
class Param:
    """Một tham số.

    kind       "choice" (chọn trong `choices`), "float", "int", "bool", "text" (buổi 24; rỗng = không dùng)
    default    giá trị mặc định (None được nếu optional)
    minimum, maximum   khoảng hợp lệ của số (cả hai đầu được phép)
    optional   cho phép None = "không dùng / tự động". Khi đó GUI hiện chữ `none_text` ở giá trị `minimum`,
               nên với tham số optional, `minimum` là "chỗ của None" và giá trị thật phải LỚN HƠN minimum.
    hidden     không hiện trên viewer (tham số kỹ thuật: seed, số vòng RANSAC...), vẫn lưu vào JSON.
    used_when  (tên tham số khác, giá trị): chỉ có tác dụng khi tham số kia mang giá trị đó. Nối số đo vào một tham số đang
               không có tác dụng thì bị từ chối (buổi 22): dây có mà không ăn thua gì là thứ khó tìm nhất.
    label, tooltip, step, decimals, none_text : chỉ dùng cho GUI.
    """
    name: str
    kind: str
    default: Any
    label: str = ""
    choices: tuple = ()
    minimum: float = -math.inf
    maximum: float = math.inf
    optional: bool = False
    hidden: bool = False
    step: float = 1
    decimals: int = 2
    tooltip: str = ""
    none_text: str = "Không dùng"
    used_when: tuple = ()

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Param {self.name}: kind phải là một trong {KINDS}")
        if self.kind == "choice" and not self.choices:
            raise ValueError(f"Param {self.name}: kind 'choice' cần choices")
        # Mặc định cũng phải hợp lệ: bắt lỗi khai báo ngay khi import module, không đợi tới lúc chạy.
        self.validate(self.default)

    @property
    def linkable(self) -> bool:
        """Nhận được số đo từ bước khác (buổi 22)."""
        return self.kind in ("float", "int") and not self.hidden

    def validate(self, value: Any) -> Any:
        """Kiểm tra + ép kiểu. Trả về giá trị đã chuẩn hóa, sai thì ValueError (thông báo có tên tham số).

        Ép kiểu để nhận được giá trị từ nhiều nguồn: ô chọn của GUI trả về chữ "8", JSON trả về 5.0 cho số nguyên...
        """
        n = self.name
        if value is None:
            if self.optional:
                return None
            raise ValueError(f"{n} không được để trống (None)")

        if self.kind == "bool":
            if isinstance(value, (bool, int)) and value in (0, 1):
                return bool(value)
            raise ValueError(f"{n} phải là True/False, nhận được {value!r}")

        if self.kind == "choice":
            for c in self.choices:                    # so cả dạng chữ: "8" khớp 8
                if value == c or str(value) == str(c):
                    return c
            raise ValueError(f"{n} phải là một trong {self.choices}, nhận được {value!r}")

        if self.kind == "text":
            if not isinstance(value, str) or len(value) > MAX_TEXT:
                raise ValueError(f"{n} phải là một chuỗi không quá {MAX_TEXT} ký tự")
            return value

        # số
        if isinstance(value, bool):                   # bool là lớp con của int trong Python: chặn True → 1
            raise ValueError(f"{n} phải là số, nhận được {value!r}")
        try:
            x = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{n} phải là số, nhận được {value!r}") from None
        if not math.isfinite(x):
            raise ValueError(f"{n} phải là số hữu hạn, nhận được {value!r}")
        if self.kind == "int":
            if x != round(x):
                raise ValueError(f"{n} phải là số nguyên, nhận được {value!r}")
            x = int(round(x))
        lo_ok = x > self.minimum if self.optional else x >= self.minimum
        if not lo_ok or x > self.maximum:
            lo = f"> {self.minimum:g}" if self.optional else f"≥ {self.minimum:g}"
            hi = f" và ≤ {self.maximum:g}" if math.isfinite(self.maximum) else ""
            extra = " (hoặc None)" if self.optional else ""
            raise ValueError(f"{n} phải {lo}{hi}{extra}, nhận được {value!r}")
        return x
