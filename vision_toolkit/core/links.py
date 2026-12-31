"""Số đo chạy vào tham số (ParamLink) và mục [Outputs] của job (JobOutput), buổi 22.

    ParamLink   giá trị tham số = gain × số đo + offset, và phải nằm trong [low, high]
    JobOutput   một số được chọn để báo ra ngoài, kèm tên cột

Vì sao có gain và offset: số đo hiếm khi dùng thẳng làm tham số được. Lấy đúng độ sáng nền làm ngưỡng thì cắt đôi chính cái nền. Cần
"thấp hơn nền một chút", và có hai cách nói câu đó:
    gain     ngưỡng = 0.84 × nền      đèn mạnh / yếu đi thì nền và vật cùng nhân một hệ số k ⇒ tỷ lệ giữ nguyên. Thường dùng cách này.
    offset   ngưỡng = nền − 30        cả ảnh cộng thêm một lượng cố định (ánh sáng lọt vào, mức đen của cảm biến).

Vì sao BẮT BUỘC có giới hạn: tham số cố định sai thì người ta thấy ngay lúc cài. Tham số tự chạy thì sai lúc không ai nhìn: đèn tắt, nền còn
12, ngưỡng thành 10 và Blob không bao giờ thấy vết bẩn nào ⇒ hàng lỗi vẫn ĐẠT. Ra ngoài giới hạn thì bước đó LỖI, không dùng số cũ,
cũng không kẹp về giới hạn gần nhất.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .params import Param

EPS = 1e-9


def fmt(x: float) -> str:
    """Số viết gọn cho câu báo và cây tool: 126, 0.84, 63.2."""
    text = f"{x:.4g}" if abs(x) < 1000 else f"{x:.1f}"
    return "0" if text == "-0" else text


@dataclass(frozen=True)
class ParamLink:
    """source / output: bước nguồn và đường dẫn số đo trong kết quả của nó ("mean", "blobs.0.area"). source rỗng = mất dây, chờ nối lại."""
    param: str
    source: str
    output: str
    low: float
    high: float
    gain: float = 1.0
    offset: float = 0.0

    def __post_init__(self):
        for name in ("low", "high", "gain", "offset"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"Dây vào {self.param}: {name} phải là một số hữu hạn, nhận {v!r}")
        if self.gain == 0:
            raise ValueError(f"Dây vào {self.param}: hệ số nhân bằng 0 thì số đo không còn tác dụng gì, hãy bỏ dây")
        if self.low > self.high:
            raise ValueError(f"Dây vào {self.param}: giới hạn dưới {fmt(self.low)} lớn hơn giới hạn trên {fmt(self.high)}")

    def check(self, tool) -> None:
        """ValueError nếu tham số này của `tool` không nhận dây được."""
        why = why_not_linkable(tool, self.param)
        if why:
            raise ValueError(why)
        p = tool.param(self.param)
        if self.low < p.minimum or self.high > p.maximum:
            raise ValueError(f"Giới hạn {fmt(self.low)} … {fmt(self.high)} rộng hơn khoảng {p.label or p.name!r} cho phép "
                             f"({fmt(p.minimum)} … {fmt(p.maximum)})")

    def apply(self, x: float, param: Param) -> float:
        v = self.gain * x + self.offset
        return int(round(v)) if param.kind == "int" else v

    def inside(self, v: float) -> bool:
        return self.low - EPS <= v <= self.high + EPS

    def formula(self) -> str:
        """"0.84 × nen ▸ mean + 5", bỏ phần không có tác dụng."""
        text = f"{self.source or '?'} ▸ {self.output}"
        if self.gain != 1:
            text = f"{fmt(self.gain)} × {text}"
        if self.offset:
            text += f" {'+' if self.offset > 0 else '−'} {fmt(abs(self.offset))}"
        return text

    def to_dict(self) -> dict:
        return {"param": self.param, "source": self.source, "output": self.output, "gain": self.gain, "offset": self.offset,
                "low": self.low, "high": self.high}


@dataclass(frozen=True)
class JobOutput:
    """name = tên cột trong CSV. source rỗng = mất dây."""
    name: str
    source: str
    output: str

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Tên trong [Outputs] không được để trống")

    def to_dict(self) -> dict:
        return {"name": self.name, "source": self.source, "output": self.output}


@dataclass(frozen=True)
class ScriptInput:
    """Một số chạy vào bước Script (buổi 23). name: tên dùng trong code, ctx.inp["name"]. source rỗng = mất dây."""
    name: str
    source: str
    output: str

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError(f"Tên đầu vào {self.name!r} chỉ gồm chữ, số, dấu _ và không bắt đầu bằng số")

    def to_dict(self) -> dict:
        return {"name": self.name, "source": self.source, "output": self.output}


@dataclass(frozen=True)
class Received:
    """Tham số đã nhận giá trị nào ở lần chạy này (để hiện trên cây và ghi vào chi_tiet.csv)."""
    value: float
    low: float
    high: float
    formula: str

    @property
    def ok(self) -> bool:
        return self.low - EPS <= self.value <= self.high + EPS


def why_not_linkable(tool, name: str) -> str:
    """Rỗng = tham số này nhận dây được."""
    try:
        p = tool.param(name)
    except KeyError:
        return f"{tool.name} không có tham số {name!r}"
    if not p.linkable:
        return f"{p.label or name!r} không phải tham số dạng số, không nhận số đo được"
    if p.used_when:
        other, value = p.used_when
        if getattr(tool, other) != value:
            return (f"{p.label!r} đang không có tác dụng: chỉ dùng khi {tool.param(other).label!r} = {value}. "
                    f"Sửa tham số của bước đó trước")
    return tool.why_not_linkable(name)


def linkable_params(tool) -> list[Param]:
    return [p for p in tool.PARAMS if not why_not_linkable(tool, p.name)]


def number_at(result, path: str) -> int | float:
    """Một số trong ToolResult.values theo đường dẫn "blobs.0.area". ValueError nếu không có, hoặc không phải số hữu hạn."""
    obj = result.values
    for key in path.split("."):
        try:
            obj = obj[int(key)] if isinstance(obj, (list, tuple)) else obj[key]
        except (KeyError, IndexError, ValueError, TypeError):
            obj = None
            break
    if obj is None:
        raise ValueError(f"không có số {path!r} trên ảnh này")
    if isinstance(obj, (bool, np.bool_)) or not isinstance(obj, (int, float, np.number)) or not math.isfinite(obj):
        raise ValueError(f"{path!r} không phải một số hữu hạn")
    return int(obj) if isinstance(obj, (int, np.integer)) else float(obj)      # số đếm giữ là số nguyên: "0", không phải "0.000"


def suggest_link(param: Param, now: float | None, source: str, output: str, x: float | None) -> ParamLink:
    """Đề nghị ban đầu cho hộp thoại: nối xong thì trên ảnh đang mở tham số vẫn đúng bằng giá trị cũ `now`, chỉ khác là từ đây nó đi theo số đo x.

    Ưu tiên hệ số nhân (đúng khi đèn mạnh yếu). Không chia được (x hoặc now bằng 0, hay trái dấu) thì dùng số cộng. Giới hạn ±30 % chỉ là điểm bắt
    đầu, người dùng sửa theo dải đèn thật."""
    gain, offset = 1.0, 0.0
    if now is not None and x is not None:
        if x * now > 0:
            gain = float(f"{now / x:.4g}")
        else:
            offset = float(f"{now - x:.6g}")
    v = now if now is not None else x if x is not None else param.default or 0.0
    span = max(0.3 * abs(v), param.step)
    low, high = max(v - span, param.minimum), min(v + span, param.maximum)
    return ParamLink(param.name, source, output, round(low, 6), round(high, 6), gain, offset)
