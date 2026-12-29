"""Code Python người dùng viết trong job (buổi 23): tab Code của từng tool, và bước Script.

    tool đo xong ──▶ after_run(ctx) ──▶ đầu ra MỚI, nằm cạnh số đo gốc
    vài số từ các bước trên ──▶ bước Script: run(ctx) ──▶ đầu ra, và nếu muốn thì kết luận ĐẠT / KHÔNG ĐẠT

    def after_run(ctx):                                   def run(ctx):
        w = ctx.result["width"]     # số đo gốc, chỉ đọc      a, b = ctx.inp["r_trai"], ctx.inp["r_phai"]
        ctx.out["khe_ho"] = w - 23.8                          ctx.out["chenh"] = abs(a - b)
                                                              ctx.passed = abs(a - b) <= 0.15
    UNITS = {"khe_ho": "px"}        # tùy chọn: đơn vị để hiển thị

Tên đầu ra đọc thẳng từ code TRƯỚC khi chạy (cây cú pháp, module ast): cây tool phải biết có đầu ra nào để nối dây khi chưa mở ảnh.
Vì vậy tên phải viết thẳng trong ngoặc vuông, không dùng biến.

Luật an toàn:
    - Số đo gốc chỉ đọc. Ghi vào là lỗi, đầu ra trùng tên số đo gốc cũng là lỗi: nhìn CSV luôn biết số nào do tool đo, số nào do code tính.
    - Code hỏng (lỗi, quá giờ, thiếu đầu ra, ra NaN) ⇒ bước đó LỖI. Không bao giờ dùng số của ảnh trước.
    - Mỗi ảnh chạy trong một không gian tên mới, nên biến của ảnh trước không dính sang ảnh sau.

ĐÂY KHÔNG PHẢI LỒNG CÁCH LY. Giới hạn hàm và module chỉ để tránh lỡ tay và để job chạy giống nhau ở bản .exe. Code trong job vẫn có quyền như mọi
chương trình trên máy (numpy, cv2 đọc ghi được file). Lớp bảo vệ là Pipeline.code_allowed: mở file job có code thì code KHÔNG chạy cho tới khi được cho phép.
"""
from __future__ import annotations

import ast
import builtins
import math
import statistics  # noqa: F401  nạp sẵn: bản .exe chỉ có những module được import ở đâu đó trong mã nguồn
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType
from typing import Any

import cv2  # noqa: F401
import numpy as np

FILENAME = "<code trong job>"
AFTER_RUN, RUN = "after_run", "run"                       # hàm phải có: code của tool / bước Script
MODULES = ("math", "statistics", "numpy", "cv2")          # đúng những gì bản .exe có sẵn
TIME_LIMIT = 1.0                                          # giây cho mỗi lần chạy trên một ảnh
MAX_PRINT = 200
# Tên đã có nghĩa riêng ở chỗ khác. width, r, area: Gauge biết đổi ba số này sang mm dựa vào hình học của tool, số do code tính thì không có hình học đó.
RESERVED = ("passed", "pose", "T", "x_axis", "width", "r", "area")
_BUILTINS = ("abs all any bool dict divmod enumerate filter float format int isinstance len list map max min pow range repr reversed round set "
             "slice sorted str sum tuple zip Exception ArithmeticError IndexError KeyError TypeError ValueError ZeroDivisionError").split()
_HINTS = {"ZeroDivisionError": "chia cho 0", "NameError": "tên chưa có", "TypeError": "sai kiểu dữ liệu", "KeyError": "không có mục này",
          "IndexError": "vị trí nằm ngoài danh sách", "ValueError": "giá trị không hợp lệ", "AttributeError": "không có thuộc tính này"}


class ScriptError(ValueError):
    """line: dòng gây lỗi trong code của người dùng, None nếu không gắn với dòng nào."""

    def __init__(self, text: str, line: int | None = None):
        super().__init__(f"Code dòng {line}: {text}" if line else f"Code: {text}")
        self.line = line


class _TimeUp(BaseException):
    """Không kế thừa Exception, để `except Exception` trong code của người dùng không nuốt mất."""


@dataclass(frozen=True)
class _Compiled:
    code: Any
    outputs: tuple[tuple[str, str], ...]                  # (tên, đơn vị) theo thứ tự xuất hiện
    judges: bool                                          # có gán ctx.passed


@dataclass(frozen=True)
class Script:
    """Một đoạn code đã qua kiểm tra. Sai cú pháp hay sai luật thì ScriptError ngay lúc tạo, không đợi tới lúc chạy ảnh."""
    text: str
    entry: str = AFTER_RUN

    def __post_init__(self):
        _compile(self.text, self.entry)

    @property
    def outputs(self) -> tuple[tuple[str, str], ...]:
        return _compile(self.text, self.entry).outputs

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(n for n, _ in self.outputs)

    @property
    def judges(self) -> bool:
        return _compile(self.text, self.entry).judges


@dataclass
class ScriptRun:
    values: dict[str, float]
    passed: bool | None = None
    printed: list[str] = field(default_factory=list)


# --- kiểm tra trước khi chạy ---------------------------------------------------------------------
@lru_cache(maxsize=256)
def _compile(text: str, entry: str) -> _Compiled:
    if not isinstance(text, str):
        raise ScriptError("nội dung phải là chữ")
    try:
        tree = ast.parse(text, FILENAME)
        code = compile(tree, FILENAME, "exec")
    except SyntaxError as exc:
        raise ScriptError(f"sai cú pháp, {exc.msg}", exc.lineno) from None
    except ValueError as exc:                             # vd. có ký tự null
        raise ScriptError(str(exc)) from None
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry), None)
    if fn is None:
        raise ScriptError(f"cần có hàm: def {entry}(ctx):")
    if len(fn.args.args) != 1 or fn.args.vararg or fn.args.kwonlyargs:
        raise ScriptError(f"hàm {entry} nhận đúng một tham số: def {entry}(ctx):", fn.lineno)
    names: dict[str, int] = {}
    judges = False
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for name in [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]:
                _check_module(name, n.lineno)
        elif isinstance(n, ast.ExceptHandler) and n.type is None:
            raise ScriptError("viết rõ loại lỗi, vd. \"except ValueError:\". \"except:\" trống nuốt cả lệnh dừng khi quá giờ", n.lineno)
        elif isinstance(n, ast.ClassDef):
            raise ScriptError("không dùng class ở đây, viết hàm là đủ", n.lineno)
        elif isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and _is_attr(n.value, "out"):
            key = n.slice
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                raise ScriptError("tên đầu ra phải viết thẳng, vd. ctx.out[\"khe_ho\"], để cây tool biết trước khi chạy", n.lineno)
            names.setdefault(key.value, n.lineno)
        elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and _is_attr(n, "passed"):
            if entry != RUN:
                raise ScriptError("code của tool không đổi được kết luận của tool. Thêm một bước Script, hoặc kéo đầu ra sang Gauge", n.lineno)
            judges = True
    for name, line in names.items():
        if not name.isidentifier():
            raise ScriptError(f"tên đầu ra {name!r} chỉ gồm chữ, số, dấu _ và không bắt đầu bằng số", line)
        if name in RESERVED:
            raise ScriptError(f"tên {name!r} dành riêng cho kết quả của tool, đặt tên khác", line)
    if not names and not judges:
        raise ScriptError("chưa có đầu ra nào, vd. ctx.out[\"khe_ho\"] = ..." + (" hoặc ctx.passed = ..." if entry == RUN else ""))
    units = _units(tree, names)
    order = sorted(names, key=names.get)
    return _Compiled(code, tuple((n, units.get(n, "")) for n in order), judges)


def _is_attr(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == name and isinstance(node.value, ast.Name)


def _check_module(name: str, line: int | None = None) -> None:
    if name.split(".")[0] not in MODULES:
        raise ScriptError(f"không dùng được module {name!r}. Có sẵn: {', '.join(MODULES)}", line)


def _units(tree: ast.Module, names) -> dict[str, str]:
    for n in tree.body:
        if isinstance(n, ast.Assign) and [getattr(t, "id", "") for t in n.targets] == ["UNITS"]:
            try:
                units = ast.literal_eval(n.value)
                ok = isinstance(units, dict) and all(isinstance(x, str) for kv in units.items() for x in kv)
            except ValueError:
                ok = False
            if not ok:
                raise ScriptError("UNITS viết dạng {\"khe_ho\": \"px\"}", n.lineno)
            unknown = [k for k in units if k not in names]
            if unknown:
                raise ScriptError(f"UNITS có tên không phải đầu ra: {', '.join(unknown)}", n.lineno)
            return units
    return {}


# --- thứ code nhìn thấy --------------------------------------------------------------------------
class ReadOnly(dict):
    """dict chỉ đọc, báo lỗi bằng câu người viết code hiểu được."""

    def __init__(self, data: dict, what: str):
        super().__init__(data)
        self._what = what

    def __missing__(self, key):
        raise ScriptError(f"{self._what} không có {key!r}. Có: {', '.join(map(str, self)) or 'chưa có gì'}")

    def _refuse(self, *_a, **_k):
        raise ScriptError(f"{self._what} chỉ đọc. Ghi số mới vào ctx.out[\"tên\"]")

    __setitem__ = __delitem__ = __ior__ = update = pop = popitem = clear = setdefault = _refuse


def freeze(obj: Any) -> Any:
    """Bản chỉ đọc của số đo: dict → MappingProxyType, list → tuple, mảng → bản nhìn không cho ghi. Không chép mảng nên không tốn thời gian."""
    if isinstance(obj, dict):
        return MappingProxyType({k: freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(freeze(v) for v in obj)
    if isinstance(obj, np.ndarray):
        view = obj.view()
        view.flags.writeable = False
        return view
    return obj


class _Out(dict):
    def __init__(self, allowed: tuple[str, ...]):
        super().__init__()
        self._allowed = allowed

    def __missing__(self, key):
        raise ScriptError(f"ctx.out[{key!r}] chưa được gán")

    def __setitem__(self, key, value):
        if key not in self._allowed:
            raise ScriptError(f"viết thẳng ctx.out[{key!r}] = ... để cây tool biết trước đầu ra này")
        super().__setitem__(key, value)


class ToolContext:
    """ctx của after_run. result: số đo gốc · pose: vị trí + góc (tx, ty, angle_deg) hoặc None · passed: kết luận của tool · out: đầu ra mới."""
    __slots__ = ("result", "pose", "tool_passed", "out")

    def __init__(self, values: dict, pose, passed, allowed):
        self.result = ReadOnly({k: freeze(v) for k, v in values.items()}, "Kết quả của tool")
        self.pose, self.tool_passed, self.out = pose, passed, _Out(allowed)


class StepContext:
    """ctx của run. inp: các số nhận qua dây · out: đầu ra · passed: True / False nếu bước này kết luận."""
    __slots__ = ("inp", "out", "passed")

    def __init__(self, inputs: dict, allowed):
        self.inp, self.out, self.passed = ReadOnly(inputs, "Bước Script"), _Out(allowed), None


# --- chạy ----------------------------------------------------------------------------------------
def run_tool_script(script: Script, result) -> ScriptRun:
    """Chạy after_run trên một ToolResult. Không đổi gì trong `result`."""
    ctx = ToolContext(result.values, result.pose, result.passed, script.names)
    printed = _execute(script, ctx)
    clash = [n for n in ctx.out if n in result.values]
    if clash:
        raise ScriptError(f"đầu ra {clash[0]!r} trùng tên số đo gốc của tool, đặt tên khác")
    return ScriptRun(_numbers(script, ctx.out), None, printed)


def run_step_script(script: Script, inputs: dict[str, float]) -> ScriptRun:
    ctx = StepContext(inputs, script.names)
    printed = _execute(script, ctx)
    if script.judges and not isinstance(ctx.passed, (bool, np.bool_)):
        raise ScriptError(f"ctx.passed phải là True hoặc False, nhận {ctx.passed!r}")
    return ScriptRun(_numbers(script, ctx.out), bool(ctx.passed) if script.judges else None, printed)


def _numbers(script: Script, out: dict) -> dict[str, float]:
    values = {}
    for name in script.names:
        if name not in out:
            raise ScriptError(f"ctx.out[{name!r}] chưa được gán trên ảnh này. Mọi nhánh if đều phải gán")
        x = out[name]
        if isinstance(x, np.ndarray) and x.ndim == 0:
            x = x.item()
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.number)) or not math.isfinite(x):
            raise ScriptError(f"ctx.out[{name!r}] phải là một số hữu hạn, nhận {x!r}"[:200])
        values[name] = int(x) if isinstance(x, (int, np.integer)) else float(x)
    return values


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    _check_module(name)
    return builtins.__import__(name, globals, locals, fromlist, level)


def _execute(script: Script, ctx) -> list[str]:
    """Chạy code với giờ giới hạn. Trả về những gì code đã print."""
    printed: list[str] = []

    def show(*args, sep=" ", end="\n"):
        if len(printed) < MAX_PRINT:
            printed.append(sep.join(map(str, args)) + end.rstrip("\n"))

    allowed = {n: getattr(builtins, n) for n in _BUILTINS}
    space = {"__builtins__": {**allowed, "print": show, "__import__": _import}, "__name__": "job", "math": math, "np": np}
    deadline = time.perf_counter() + TIME_LIMIT

    def watch(frame, event, arg):
        """Python gọi hàm này trước mỗi dòng của code người dùng (không theo dõi bên trong thư viện): vòng lặp vô tận cũng bị dừng."""
        if frame.f_code.co_filename != FILENAME:
            return None
        if time.perf_counter() > deadline:
            raise _TimeUp
        return watch

    before = sys.gettrace()
    try:
        with np.errstate(all="ignore"):                   # chia cho 0 của numpy ra inf: _numbers chặn lại
            sys.settrace(watch)
            try:
                exec(_compile(script.text, script.entry).code, space)
                space[script.entry](ctx)
            finally:
                sys.settrace(before)
    except _TimeUp as exc:
        raise ScriptError(f"chạy quá {TIME_LIMIT:g} giây nên bị dừng (vòng lặp không thoát?)", _line_of(exc)) from None
    except ScriptError as exc:
        raise exc if exc.line else ScriptError(str(exc).removeprefix("Code: "), _line_of(exc)) from None
    except Exception as exc:
        kind = type(exc).__name__
        raise ScriptError(f"{_HINTS.get(kind, 'lỗi')} ({kind}: {exc})", _line_of(exc)) from None
    return printed


def _line_of(exc: BaseException) -> int | None:
    line, tb = None, exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == FILENAME:
            line = tb.tb_lineno
        tb = tb.tb_next
    return line


# --- mẫu cho ô soạn code -------------------------------------------------------------------------
TEMPLATES = {
    AFTER_RUN: '''def after_run(ctx):
    """Chạy ngay sau khi tool đo xong, trên mỗi ảnh."""
    # Đọc số đo gốc:    w = ctx.result["width"]
    # Tạo đầu ra mới:   ctx.out["khe_ho"] = w - 23.8
''',
    RUN: '''def run(ctx):
    """Chạy một lần trên mỗi ảnh, dùng số từ các bước phía trên."""
    # Đọc đầu vào:      a = ctx.inp["ten_dau_vao"]
    # Tạo đầu ra:       ctx.out["ket_qua"] = a * 2
    # Kết luận:         ctx.passed = a <= 10
''',
}


def is_blank(text: str, entry: str) -> bool:
    """Chưa viết gì, hoặc còn nguyên mẫu."""
    return not text.strip() or text.strip() == TEMPLATES[entry].strip()
