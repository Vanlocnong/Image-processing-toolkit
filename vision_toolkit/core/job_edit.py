"""Sửa job: thêm, xóa, đổi thứ tự, đổi tên bước, nối và bỏ dây (buổi 21).

Dây KHÔNG được lưu riêng (buổi 20): một dây chính là một tên bước nằm trong `sources` / `fixture` của bước nhận. Vì vậy "nối dây"
ở đây là đổi tên đó, và cây tool vẽ lại từ Pipeline.

Mọi hàm làm theo kiểu "được cả hoặc không gì cả": dựng danh sách bước MỚI, cho Pipeline kiểm tra lại từ đầu bằng đúng những luật
nó dùng khi mở file, qua hết mới thay danh sách cũ. Sai thì ValueError nói rõ vì sao và job còn nguyên.

Hai luật của một dây:
    1. kiểu       đầu ra phải hợp kiểu đầu vào (bảng ACCEPTS ở terminals.py)
    2. thứ tự     bước nguồn nằm TRÊN bước nhận, vì Pipeline chạy từ trên xuống

Từ luật 2 suy ra khoảng được phép khi đổi thứ tự một bước (move_range):

    … nguồn thấp nhất của nó │  đi được trong khoảng này  │ bước đầu tiên dùng nó …

Kéo ra ngoài khoảng thì từ chối, không tự cắt dây: mất một dây mà không hay thì khó tìm hơn nhiều so với một câu báo.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from .fixture import Fixture
from .pipeline import UNWIRED, FixtureStep, GaugeStep, Pipeline, ToolStep
from .terminals import (CALIB_IN, CALIB_NODE, IMAGE_IN, IMAGE_NODE, LINE, POINT, ROI_IN, TYPE_LABELS, can_connect, job_graph)

Step = ToolStep | FixtureStep | GaugeStep


# --- hỏi về job ----------------------------------------------------------------------------------
def step_sources(step: Step) -> list[str]:
    """Tên các bước mà `step` đang lấy kết quả (không kể đầu vào chưa nối)."""
    refs = [step.fixture] if isinstance(step, ToolStep) else list(step.sources)
    return [r for r in refs if r not in (None, UNWIRED)]


def users_of(pipeline: Pipeline, name: str) -> list[str]:
    """Các bước đang lấy kết quả của bước `name`."""
    return [s.name for s in pipeline.steps if name in step_sources(s)]


def move_range(pipeline: Pipeline, name: str) -> tuple[int, int]:
    """(vị trí nhỏ nhất, lớn nhất) mà bước này đứng được mà không làm dây nào đi ngược lên."""
    at = {n: i for i, n in enumerate(pipeline.names())}
    above = [at[s] for s in step_sources(pipeline.step(name))]
    below = [at[u] for u in users_of(pipeline, name)]
    return max(above, default=-1) + 1, min(below, default=len(at)) - 1


def free_name(pipeline: Pipeline, prefix: str) -> str:
    names, i = set(pipeline.names()), 1
    while f"{prefix}_{i}" in names:
        i += 1
    return f"{prefix}_{i}"


def check_name(pipeline: Pipeline, name: str) -> str:
    name = name.strip()
    if not name or name.startswith("@"):
        raise ValueError("Tên bước không được để trống hoặc bắt đầu bằng \"@\"")
    if name in pipeline.names():
        raise ValueError(f"Đã có bước tên {name!r}")
    return name


# --- sửa -----------------------------------------------------------------------------------------
def _commit(pipeline: Pipeline, steps: list[Step]) -> None:
    try:
        Pipeline(pipeline.name, steps)
    except TypeError as exc:                     # vd. Tool không nhận loại ROI này
        raise ValueError(str(exc)) from None
    pipeline.steps = steps


def insert_step(pipeline: Pipeline, step: Step, index: int | None = None) -> None:
    """Chèn vào vị trí `index` (None = cuối job)."""
    check_name(pipeline, step.name)
    steps = list(pipeline.steps)
    steps.insert(len(steps) if index is None else index, step)
    _commit(pipeline, steps)


def new_fixture(name: str, n_sources: int) -> FixtureStep:
    return FixtureStep(name, (UNWIRED,) * n_sources)


def new_gauge(name: str, tool) -> GaugeStep:
    return GaugeStep(name, tool, (UNWIRED,) * len(tool.source_terminals(None)))


def remove_step(pipeline: Pipeline, name: str) -> list[str]:
    """Xóa một bước. Bước nào đang dùng nó thì đầu vào đó thành CHƯA NỐI (báo LỖI khi chạy). Trả về tên các bước đó.

    Không xóa lây, và không để ROI âm thầm chuyển sang đứng yên theo ảnh."""
    pipeline.step(name)                          # tên sai: báo ngay
    lost = users_of(pipeline, name)
    _commit(pipeline, [_swap_refs(s, name, UNWIRED) for s in pipeline.steps if s.name != name])
    return lost


def rename_step(pipeline: Pipeline, old: str, new: str) -> None:
    """Đổi tên và sửa mọi tham chiếu, nên dây và tư thế train giữ nguyên."""
    if new.strip() == old:
        return
    new = check_name(pipeline, new)
    pipeline.step(old)
    _commit(pipeline, [replace(s, name=new) if s.name == old else _swap_refs(s, old, new) for s in pipeline.steps])


def _swap_refs(step: Step, old: str, new: str) -> Step:
    if old not in step_sources(step):
        return step
    if isinstance(step, ToolStep):
        return replace(step, fixture=new)
    changed = replace(step, sources=tuple(new if s == old else s for s in step.sources))
    if new == UNWIRED:
        changed = _forget(changed)
    return changed


def _forget(step: Step) -> Step:
    """Dây nguồn đã đổi thì những gì đo từ nguồn cũ không còn đúng.

    Fixture: pose_train là tư thế đo từ nguồn cũ lúc train. Giữ lại thì T = pose_now @ pose_train⁻¹ trộn hai điểm mốc khác nhau,
    ROI bị dời sai mà không báo lỗi gì. Phải train lại."""
    if isinstance(step, FixtureStep):
        return replace(step, fixture=Fixture(None))
    return replace(step, field=None) if isinstance(step, GaugeStep) else step


def move_error(pipeline: Pipeline, name: str, index: int) -> str:
    """Vì sao bước không đứng được ở vị trí này. Rỗng = được."""
    (lo, hi), names = move_range(pipeline, name), pipeline.names()
    if index < lo:
        return f"{name} lấy kết quả của {names[lo - 1]}, nên phải nằm dưới {names[lo - 1]}" if lo else "Đã ở đầu job"
    if index > hi:
        return (f"{names[hi + 1]} dùng kết quả của {name}, nên {name} phải nằm trên {names[hi + 1]}"
                if hi + 1 < len(names) else "Đã ở cuối job")
    return ""


def move_step(pipeline: Pipeline, name: str, index: int) -> None:
    """Đưa bước tới vị trí `index` (tính sau khi đã nhấc nó ra khỏi danh sách)."""
    why = move_error(pipeline, name, index)
    if why:
        raise ValueError(why)
    step = pipeline.step(name)
    steps = [s for s in pipeline.steps if s.name != name]
    steps.insert(index, step)
    _commit(pipeline, steps)


# --- dây -----------------------------------------------------------------------------------------
def _wired(pipeline: Pipeline, src: str, src_out: str, dst: str, dst_in: str) -> list[Step]:
    """Danh sách bước sau khi nối. ValueError nếu nối không được; câu báo hiện ngay lúc người dùng đang kéo."""
    graph = job_graph(pipeline)
    if dst_in == IMAGE_IN.name:
        raise ValueError("Ảnh vào đã nối sẵn cho mọi tool")
    if dst_in == CALIB_IN.name:
        raise ValueError("Hiệu chuẩn gắn cho cả job, bằng menu Hiệu chuẩn ▸ Gắn vào Pipeline đang mở")
    if src == dst:
        raise ValueError("Đầu ra không nối ngược vào chính bước của nó được")
    out = graph.node(src).output(src_out)
    into = next((t for t in graph.node(dst).inputs if t.name == dst_in), None)
    if out is None or into is None:
        raise ValueError(f"Không có đầu nối {src} ▸ {src_out} hoặc {dst} ▸ {dst_in}")
    if not can_connect(out.type, into.type):
        why = ": một điểm không có góc" if (out.type, into.type) == (POINT, LINE) else ""
        raise ValueError(f"Sai kiểu: {into.text!r} cần {TYPE_LABELS[into.type]}, {out.text!r} là {TYPE_LABELS[out.type]}{why}")
    if src in (IMAGE_NODE, CALIB_NODE):
        raise ValueError("Nguồn này không nối tay được")
    # hỏi loại bước trước thứ tự: đừng khuyên người dùng kéo bước lên trên rồi mới nói là vẫn không nối được
    names, step, source = pipeline.names(), pipeline.step(dst), pipeline.step(src)
    if isinstance(step, FixtureStep) and not isinstance(source, ToolStep):
        raise ValueError(f"Fixture phải lấy vị trí từ một tool đo trên ảnh, {src} không phải")
    if isinstance(source, GaugeStep):
        raise ValueError(f"{src} là Gauge: Gauge đo từ tool hoặc Fixture, không đo từ Gauge khác")
    if names.index(src) > names.index(dst):
        raise ValueError(f"{src} nằm dưới {dst}: lúc {dst} chạy thì {src} chưa có kết quả. Kéo {src} lên trên trước")
    if isinstance(step, ToolStep):
        new = replace(step, fixture=src)
    else:
        i = [t.name for t in graph.node(dst).inputs].index(dst_in)
        if src in (s for k, s in enumerate(step.sources) if k != i):
            raise ValueError(f"Hai đầu vào của {dst} không được cùng lấy từ {src}")
        sources = tuple(src if k == i else s for k, s in enumerate(step.sources))
        new = replace(step, sources=sources)
        if isinstance(step, GaugeStep) and into.type == "number":
            new = replace(new, field=src_out)
        elif sources != step.sources:
            new = _forget(new)
    if new == step:
        raise ValueError("Dây này đã có")
    steps = [new if s.name == dst else s for s in pipeline.steps]
    Pipeline(pipeline.name, steps)
    return steps


def connect(pipeline: Pipeline, src: str, src_out: str, dst: str, dst_in: str) -> None:
    """Nối đầu ra → đầu vào. Đầu vào đang có dây khác thì dây mới thay dây cũ."""
    pipeline.steps = _wired(pipeline, src, src_out, dst, dst_in)


def connect_error(pipeline: Pipeline, src: str, src_out: str, dst: str, dst_in: str) -> str:
    """Vì sao không nối được. Rỗng = nối được. Chỉ hỏi, không sửa gì."""
    try:
        _wired(pipeline, src, src_out, dst, dst_in)
    except ValueError as exc:
        return str(exc)
    return ""


def disconnect(pipeline: Pipeline, dst: str, dst_in: str) -> None:
    """Bỏ dây. Riêng "Dời ROI theo": người dùng chủ động bỏ nghĩa là chọn cho ROI đứng yên theo ảnh (None), không phải lỗi."""
    step = pipeline.step(dst)
    if dst_in == ROI_IN.name and isinstance(step, ToolStep):
        new = replace(step, fixture=None)
    elif isinstance(step, (FixtureStep, GaugeStep)) and dst_in.startswith("src"):
        i = int(dst_in[3:])
        new = _forget(replace(step, sources=tuple(UNWIRED if k == i else s for k, s in enumerate(step.sources))))
    else:
        raise ValueError("Dây này có sẵn, không bỏ được")
    _commit(pipeline, [new if s.name == dst else s for s in pipeline.steps])


# --- hoàn tác ------------------------------------------------------------------------------------
class History:
    """Hoàn tác / làm lại bằng ảnh chụp trạng thái: giữ nguyên cả trạng thái trước mỗi lần sửa thay vì viết phép "sửa ngược" cho
    từng thao tác. Tốn bộ nhớ hơn, nhưng thêm thao tác mới không phải nghĩ cách đảo ngược, và không thể đảo ngược sai.

    `snapshot()` trả về trạng thái hiện tại, `restore(state)` đặt lại. History không cần biết bên trong có gì."""

    def __init__(self, snapshot: Callable[[], Any], restore: Callable[[Any], None], limit: int = 50):
        self._snapshot, self._restore, self._limit = snapshot, restore, limit
        self.clear()

    def clear(self):
        self._undo: list[tuple[str, Any]] = []
        self._redo: list[tuple[str, Any]] = []

    @property
    def undo_label(self) -> str:
        return self._undo[-1][0] if self._undo else ""

    @property
    def redo_label(self) -> str:
        return self._redo[-1][0] if self._redo else ""

    def run(self, label: str, change: Callable[[], Any]) -> Any:
        """Làm `change` và nhớ trạng thái trước đó. Lỗi thì đặt lại trạng thái cũ, không ghi vào lịch sử, ném lỗi ra ngoài."""
        before = self._snapshot()
        try:
            out = change()
        except Exception:
            self._restore(before)
            raise
        self._undo = [*self._undo, (label, before)][-self._limit:]
        self._redo.clear()
        return out

    def undo(self) -> str:
        return self._step(self._undo, self._redo)

    def redo(self) -> str:
        return self._step(self._redo, self._undo)

    def _step(self, src: list, dst: list) -> str:
        if not src:
            return ""
        label, state = src.pop()
        dst.append((label, self._snapshot()))
        self._restore(state)
        return label
