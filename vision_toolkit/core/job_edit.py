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

Dây vào tham số và mục [Outputs] (buổi 22) theo đúng hai luật trên. Dây vào tham số cần thêm giới hạn nên nối bằng `link_param`, không
bằng `connect`.

Kéo ra ngoài khoảng thì từ chối, không tự cắt dây: mất một dây mà không hay thì khó tìm hơn nhiều so với một câu báo.
"""
from __future__ import annotations

import copy
import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from .fixture import Fixture
from .links import JobOutput, ParamLink, ScriptInput, linkable_params, why_not_linkable
from .pipeline import UNWIRED, FixtureStep, GaugeStep, GeometryStep, Pipeline, ScriptStep, ToolStep
from .terminals import (BOOL, CALIB_IN, CALIB_NODE, IMAGE_IN, IMAGE_NODE, LINE, NUMBER, OUTPUT_IN, OUTPUTS_NODE, PARAM_IN, POINT, ROI_IN,
                        SCRIPT_IN, TEXT, TYPE_LABELS, can_connect, job_graph)

Step = ToolStep | FixtureStep | GaugeStep | ScriptStep


# --- hỏi về job ----------------------------------------------------------------------------------
def step_sources(step: Step) -> list[str]:
    """Tên các bước mà `step` đang lấy kết quả (không kể đầu vào chưa nối)."""
    if isinstance(step, ToolStep):
        refs = [*getattr(step, "sources", ()), step.fixture, *(k.source for k in step.links)]
    else:
        refs = [k.source for k in step.inputs] if isinstance(step, ScriptStep) else list(step.sources)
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
def _commit(pipeline: Pipeline, steps: list[Step], outputs: list[JobOutput] | None = None) -> None:
    outputs = pipeline.outputs if outputs is None else outputs
    try:
        Pipeline(pipeline.name, steps, outputs)
    except TypeError as exc:                     # vd. Tool không nhận loại ROI này
        raise ValueError(str(exc)) from None
    pipeline.steps, pipeline.outputs = _retrain_after_new_image(pipeline.steps, steps), outputs


def _image_recipe(steps: list[Step]) -> dict[str, tuple]:
    """Bước nhìn ảnh → ảnh của nó đã qua những phép đổi nào."""
    out, recipe = {}, ()
    for s in steps:
        if isinstance(s, ToolStep) and not isinstance(s, GeometryStep):
            out[s.name] = recipe
            if s.tool.changes_image:
                recipe += ((tuple(s.tool.get_params().items()), s.links),)
    return out


def _retrain_after_new_image(old: list[Step], new: list[Step]) -> list[Step]:
    """Thêm, xóa, dời hoặc sửa một bước đổi ảnh: tool phía dưới nhìn ảnh khác, nên tư thế train đo trên ảnh cũ không còn đúng (buổi 26)."""
    before, after = _image_recipe(old), _image_recipe(new)
    for name, recipe in after.items():
        if name in before and before[name] != recipe:
            new = _retrain_after(new, name)
    return new


def _retrain_after(steps: list[Step], name: str, moved: bool = True) -> list[Step]:
    """Số đo của bước `name` vừa đổi cách đo (tham số, ROI, dây vào tham số). Fixture nào lấy vị trí từ nó thì pose_train cũ đo bằng cách
    cũ: phải train lại, nếu không ROI phía sau lệch đi một chút mà không báo gì (buổi 22).

    Lần theo cả dây số đo: Histogram đổi ⇒ ngưỡng của Blob đổi ⇒ tâm blob đổi ⇒ Fixture bám blob đó cũng phải train lại. Không cần lần qua Fixture:
    trên ảnh train T luôn là "không dời", nên bước nằm sau Fixture vẫn đo đúng chỗ cũ.

    moved=False: chỉ các SỐ của bước `name` đổi (sửa code, buổi 23), vị trí nó tìm được giữ nguyên, nên Fixture bám thẳng vào nó không phải train lại."""
    changed, places, out = {name}, {name} if moved else set(), []
    new_image = False                            # một bước đổi ảnh phía trên đã đổi kết quả: mọi tool nhìn ảnh bên dưới đo lại
    for s in steps:
        if isinstance(s, ToolStep) and not isinstance(s, GeometryStep) and new_image:
            changed.add(s.name)
            places.add(s.name)
        if isinstance(s, FixtureStep):
            out.append(_forget(s) if places & set(s.sources) else s)
            continue
        if isinstance(s, GeometryStep) and places & set(s.sources):       # hình dựng từ một điểm vừa dời thì cũng dời
            changed.add(s.name)
            places.add(s.name)
        refs = s.sources if isinstance(s, GaugeStep) else [k.source for k in (s.inputs if isinstance(s, ScriptStep) else s.links)]
        if changed & set(refs):
            changed.add(s.name)
            places.add(s.name)
        new_image |= isinstance(s, ToolStep) and s.tool.changes_image and s.name in places
        out.append(s)
    return out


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


def new_geometry(pipeline: Pipeline, name: str, tool) -> GeometryStep:
    return GeometryStep(name, tool, sources=(UNWIRED,) * len(tool.source_terminals(None)), fixture=_first_place(pipeline, tool))


def _first_place(pipeline: Pipeline, tool) -> str | None:
    """Hình đặt bằng tọa độ ảnh train, trong job có Fixture: để CHƯA NỐI (báo LỖI) cho người dùng chọn, không âm thầm cho đứng yên theo ảnh."""
    return UNWIRED if tool.placed and any(isinstance(s, FixtureStep) for s in pipeline.steps) else None


def set_geometry(pipeline: Pipeline, name: str, **params) -> list[str]:
    """Đổi cách dựng / tham số của một bước dựng hình. Đầu vào nào của cách dựng mới cùng kiểu với đầu vào cũ ở đúng vị trí đó thì giữ dây,
    còn lại thành chưa nối. Trả về tên các Fixture phải train lại."""
    step = pipeline.step(name)
    if not isinstance(step, GeometryStep):
        raise ValueError(f"{name} không phải bước dựng hình")
    tool = copy.copy(step.tool)
    tool.set_params(**params)
    old = step.tool.source_terminals(None)
    sources = tuple(step.sources[i] if i < len(old) and old[i].type == t.type else UNWIRED for i, t in enumerate(tool.source_terminals(None)))
    if not tool.shared_source_ok:                # vd. gốc và trục x của cùng một Fixture: đổi cách dựng thì không còn hợp lệ
        sources = tuple(UNWIRED if s in sources[:i] else s for i, s in enumerate(sources))
    fixture = None if not tool.placed else step.fixture if step.tool.placed else _first_place(pipeline, tool)
    new = replace(step, tool=tool, sources=sources, fixture=fixture)
    before = set(pipeline.untrained())
    _commit(pipeline, _retrain_after([new if s.name == name else s for s in pipeline.steps], name))
    return [n for n in pipeline.untrained() if n not in before]


def new_script(name: str) -> ScriptStep:
    return ScriptStep(name)


def remove_step(pipeline: Pipeline, name: str) -> list[str]:
    """Xóa một bước. Bước nào đang dùng nó thì đầu vào đó thành CHƯA NỐI (báo LỖI khi chạy). Trả về tên các bước đó.

    Không xóa lây, và không để ROI âm thầm chuyển sang đứng yên theo ảnh."""
    pipeline.step(name)                          # tên sai: báo ngay
    lost = users_of(pipeline, name)
    lost += [f"[Outputs] {o.name}" for o in pipeline.outputs if o.source == name]
    _commit(pipeline, [_swap_refs(s, name, UNWIRED) for s in pipeline.steps if s.name != name], _swap_outputs(pipeline, name, UNWIRED))
    return lost


def rename_step(pipeline: Pipeline, old: str, new: str) -> None:
    """Đổi tên và sửa mọi tham chiếu, nên dây và tư thế train giữ nguyên."""
    if new.strip() == old:
        return
    new = check_name(pipeline, new)
    pipeline.step(old)
    _commit(pipeline, [replace(s, name=new) if s.name == old else _swap_refs(s, old, new) for s in pipeline.steps],
            _swap_outputs(pipeline, old, new))


def replace_tool(pipeline: Pipeline, name: str, tool, roi) -> list[str]:
    """Thay tool (tham số, mẫu) và ROI của một bước, giữ nguyên tên và mọi dây (buổi 22). Trả về tên các Fixture phải train lại.
    `roi` theo tọa độ ảnh train. Dây vào tham số nào không còn tác dụng với tham số mới thì bị từ chối, nói rõ dây nào."""
    step = pipeline.step(name)
    if not isinstance(step, ToolStep) or type(tool) is not type(step.tool):
        raise ValueError(f"{name}: chỉ thay được bằng cùng loại tool")
    steps = _retrain_after([replace(s, tool=tool, roi=roi) if s.name == name else s for s in pipeline.steps], name)
    before = set(pipeline.untrained())
    _commit(pipeline, steps)
    return [n for n in pipeline.untrained() if n not in before]


def _swap_outputs(pipeline: Pipeline, old: str, new: str) -> list[JobOutput]:
    return [replace(o, source=new) if o.source == old else o for o in pipeline.outputs]


def _swap_refs(step: Step, old: str, new: str) -> Step:
    if old not in step_sources(step):
        return step
    if isinstance(step, ToolStep):
        if isinstance(step, GeometryStep):
            step = replace(step, sources=tuple(new if s == old else s for s in step.sources))
        return replace(step, fixture=new if step.fixture == old else step.fixture,
                       links=tuple(replace(k, source=new) if k.source == old else k for k in step.links))
    if isinstance(step, ScriptStep):
        return replace(step, inputs=tuple(replace(k, source=new) if k.source == old else k for k in step.inputs))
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
    if dst_in.startswith(PARAM_IN):
        raise ValueError("Dây vào tham số phải kèm giới hạn: dùng link_param")
    graph = job_graph(pipeline)
    if dst_in == IMAGE_IN.name:
        raise ValueError("Ảnh tự nối: mỗi tool nhận ảnh từ bước ImageConvert gần nhất phía trên nó, không có thì từ Ảnh vào. Muốn đổi thì kéo bước lên hoặc xuống")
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
    if isinstance(step, ToolStep) and dst_in == ROI_IN.name:
        new = replace(step, fixture=src)
    elif isinstance(step, ScriptStep):
        name = dst_in.removeprefix(SCRIPT_IN)
        new = replace(step, inputs=tuple(ScriptInput(name, src, src_out) if k.name == name else k for k in step.inputs))
    else:
        i = [t.name for t in graph.node(dst).inputs].index(dst_in)
        if src in (s for k, s in enumerate(step.sources) if k != i) and not (isinstance(step, GeometryStep) and step.tool.shared_source_ok):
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
    if dst == OUTPUTS_NODE:
        _check_output_source(pipeline, src, src_out)
        name = dst_in.removeprefix(OUTPUT_IN)
        _find_output(pipeline, name)
        outputs = [JobOutput(name, src, src_out) if o.name == name else o for o in pipeline.outputs]
        if outputs == pipeline.outputs:
            raise ValueError("Dây này đã có")
        _commit(pipeline, list(pipeline.steps), outputs)
        return
    steps = _wired(pipeline, src, src_out, dst, dst_in)
    _commit(pipeline, steps if dst_in == ROI_IN.name else _retrain_after(steps, dst))      # trên ảnh train ROI không dời, số đo giữ nguyên


def connect_error(pipeline: Pipeline, src: str, src_out: str, dst: str, dst_in: str) -> str:
    """Vì sao không nối được. Rỗng = nối được. Chỉ hỏi, không sửa gì."""
    try:
        if dst == OUTPUTS_NODE:
            _check_output_source(pipeline, src, src_out)
        elif dst_in.startswith(PARAM_IN):
            _check_param_source(pipeline, src, src_out, dst, dst_in.removeprefix(PARAM_IN))
        else:
            _wired(pipeline, src, src_out, dst, dst_in)
    except ValueError as exc:
        return str(exc)
    return ""


def disconnect(pipeline: Pipeline, dst: str, dst_in: str) -> None:
    """Bỏ dây. Hai loại dây tùy chọn, người dùng chủ động bỏ thì không phải lỗi: "Dời ROI theo" (ROI đứng yên theo ảnh) và dây vào
    tham số (tham số trở về giá trị cố định đã đặt trong tool). Bỏ dây vào bước Script là bỏ luôn đầu vào đó. Bỏ dây vào [Outputs] là bỏ luôn dòng đó."""
    if dst == OUTPUTS_NODE:
        remove_output(pipeline, dst_in.removeprefix(OUTPUT_IN))
        return
    step = pipeline.step(dst)
    if dst_in == ROI_IN.name and isinstance(step, ToolStep):
        new = replace(step, fixture=None)
    elif isinstance(step, ToolStep) and dst_in.startswith(PARAM_IN):
        new = replace(step, links=tuple(k for k in step.links if PARAM_IN + k.param != dst_in))
        if new == step:
            raise ValueError(f"{dst} không có dây vào {dst_in.removeprefix(PARAM_IN)!r}")
    elif isinstance(step, ScriptStep) and dst_in.startswith(SCRIPT_IN):
        new = replace(step, inputs=tuple(k for k in step.inputs if SCRIPT_IN + k.name != dst_in))
    elif isinstance(step, (FixtureStep, GaugeStep, GeometryStep)) and dst_in.startswith("src"):
        i = int(dst_in[3:])
        new = _forget(replace(step, sources=tuple(UNWIRED if k == i else s for k, s in enumerate(step.sources))))
    else:
        raise ValueError("Dây này có sẵn, không bỏ được")
    steps = [new if s.name == dst else s for s in pipeline.steps]
    _commit(pipeline, steps if dst_in == ROI_IN.name else _retrain_after(steps, dst))


# --- số đo → tham số (buổi 22) -------------------------------------------------------------------
def _number_output(pipeline: Pipeline, src: str, src_out: str, types: tuple[str, ...], what: str) -> None:
    if src in (IMAGE_NODE, CALIB_NODE, OUTPUTS_NODE):
        raise ValueError(f"{what}, không lấy được từ đây")
    node = job_graph(pipeline).node(pipeline.step(src).name)
    out = node.output(src_out)
    if out is None:
        raise ValueError(f"{src} không có đầu ra {src_out!r}")
    if out.type not in types:
        raise ValueError(f"{what}, {out.text!r} là {TYPE_LABELS[out.type]}")


def _check_param_source(pipeline: Pipeline, src: str, src_out: str, dst: str, param: str = "") -> None:
    """param rỗng: chỉ hỏi bước `dst` có tham số nào nhận được dây này không."""
    _number_output(pipeline, src, src_out, (NUMBER,), "Tham số cần một số")
    if dst in (IMAGE_NODE, CALIB_NODE, OUTPUTS_NODE):
        raise ValueError("Chỗ này không có tham số")
    step = pipeline.step(dst)
    if src == dst:
        raise ValueError("Đầu ra không nối ngược vào chính bước của nó được")
    if isinstance(step, GaugeStep):
        raise ValueError("Danh nghĩa và dung sai lấy từ bản vẽ, không lấy từ số đo: vật sai thì giới hạn cũng sai theo và vẫn ĐẠT")
    if not isinstance(step, ToolStep):
        raise ValueError(f"{'Fixture' if isinstance(step, FixtureStep) else dst} không có tham số dạng số")
    _check_above(pipeline, src, dst)
    why = why_not_linkable(step.tool, param) if param else "" if linkable_params(step.tool) else f"{dst} không có tham số nào nhận được số đo"
    if why:
        raise ValueError(why)


def param_error(pipeline: Pipeline, src: str, src_out: str, dst: str, param: str = "") -> str:
    """Vì sao số đo này không chạy vào tham số của `dst` được. Rỗng = được."""
    try:
        _check_param_source(pipeline, src, src_out, dst, param)
    except ValueError as exc:
        return str(exc)
    return ""


def link_param(pipeline: Pipeline, dst: str, link: ParamLink) -> None:
    """Cho tham số nhận số đo. Tham số đang có dây thì dây mới thay dây cũ, giữ nguyên chỗ trên cây."""
    _check_param_source(pipeline, link.source, link.output, dst, link.param)
    step = pipeline.step(dst)
    if link in step.links:
        raise ValueError("Dây này đã có, không có gì thay đổi")
    links = tuple(link if k.param == link.param else k for k in step.links)
    links += () if link in links else (link,)
    _commit(pipeline, _retrain_after([replace(s, links=links) if s.name == dst else s for s in pipeline.steps], dst))


def _check_above(pipeline: Pipeline, src: str, dst: str) -> None:
    names = pipeline.names()
    if names.index(src) > names.index(dst):
        raise ValueError(f"{src} nằm dưới {dst}: lúc {dst} chạy thì {src} chưa có kết quả. Kéo {src} lên trên trước")


# --- code (buổi 23) ------------------------------------------------------------------------------
def set_code(pipeline: Pipeline, name: str, script) -> None:
    """Đặt code cho một bước tool hoặc bước Script. None = bỏ code. Đầu ra nào đang có dây mà code mới không còn tạo ra thì từ chối: để dây trỏ vào
    một số không tồn tại thì ảnh nào cũng LỖI."""
    step = pipeline.step(name)
    if isinstance(step, ToolStep) and not isinstance(step, GeometryStep) and not step.tool.changes_image:
        old, new = step.code, replace(step, code=script)
    elif isinstance(step, ScriptStep):
        old, new = step.script, replace(step, script=script)
    else:
        raise ValueError(f"{name} không có chỗ viết code: thêm một bước Script")
    gone = set(old.names if old else ()) | ({"passed"} if old and old.judges else set())
    gone -= set(script.names if script else ()) | ({"passed"} if script and script.judges else set())
    used = [f"{out} (nối tới {who})" for out, who in _uses(pipeline, name) if out in gone]
    if used:
        raise ValueError(f"Code mới không còn đầu ra {', '.join(used)}. Bỏ dây đó trước, hoặc giữ tên cũ")
    _commit(pipeline, _retrain_after([new if s.name == name else s for s in pipeline.steps], name, moved=False))


def _uses(pipeline: Pipeline, name: str) -> list[tuple[str, str]]:
    """(đầu ra, nơi nhận) của mọi dây số đi ra từ bước `name`."""
    out = []
    for s in pipeline.steps:
        out += [(k.output, s.name) for k in (*getattr(s, "links", ()), *getattr(s, "inputs", ())) if k.source == name]
        if isinstance(s, GaugeStep) and s.field and s.sources[0] == name:
            out.append((s.field, s.name))
    return out + [(o.output, "[Outputs]") for o in pipeline.outputs if o.source == name]


def script_input_error(pipeline: Pipeline, src: str, src_out: str, dst: str) -> str:
    """Vì sao số này không chạy vào bước Script `dst` được. Rỗng = được."""
    try:
        _number_output(pipeline, src, src_out, (NUMBER,), "Script nhận số")
        if src == dst:
            raise ValueError("Đầu ra không nối ngược vào chính bước của nó được")
        _check_above(pipeline, src, dst)
    except ValueError as exc:
        return str(exc)
    return ""


def add_script_input(pipeline: Pipeline, src: str, src_out: str, dst: str, name: str = "") -> str:
    """Thêm một đầu vào cho bước Script. Trả về tên dùng trong code."""
    why = script_input_error(pipeline, src, src_out, dst)
    if why:
        raise ValueError(why)
    step = pipeline.step(dst)
    if any((k.source, k.output) == (src, src_out) for k in step.inputs):
        raise ValueError(f"{src} ▸ {src_out} đã nối vào {dst}")
    text = name.strip() or (src if src_out == "measured" else f"{src}_{src_out}")
    base = "".join(c if c.isalnum() or c == "_" else "_" for c in text)
    base = base if base.isidentifier() else f"so_{base}"
    used, name, i = {k.name for k in step.inputs}, base, 2
    while name in used:
        name, i = f"{base}_{i}", i + 1
    new = replace(step, inputs=(*step.inputs, ScriptInput(name, src, src_out)))
    _commit(pipeline, _retrain_after([new if s.name == dst else s for s in pipeline.steps], dst))
    return name


def rename_script_input(pipeline: Pipeline, dst: str, old: str, new: str) -> None:
    """Đổi tên đầu vào, và sửa luôn ctx.inp["tên cũ"] trong code."""
    step, new = pipeline.step(dst), new.strip()
    if old not in (k.name for k in step.inputs):
        raise ValueError(f"{dst} không có đầu vào {old!r}")
    inputs = tuple(replace(k, name=new) if k.name == old else k for k in step.inputs)
    script = step.script
    if script is not None:
        script = replace(script, text=re.sub(rf"(\.inp\[\s*)([\"']){re.escape(old)}\2", rf"\g<1>\g<2>{new}\g<2>", script.text))
    _commit(pipeline, [replace(s, inputs=inputs, script=script) if s.name == dst else s for s in pipeline.steps])


# --- [Outputs] (buổi 22) -------------------------------------------------------------------------
def _check_output_source(pipeline: Pipeline, src: str, src_out: str) -> None:
    _number_output(pipeline, src, src_out, (NUMBER, BOOL, TEXT), "[Outputs] nhận số, chuỗi hoặc đạt / không đạt")


def _find_output(pipeline: Pipeline, name: str) -> int:
    for i, o in enumerate(pipeline.outputs):
        if o.name == name:
            return i
    raise ValueError(f"[Outputs] không có {name!r}")


def output_error(pipeline: Pipeline, src: str, src_out: str) -> str:
    try:
        _check_output_source(pipeline, src, src_out)
    except ValueError as exc:
        return str(exc)
    return ""


def add_output(pipeline: Pipeline, src: str, src_out: str, name: str = "") -> str:
    """Thêm một số vào [Outputs]. Trả về tên cột: số đo của Gauge lấy luôn tên bước, số khác là "bước.số"."""
    _check_output_source(pipeline, src, src_out)
    if any((o.source, o.output) == (src, src_out) for o in pipeline.outputs):
        raise ValueError(f"{src} ▸ {src_out} đã có trong [Outputs]")
    base = name.strip() or (src if src_out == "measured" else f"{src}.{src_out}")
    used, name, i = {o.name for o in pipeline.outputs}, base, 2
    while name in used:
        name, i = f"{base}_{i}", i + 1
    _commit(pipeline, list(pipeline.steps), [*pipeline.outputs, JobOutput(name, src, src_out)])
    return name


def remove_output(pipeline: Pipeline, name: str) -> None:
    i = _find_output(pipeline, name)
    _commit(pipeline, list(pipeline.steps), pipeline.outputs[:i] + pipeline.outputs[i + 1:])


def rename_output(pipeline: Pipeline, old: str, new: str) -> None:
    i, outputs = _find_output(pipeline, old), list(pipeline.outputs)
    outputs[i] = replace(outputs[i], name=new.strip())
    _commit(pipeline, list(pipeline.steps), outputs)


def move_output(pipeline: Pipeline, name: str, by: int) -> None:
    """Đổi thứ tự cột trong CSV."""
    i, outputs = _find_output(pipeline, name), list(pipeline.outputs)
    if not 0 <= i + by < len(outputs):
        raise ValueError("Đã ở đầu danh sách" if by < 0 else "Đã ở cuối danh sách")
    outputs.insert(i + by, outputs.pop(i))
    _commit(pipeline, list(pipeline.steps), outputs)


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
