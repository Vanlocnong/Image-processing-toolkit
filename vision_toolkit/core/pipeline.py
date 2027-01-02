"""Pipeline — chạy tuần tự nhiều bước, bước sau dùng kết quả bước trước (buổi 11, Giai đoạn 4).

Năm loại bước:

    ToolStep(name, tool, roi, fixture=None)
        chạy tool trên ảnh. Nếu có `fixture` (tên một FixtureStep phía trên): ROI vẽ trên ảnh train được
        dời/xoay theo vật trước khi chạy: roi_now = roi.transformed(T).
    FixtureStep(name, sources)
        không xử lý ảnh: đọc kết quả của 1 hoặc 2 ToolStep phía trên để ra pose_now, rồi T = pose_now @ pose_train⁻¹.
          1 nguồn  : pose của tool đó (PatternMatch: vị trí + góc; CircleFinder/Blob: chỉ vị trí)
          2 nguồn  : gốc = điểm 1, trục x hướng về điểm 2 (vị trí + góc từ hai điểm xa nhau)
    GaugeStep(name, tool, sources, field=None)          (buổi 12)
        không xử lý ảnh: đo từ kết quả 1 hoặc 2 bước phía trên (kể cả Fixture) rồi so dung sai ⇒ passed.
    ScriptStep(name, script, inputs)                    (buổi 23)
        chạy code Python của người dùng trên vài số lấy từ các bước phía trên.
    GeometryStep(name, tool, sources, fixture)          (buổi 25)
        không xử lý ảnh: dựng đường / vòng tròn / giao điểm từ kết quả các bước phía trên. Bước sau dùng hình đó như hình đo được.

Ví dụ (giống job VisionPro: PMAlign → Fixture → Caliper/Blob):

    p = Pipeline("tam_chi_tiet")
    p.add_tool("dinh_vi", PatternMatchTool(...), RectROI(...))            # tìm dấu định vị
    p.add_fixture("fx_mau", "dinh_vi")                                     # Fixture thô từ mẫu
    p.add_tool("lo_trai", CircleFinderTool(...), AnnulusROI(...), fixture="fx_mau")
    p.add_tool("lo_phai", CircleFinderTool(...), AnnulusROI(...), fixture="fx_mau")
    p.add_fixture("fx_2lo", "lo_trai", "lo_phai")                          # Fixture tinh từ 2 lỗ
    p.add_tool("be_rong", CaliperTool(mode="pair"), RotatedRectROI(...), fixture="fx_2lo")
    p.add_gauge("g_rong", GaugeTool(nominal=24, tol_minus=0.1, tol_plus=0.1), "be_rong", field="width")
    p.train(anh_train)          # đo pose_train của mọi FixtureStep (một lần)
    kq = p.run(anh_moi)         # mỗi ảnh mới
    kq["be_rong"]["width"]      # ToolResult của bước "be_rong"

Số đo chạy vào tham số (buổi 22): ToolStep.links, mỗi dây một ParamLink (core/links.py). Mỗi lần chạy, tool được CHÉP ra rồi mới đặt tham số
mới, nên giá trị của ảnh này không dính sang ảnh sau, và job lưu ra file vẫn là giá trị người dùng đặt.
Code của tool (buổi 23): ToolStep.code chạy ngay sau tool, thêm đầu ra mới vào kết quả của bước đó (core/script.py).
Mục [Outputs] (buổi 22): Pipeline.outputs, những số được chọn để báo ra. Không ảnh hưởng tới kết luận ĐẠT / KHÔNG ĐẠT.

Đổi ảnh (buổi 26): tool có changes_image (ImageConvert) trả về ảnh mới. Mọi bước nhìn ảnh nằm DƯỚI nó nhận ảnh mới, bước nằm trên nhận ảnh
cũ. Nó lỗi thì các bước dưới BỎ QUA, không chạy tạm trên ảnh chưa đổi.

Nguyên tắc AN TOÀN: Fixture không đặt được (không thấy dấu định vị) ⇒ mọi bước dùng nó bị BỎ QUA và báo lỗi,
KHÔNG chạy với ROI chưa dời hay với T của ảnh trước. Đo nhầm chỗ mà vẫn báo OK nguy hiểm hơn nhiều so với báo lỗi.
Pipeline không giữ trạng thái giữa hai lần run (trừ pose_train): mỗi ảnh tính lại từ đầu.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, replace

import numpy as np

from ..calibration.pixel_to_mm import Calibration, CalibrationError
from .fixture import Fixture, FixtureError, offset_from_train, pose_from_points, pose_from_result
from .links import JobOutput, ParamLink, Received, ScriptInput, fmt, number_at
from .script import AFTER_RUN, RUN, Script, run_step_script, run_tool_script
from .terminals import BOOL, FIXTURE_ONE, FIXTURE_TWO, PLACE_IN, ROI_IN, Terminal, read_output
from .roi import ROI, AnnulusROI, CircleROI, PolygonROI, RectROI, RotatedRectROI
from .tool import GeometryTool, Graphic, ResultTool, Tool, ToolResult
from .transform import Transform2D

COLOR_ROI = (0, 200, 255)          # ROI đã dời theo fixture (xanh lơ)
COLOR_AXIS_X = (255, 80, 80)       # trục x của fixture (đỏ)
COLOR_AXIS_Y = (80, 220, 80)       # trục y của fixture (lục)

DAT, KHONG_DAT, LOI = "ĐẠT", "KHÔNG ĐẠT", "LỖI"      # kết luận cho cả ảnh: viewer, CSV, tự kiểm tra dùng chung

FORMAT = "vision_toolkit.pipeline"
VERSION = 8                        # 2 (buổi 12): thêm bước "gauge" · 3 (buổi 18): có hiệu chuẩn mm · 4 (buổi 21): có đầu vào chưa nối
#                                    5 (buổi 22): có dây vào tham số hoặc mục [Outputs] · 6 (buổi 23): có code · 7 (buổi 25): có bước dựng hình.
#                                    8 (buổi 26): có bước đổi ảnh.
#                                    Luôn ghi số nhỏ nhất đủ dùng.

# Đầu vào CẦN nối mà chưa nối (buổi 21: job đang dựng dở, hoặc bước nguồn vừa bị xóa). Bước đó báo LỖI khi chạy.
# Khác None ở `ToolStep.fixture`: None là người dùng CHỌN cho ROI đứng yên theo ảnh.
UNWIRED = ""

RAW_TWICE = "Ảnh RAW đã được đổi sang xám ngay khi đọc file, mà job còn bước đổi Bayer → xám: đổi hai lần thì số đo sai. Xóa bước đó khỏi job"
CODE_OFF = "Code trong job chưa được phép chạy (menu Pipeline ▸ Cho phép chạy code trong job)"


@dataclass
class ToolStep:
    name: str
    tool: Tool
    roi: ROI | None = None            # vẽ trên ảnh TRAIN (tọa độ ảnh train)
    fixture: str | None = None        # tên FixtureStep; None = ROI đứng yên theo ảnh; UNWIRED = mất dây, chờ nối lại
    links: tuple[ParamLink, ...] = ()    # tham số nào lấy giá trị từ số đo của bước trên
    code: Script | None = None           # after_run: chạy sau tool, thêm đầu ra mới


@dataclass
class GeometryStep(ToolStep):
    """tool là GeometryTool; roi luôn None. Là một loại ToolStep nên mọi nơi nhận kết quả tool (Fixture, Gauge, dây vào tham số) đều nhận được nó.
    fixture chỉ dùng khi tool.placed (hình đặt bằng số gõ tay trên ảnh train)."""
    sources: tuple[str, ...] = ()        # tên bước phía trên, đúng thứ tự tool.source_terminals; UNWIRED = chưa nối


@dataclass
class FixtureStep:
    name: str
    sources: tuple[str, ...]          # 1 hoặc 2 tên ToolStep phía trên (UNWIRED = chưa nối)
    fixture: Fixture = field(default_factory=Fixture)
    axis_length: float = 60.0         # độ dài trục vẽ trên ảnh (px), chỉ để nhìn


@dataclass
class GaugeStep:
    name: str
    tool: ResultTool                  # GaugeTool (tools/gauge.py); core không import tools, chỉ biết giao diện này
    sources: tuple[str, ...]          # tên bước phía trên (ToolStep hoặc FixtureStep); UNWIRED = chưa nối
    field: str | None = None          # mode "value": tên kết quả cần lấy, vd. "width"


@dataclass
class ScriptStep:
    name: str
    script: Script | None = None      # None = chưa viết code: báo LỖI khi chạy
    inputs: tuple[ScriptInput, ...] = ()


@dataclass
class StepResult:
    """Kết quả một bước. `result` luôn là ToolResult (bước Fixture cũng vậy) để bảng kết quả xử lý chung một kiểu.

    roi        ROI THỰC SỰ dùng trên ảnh này (đã dời theo fixture)
    transform  T đã áp lên ROI (ToolStep) hoặc T do bước này tính ra (FixtureStep); None nếu không có
    skipped    True = không chạy vì fixture phía trên lỗi
    """
    name: str
    kind: str                         # "tool" | "geometry" | "fixture" | "gauge" | "script"
    result: ToolResult
    roi: ROI | None = None
    transform: Transform2D | None = None
    skipped: bool = False
    sources: tuple[str, ...] = ()     # tên bước mà Fixture / Gauge / Script này lấy kết quả: để lần ngược về nguyên nhân gốc
    image: np.ndarray | None = None   # ảnh mà bước này nhìn (None = không nhìn ảnh, hoặc không có ảnh)
    received: dict[str, Received] = field(default_factory=dict)      # tham số → giá trị nhận qua dây, kể cả khi ngoài giới hạn

    @property
    def success(self) -> bool:
        return self.result.success

    @property
    def status(self) -> str:
        """Trạng thái của riêng bước này: OK / KHÔNG ĐẠT / LỖI / BỎ QUA."""
        if self.skipped:
            return "BỎ QUA"
        if not self.success:
            return LOI
        return KHONG_DAT if self.result.passed is False else "OK"

    def to_train(self, x, y):
        """Đổi điểm đo trên ảnh hiện tại về hệ tọa độ ảnh train (để so với lúc train / dung sai bản vẽ)."""
        if self.transform is None:
            return x, y
        return self.transform.inverse().apply(x, y)


@dataclass
class PipelineResult:
    steps: dict[str, StepResult]
    elapsed_ms: float = 0.0
    outputs: dict[str, float | bool | str | None] = field(default_factory=dict)     # mục [Outputs]; None = ảnh này không có số đó
    image: np.ndarray | None = None        # ảnh sau bước đổi ảnh cuối cùng (không có bước nào: chính ảnh vào). None = đổi ảnh bị lỗi

    def __getitem__(self, name: str) -> ToolResult:
        return self.steps[name].result

    @property
    def success(self) -> bool:
        """Mọi bước chạy được (không lỗi, không bị bỏ qua). Job chưa có bước nào thì chưa đo gì, nên không phải là thành công."""
        return bool(self.steps) and all(s.success for s in self.steps.values())

    @property
    def passed(self) -> bool:
        """Đạt: mọi bước chạy được VÀ không bước nào báo passed=False."""
        return self.success and all(s.result.passed is not False for s in self.steps.values())

    @property
    def verdict(self) -> str:
        """Ba kết luận, không phải hai: LỖI (không đo được) khác KHÔNG ĐẠT (đo được, ngoài dung sai)."""
        return DAT if self.passed else KHONG_DAT if self.success else LOI

    def graphics(self, rois: bool = True) -> list[Graphic]:
        """Gộp nét vẽ của mọi bước; mỗi bước có thêm ROI đã dời (xanh lơ).

        Mỗi bước chỉ nên có MỘT nhãn chính, nếu không chữ dày đặc quanh cùng một chỗ:
        - tên bước nằm ở `step`, GUI ghép vào nhãn đầu tiên của bước (không thêm nhãn riêng cho ROI);
        - bước không tự ghi được gì (lỗi, bị bỏ qua, 0 blob) thì ROI mang nhãn thay, để vẫn thấy tên và lý do;
        - Gauge mode "value" chấm chính con số của bước nguồn, nên gộp vào nhãn của bước đó.
        """
        out: list[Graphic] = []
        main: dict[str, int] = {}                 # tên bước → chỗ của nhãn chính trong `out`
        for s in self.steps.values():
            own = s.result.graphics if s.success or s.kind != "fixture" else []
            src = main.get(s.sources[0]) if s.kind == "gauge" and len(s.sources) == 1 else None
            if src is not None and s.success:
                g, ok = out[src], s.result.passed
                note = next((x.note if x.label in g.label else f"{s.name} = {x.label}\n{x.note}" for x in own if x.note), "")
                text = g.label
                if ok and own and own[0].label not in text:      # ĐẠT, đo bằng mm: ghi mm ngay sau số px, không dùng dòng cảnh báo
                    first, *rest = text.split("\n")
                    text = "\n".join([f"{first} = {own[0].label}", *rest])
                out[src] = replace(g, ok=ok if g.ok is None else g.ok and ok, color=own[0].color if own else g.color,
                                   note="\n".join(t for t in (g.note, note) if t),
                                   label=f"{text}\n{s.name}: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}")
                continue
            own = [replace(g, step=s.name) for g in own]
            has_label = any(g.label and not g.detail for g in own)
            frame = []
            if rois and s.roi is not None:
                frame = [replace(g, step=s.name) for g in roi_graphics(s.roi, COLOR_ROI)]
                if frame and not has_label:
                    bad = s.status != "OK"
                    n = s.result.values.get("count")
                    frame[0] = replace(frame[0], label="0 kết quả" if n == 0 and not bad else " ", note=s.status if bad else "", ok=False if bad else None)
            start = len(out)
            out += frame + own
            for i in range(start, len(out)):
                if out[i].label and not out[i].detail:
                    main[s.name] = i
                    if s.result.passed is not None and out[i].ok is None:      # vd. Blob có đếm số lượng
                        out[i] = replace(out[i], ok=s.result.passed, note="" if s.result.passed else KHONG_DAT)
                    break
        return out

    def unseen_failures(self) -> list[str]:
        """Bước lỗi / KHÔNG ĐẠT mà không có chỗ nào trên ảnh để ghi (vd. PatternMatch tìm cả ảnh mà không thấy mẫu)."""
        shown = {g.step for g in self.graphics() if g.label}

        def caused_above(s):                  # chỉ báo nguyên nhân gốc, không kể các bước lỗi dây chuyền
            return any(self.steps[src].status != "OK" for src in s.sources if src in self.steps)
        return [f"{s.name}: {s.status}" + (f" · {s.result.message}" if s.result.message else "")
                for s in self.steps.values() if not caused_above(s)
                and s.status not in ("OK", "BỎ QUA") and s.name not in shown
                and not (s.kind == "gauge" and any(src in shown for src in s.sources))]

    def to_dict(self) -> dict:
        return {"success": self.success, "passed": self.passed, "elapsed_ms": round(self.elapsed_ms, 3),
                "steps": {n: {"kind": s.kind, "skipped": s.skipped, **s.result.to_dict(),
                              "transform": s.transform.to_dict() if s.transform else None,
                              **({"received": {k: r.value for k, r in s.received.items()}} if s.received else {})}
                          for n, s in self.steps.items()},
                **({"outputs": dict(self.outputs)} if self.outputs else {})}


class Pipeline:
    def __init__(self, name: str = "pipeline", steps: list | None = None, outputs: list | None = None):
        self.name = name
        self.calibration: Calibration | None = None      # px → mm, dùng cho Gauge có unit="mm" (buổi 18)
        self.steps: list[ToolStep | FixtureStep | GaugeStep | ScriptStep] = []
        # Code trong job có được chạy không. Job dựng trong chương trình: có. Job đọc từ file (from_dict): KHÔNG, cho tới khi nơi gọi bật lên,
        # vì mở một file người khác gửi không được đồng nghĩa với chạy code của họ.
        self.code_allowed = True
        self.outputs: list[JobOutput] = []
        for s in steps or []:
            self._add(s)
        for o in outputs or []:
            self._add_output(o)

    # --- dựng pipeline ---------------------------------------------------------------------------
    def add_tool(self, name: str, tool: Tool, roi: ROI | None = None, fixture: str | None = None,
                 links: tuple[ParamLink, ...] = (), code: Script | None = None) -> "Pipeline":
        return self._add(ToolStep(name, tool, roi, fixture, tuple(links), code))

    def add_geometry(self, name: str, tool: GeometryTool, *sources: str, fixture: str | None = None,
                     links: tuple[ParamLink, ...] = ()) -> "Pipeline":
        return self._add(GeometryStep(name, tool, None, fixture, tuple(links), sources=tuple(sources)))

    def add_script(self, name: str, script: Script | None, inputs: tuple[ScriptInput, ...] = ()) -> "Pipeline":
        return self._add(ScriptStep(name, script, tuple(inputs)))

    def add_output(self, name: str, source: str, output: str) -> "Pipeline":
        return self._add_output(JobOutput(name, source, output))

    def _add_output(self, out: JobOutput) -> "Pipeline":
        if out.name in (o.name for o in self.outputs):
            raise ValueError(f"[Outputs] đã có {out.name!r}")
        if out.source != UNWIRED:
            self._get(out.source)
        self.outputs.append(out)
        return self

    def add_fixture(self, name: str, *sources: str, train_pose: Transform2D | None = None) -> "Pipeline":
        return self._add(FixtureStep(name, tuple(sources), Fixture(train_pose)))

    def add_gauge(self, name: str, tool: ResultTool, *sources: str, field: str | None = None) -> "Pipeline":
        return self._add(GaugeStep(name, tool, tuple(sources), field))

    def _add(self, step) -> "Pipeline":
        """Kiểm tra ngay lúc thêm (không đợi lúc chạy): tên trùng, tham chiếu tới bước chưa có / sai loại, sai loại ROI."""
        if not step.name or step.name in self.names():
            raise ValueError(f"Tên bước {step.name!r} rỗng hoặc trùng")
        if isinstance(step, ToolStep):
            if isinstance(step, GeometryStep):
                self._check_geometry(step)
            elif isinstance(step.tool, ResultTool):
                how = "add_geometry" if isinstance(step.tool, GeometryTool) else "add_gauge"
                raise ValueError(f"{step.name}: {step.tool.name} lấy kết quả bước khác, thêm bằng {how}")
            else:
                step.tool.check_roi(step.roi)
            if step.fixture not in (None, UNWIRED) and not isinstance(self._get(step.fixture), FixtureStep):
                raise ValueError(f"{step.name}: {step.fixture!r} không phải bước Fixture")
            if step.fixture is not None and step.roi is None and not isinstance(step, GeometryStep):
                raise ValueError(f"{step.name}: dùng fixture thì cần ROI (không có ROI thì không có gì để dời)")
            above = _last_converter(self.steps)
            if step.tool.changes_image and above is not None and above.tool.wants_bayer == step.tool.wants_bayer:
                raise ValueError(f"{step.name}: ảnh đã được đổi cùng chiều ở bước {above.name}, đổi hai lần thì số đo sai")
            if len({k.param for k in step.links}) != len(step.links):
                raise ValueError(f"{step.name}: một tham số chỉ nhận được một dây")
            for k in step.links:
                k.check(step.tool)
                if k.source != UNWIRED:
                    self._get(k.source)
            if step.code is not None:
                _check_entry(step.name, step.code, AFTER_RUN)
                clash = {t.name for t in step.tool.outputs()} & set(step.code.names)
                if clash:
                    raise ValueError(f"{step.name}: đầu ra {min(clash)!r} của code trùng tên số đo gốc của {step.tool.name}, đặt tên khác")
        elif isinstance(step, ScriptStep):
            if step.script is not None:
                _check_entry(step.name, step.script, RUN)
            if len({k.name for k in step.inputs}) != len(step.inputs):
                raise ValueError(f"{step.name}: hai đầu vào trùng tên")
            for k in step.inputs:
                if k.source != UNWIRED:
                    self._get(k.source)
        elif isinstance(step, FixtureStep):
            if len(step.sources) not in (1, 2):
                raise ValueError(f"{step.name}: Fixture cần 1 hoặc 2 nguồn, nhận {len(step.sources)}")
            for src in step.sources:
                if src != UNWIRED and not isinstance(self._get(src), ToolStep):
                    raise ValueError(f"{step.name}: nguồn {src!r} không phải một bước Tool")
        elif isinstance(step, GaugeStep):
            if not isinstance(step.tool, ResultTool) or isinstance(step.tool, GeometryTool):
                raise TypeError(f"{step.name}: add_gauge cần GaugeTool, nhận {type(step.tool).__name__}")
            try:
                if UNWIRED not in step.sources:
                    step.tool.check_sources(len(step.sources), step.field)
                elif step.field or len(step.sources) != len(step.tool.source_terminals(None)):
                    raise ValueError(f"số đầu vào không khớp kiểu đo: {step.sources}, field = {step.field!r}")
            except ValueError as exc:
                raise ValueError(f"{step.name}: {exc}") from None
            for src in step.sources:
                if src != UNWIRED and isinstance(self._get(src), GaugeStep):
                    raise ValueError(f"{step.name}: nguồn {src!r} là Gauge, cần bước Tool hoặc Fixture")
        else:
            raise TypeError(f"Bước phải là ToolStep, FixtureStep, GaugeStep hoặc ScriptStep, nhận {type(step).__name__}")
        self.steps.append(step)
        return self

    def _check_geometry(self, step: GeometryStep) -> None:
        if not isinstance(step.tool, GeometryTool):
            raise TypeError(f"{step.name}: add_geometry cần tool dựng hình, nhận {type(step.tool).__name__}")
        if step.roi is not None or step.code is not None:
            raise ValueError(f"{step.name}: tool dựng hình không có ROI và không có code")
        if step.fixture is not None and not step.tool.placed:
            raise ValueError(f"{step.name}: cách dựng này lấy vị trí từ dây nối, không dời theo Fixture nữa")
        try:
            step.tool.check_sources(len(step.sources), None)
        except ValueError as exc:
            raise ValueError(f"{step.name}: {exc}") from None
        for src in step.sources:
            if src != UNWIRED and isinstance(self._get(src), (GaugeStep, ScriptStep)):
                raise ValueError(f"{step.name}: {src!r} chỉ cho ra số, tool dựng hình cần điểm hoặc đường")

    def names(self) -> list[str]:
        return [s.name for s in self.steps]

    def _get(self, name: str):
        """Bước tên `name` PHÍA TRÊN (đã thêm). Chỉ tham chiếu ngược lên ⇒ không bao giờ có vòng lặp."""
        for s in self.steps:
            if s.name == name:
                return s
        raise ValueError(f"Chưa có bước {name!r} phía trên (bước phải được thêm trước khi được dùng)")

    def step(self, name: str):
        return self._get(name)

    @property
    def trained(self) -> bool:
        return not self.untrained()

    @property
    def wants_bayer(self) -> bool:
        """Job chờ ảnh Bayer chưa đổi."""
        first = _last_converter(self.steps, first=True)
        return first is not None and first.tool.wants_bayer

    def untrained(self) -> list[str]:
        return [s.name for s in self.steps if isinstance(s, FixtureStep) and not s.fixture.trained]

    def unwired(self) -> list[tuple[str, str]]:
        """(tên bước, nhãn đầu vào) của mọi đầu vào cần nối mà chưa nối. Rỗng = job đủ dây."""
        out = []
        for s in self.steps:
            if isinstance(s, ToolStep):
                out += [(s.name, label) for label in _missing_inputs(s)] if isinstance(s, GeometryStep) else []
                out += [(s.name, _place_text(s))] if s.fixture == UNWIRED else []
                out += [(s.name, s.tool.param(k.param).label) for k in s.links if k.source == UNWIRED]
            elif isinstance(s, ScriptStep):
                out += [(s.name, k.name) for k in s.inputs if k.source == UNWIRED]
            else:
                out += [(s.name, label) for label in _missing_inputs(s)]
        return out + [("[Outputs]", o.name) for o in self.outputs if o.source == UNWIRED]

    def codes(self) -> dict[str, Script]:
        """Tên bước → code của bước đó."""
        found = ((s.name, getattr(s, "code", None) or getattr(s, "script", None)) for s in self.steps)
        return {n: c for n, c in found if c is not None}

    def check_wired(self) -> None:
        missing = self.unwired()
        if missing:
            raise ValueError("Job chưa nối xong: " + "; ".join(f"{n} thiếu {label!r}" for n, label in missing))

    # --- chạy ------------------------------------------------------------------------------------
    def train(self, image: np.ndarray, from_raw: bool = False) -> PipelineResult:
        """Chạy trên ảnh train và lấy pose của từng Fixture làm pose_train.

        Chạy theo thứ tự nên fixture trên được train xong (T = I trên ảnh này) trước khi fixture dưới đo nguồn của nó.
        Fixture nào không đặt được ⇒ FixtureError, pose_train cũ giữ nguyên (không train "nửa vời").
        """
        old = {s.name: s.fixture.train_pose for s in self.steps if isinstance(s, FixtureStep)}
        try:
            res = self._run(image, frozenset(old), from_raw)
            bad = [s for s in res.steps.values() if s.kind == "fixture" and not s.success]
            if bad:
                raise FixtureError(f"Không train được Fixture {bad[0].name}: {bad[0].result.message}")
            return res
        except Exception:
            for s in self.steps:
                if isinstance(s, FixtureStep):
                    s.fixture.train_pose = old[s.name]
            raise

    def train_missing(self, image: np.ndarray, from_raw: bool = False) -> dict[str, str]:
        """Chỉ train những Fixture chưa có pose_train (vừa thêm, vừa đổi nguồn). Fixture đã train giữ nguyên.
        Trả về {tên: lý do} của những Fixture vẫn chưa train được. `image` phải là ẢNH TRAIN của job."""
        todo = frozenset(self.untrained())
        if not todo:
            return {}
        res = self._run(image, todo, from_raw)
        return {n: res.steps[n].result.message for n in self.untrained()}

    def run(self, image: np.ndarray, partial: bool = False, from_raw: bool = False) -> PipelineResult:
        """partial=True: chạy cả job đang dựng dở (viewer). Bước chưa nối / Fixture chưa train báo LỖI riêng bước đó, nên cả
        job không bao giờ ĐẠT. Mặc định thì từ chối chạy: lên dây chuyền phải là job hoàn chỉnh.
        from_raw=True: ảnh đọc từ file RAW, đã là ảnh xám; bước đổi Bayer → xám đầu tiên sẽ báo LỖI (RAW_TWICE)."""
        if not partial:
            self.check_wired()
            if not self.trained:
                raise FixtureError("Pipeline chưa train: gọi train(ảnh_train) trước (hoặc nạp file có train_pose)")
        return self._run(image, from_raw=from_raw)

    def _run(self, image: np.ndarray, training: frozenset[str] = frozenset(), from_raw: bool = False) -> PipelineResult:
        """training: tên các Fixture lấy tư thế đo được ở lần chạy này làm pose_train."""
        t0 = time.perf_counter()
        done: dict[str, StepResult] = {}
        seen, lost = image, ""                        # ảnh cho bước kế tiếp; lost = tên bước đổi ảnh bị lỗi
        calib_error = ""                              # ảnh khác cỡ lúc hiệu chuẩn: chỉ các phép đo mm lỗi, phép đo px vẫn chạy
        if self.calibration is not None:
            try:
                self.calibration.check_image(image.shape)
            except CalibrationError as exc:
                calib_error = str(exc)
        for step in self.steps:
            if isinstance(step, GeometryStep):
                done[step.name] = self._run_geometry(step, image, done)
            elif isinstance(step, ToolStep):
                if seen is None:
                    st = StepResult(step.name, "tool", ToolResult(step.tool.name, success=False, message=f"Bỏ qua: {lost} không đổi được ảnh"), skipped=True)
                elif from_raw and step.tool.changes_image and step.tool.wants_bayer:
                    st = StepResult(step.name, "tool", ToolResult(step.tool.name, success=False, message=RAW_TWICE))
                else:
                    st = self._run_tool(step, seen, done)
                st.image = seen
                done[step.name] = st
                if step.tool.changes_image:
                    from_raw = False
                    seen, lost = (st.result.image, lost) if st.success else (None, lost or step.name)
                if step.code is not None and done[step.name].success:
                    _run_code(step.code, done[step.name].result, self.code_allowed)
            elif isinstance(step, ScriptStep):
                done[step.name] = _run_script(step, done, self.code_allowed)
            elif isinstance(step, FixtureStep):
                done[step.name] = self._run_fixture(step, done, step.name in training)
            else:
                done[step.name] = self._run_gauge(step, done, self.calibration, calib_error)
        outputs = {o.name: _output_value(done.get(o.source), o) for o in self.outputs}
        return PipelineResult(done, (time.perf_counter() - t0) * 1000, outputs, seen)

    @staticmethod
    def _run_tool(step: ToolStep, image: np.ndarray, done: dict[str, StepResult]) -> StepResult:
        if step.fixture == UNWIRED:           # KHÔNG chạy với ROI đứng yên: đo nhầm chỗ mà vẫn có thể ĐẠT
            r = ToolResult(step.tool.name, success=False,
                           message=f"Chưa nối {ROI_IN.text!r}")
            return StepResult(step.name, "tool", r)
        roi, T = step.roi, None
        if step.fixture is not None:
            fx = done[step.fixture]
            if not fx.success:
                r = ToolResult(step.tool.name, success=False,
                               message=f"Bỏ qua: Fixture {step.fixture!r} không đặt được ({fx.result.message})")
                return StepResult(step.name, "tool", r, None, None, skipped=True)
            T = fx.transform
            roi = step.roi.transformed(T)
        tool, received = step.tool, {}
        if step.links:
            try:
                received = _receive(step, done)
                tool = _with_received(step.tool, received)
            except (_SourceFailed, ValueError) as exc:
                skipped = isinstance(exc, _SourceFailed)
                r = ToolResult(step.tool.name, success=False, message=f"Bỏ qua: {exc}" if skipped else str(exc))
                return StepResult(step.name, "tool", r, roi, T, skipped=skipped, received=received)
        return StepResult(step.name, "tool", tool.run(image, roi), roi, T, received=received)

    @staticmethod
    def _run_geometry(step: GeometryStep, image: np.ndarray, done: dict[str, StepResult]) -> StepResult:
        """Nguồn lỗi ⇒ BỎ QUA, như Gauge. Chỉ dùng cỡ ảnh, để biết vẽ đường dài tới đâu."""
        received, T = {}, None
        try:
            if UNWIRED in step.sources:
                raise ValueError(_unwired_text(step))
            if step.fixture == UNWIRED:           # không đặt hình theo tọa độ ảnh train khi chưa biết vật đã dời đi đâu
                raise ValueError(f"Chưa nối {_place_text(step)!r}")
            for n in step.sources:
                if not done[n].success:
                    raise _SourceFailed(f"nguồn {n!r} " + ("bị bỏ qua" if done[n].skipped else f"lỗi: {done[n].result.message}"))
            if step.fixture is not None:
                if not done[step.fixture].success:
                    raise _SourceFailed(f"Fixture {step.fixture!r} không đặt được ({done[step.fixture].result.message})")
                T = done[step.fixture].transform
            received = _receive(step, done)
            tool = _with_received(step.tool, received)
        except ValueError as exc:
            skipped = isinstance(exc, _SourceFailed)
            r = ToolResult(step.tool.name, success=False, message=f"Bỏ qua: {exc}" if skipped else str(exc))
        else:
            skipped = False
            r = tool.run_geometry([done[n].result for n in step.sources], T, (image.shape[1], image.shape[0]))
        return StepResult(step.name, "geometry", r, None, T, skipped=skipped, received=received, sources=tuple(n for n in step.sources if n != UNWIRED))

    @staticmethod
    def _run_fixture(step: FixtureStep, done: dict[str, StepResult], training: bool) -> StepResult:
        t0 = time.perf_counter()
        try:
            if UNWIRED in step.sources:
                raise FixtureError(_unwired_text(step))
            for n in step.sources:                  # nguồn bị bỏ qua / lỗi: báo rõ là do nguồn nào
                if done[n].skipped:
                    raise FixtureError(f"nguồn {n!r} bị bỏ qua (Fixture phía trên lỗi)")
            srcs = [done[n].result for n in step.sources]
            if len(srcs) == 1:
                pose = pose_from_result(srcs[0])
            else:
                p1, p2 = (pose_from_result(r) for r in srcs)
                pose = pose_from_points((p1.tx, p1.ty), (p2.tx, p2.ty))
            if training:
                step.fixture.train_pose = pose
            T = step.fixture.transform(pose)
        except FixtureError as exc:
            r = ToolResult("Fixture", success=False, message=str(exc))
            r.elapsed_ms = (time.perf_counter() - t0) * 1000
            return StepResult(step.name, "fixture", r, sources=step.sources)
        dx, dy, da = offset_from_train(T, step.fixture.train_pose)
        values = {"x": pose.tx, "y": pose.ty, "angle_deg": pose.angle_deg, "dx": dx, "dy": dy, "dangle_deg": da,
                  "sources": list(step.sources)}
        r = ToolResult("Fixture", values=values, points=[(pose.tx, pose.ty)], pose=pose,
                       graphics=axis_graphics(pose, step.axis_length, " "))
        r.elapsed_ms = (time.perf_counter() - t0) * 1000
        return StepResult(step.name, "fixture", r, None, T, sources=step.sources)

    @staticmethod
    def _run_gauge(step: GaugeStep, done: dict[str, StepResult], calib: Calibration | None = None,
                   calib_error: str = "") -> StepResult:
        """Nguồn nào không có kết quả ⇒ BỎ QUA. Nguồn KHÔNG ĐẠT (passed=False) vẫn đo được nên vẫn gauge."""
        if UNWIRED in step.sources:
            r = ToolResult(step.tool.name, success=False, message=_unwired_text(step))
            return StepResult(step.name, "gauge", r, sources=step.sources)
        for n in step.sources:
            if not done[n].success:
                why = "bị bỏ qua" if done[n].skipped else f"lỗi: {done[n].result.message}"
                r = ToolResult(step.tool.name, success=False, message=f"Bỏ qua: nguồn {n!r} {why}")
                return StepResult(step.name, "gauge", r, skipped=True, sources=step.sources)
        if calib_error and step.tool.needs_calibration:
            r = ToolResult(step.tool.name, success=False, message=calib_error)
            return StepResult(step.name, "gauge", r, sources=step.sources)
        r = step.tool.run_results([done[n].result for n in step.sources], step.field, calib)
        return StepResult(step.name, "gauge", r, sources=step.sources)

    # --- lưu / nạp -------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        steps = []
        for s in self.steps:
            if isinstance(s, GeometryStep):
                steps.append({"type": "geometry", "name": s.name, "tool": s.tool.to_dict(), "sources": list(s.sources), "fixture": s.fixture,
                              **({"links": [k.to_dict() for k in s.links]} if s.links else {})})
            elif isinstance(s, ToolStep):
                steps.append({"type": "tool", "name": s.name, "tool": s.tool.to_dict(),
                              "roi": s.roi.to_dict() if s.roi else None, "fixture": s.fixture,
                              **({"links": [k.to_dict() for k in s.links]} if s.links else {}),
                              **({"code": s.code.text} if s.code else {})})
            elif isinstance(s, ScriptStep):
                steps.append({"type": "script", "name": s.name, "code": s.script.text if s.script else None,
                              "inputs": [k.to_dict() for k in s.inputs]})
            elif isinstance(s, GaugeStep):
                steps.append({"type": "gauge", "name": s.name, "tool": s.tool.to_dict(),
                              "sources": list(s.sources), "field": s.field})
            else:
                tp = s.fixture.train_pose
                steps.append({"type": "fixture", "name": s.name, "sources": list(s.sources),
                              "train_pose": {k: float(v) for k, v in tp.to_dict().items()} if tp else None})
        version = 2 if any(isinstance(s, GaugeStep) for s in self.steps) else 1
        d = {"format": FORMAT, "version": version, "name": self.name, "steps": steps}
        if self.calibration is not None or any(isinstance(s, GaugeStep) and s.tool.needs_calibration for s in self.steps):
            d["version"] = 3
        if self.unwired():
            d["version"] = 4
        if self.outputs or any(isinstance(s, ToolStep) and s.links for s in self.steps):
            d["version"] = 5
        if self.codes() or any(isinstance(s, ScriptStep) for s in self.steps):
            d["version"] = 6
        if any(isinstance(s, GeometryStep) for s in self.steps):
            d["version"] = 7
        if any(isinstance(s, ToolStep) and s.tool.changes_image for s in self.steps):
            d["version"] = 8
        if self.calibration is not None:
            d["calibration"] = self.calibration.to_dict()
        if self.outputs:
            d["outputs"] = [o.to_dict() for o in self.outputs]
        return d

    @staticmethod
    def from_dict(d: dict) -> "Pipeline":
        if d.get("format") != FORMAT:
            raise ValueError(f"Không phải file Pipeline của Vision Toolkit (format = {d.get('format')!r})")
        if d.get("version", 0) > VERSION:
            raise ValueError(f"File version {d['version']} mới hơn phần mềm (đọc được tới {VERSION})")
        p = Pipeline(d.get("name", "pipeline"))
        p.code_allowed = False
        if d.get("calibration") is not None:
            p.calibration = Calibration.from_dict(d["calibration"])
        for i, s in enumerate(d.get("steps", [])):
            kind = s.get("type")
            try:
                if kind == "tool":
                    roi = ROI.from_dict(s["roi"]) if s.get("roi") else None
                    p.add_tool(s["name"], Tool.from_dict(s["tool"]), roi, s.get("fixture"),
                               tuple(ParamLink(**k) for k in s.get("links", ())), Script(s["code"], AFTER_RUN) if s.get("code") else None)
                elif kind == "geometry":
                    p.add_geometry(s["name"], Tool.from_dict(s["tool"]), *s["sources"], fixture=s.get("fixture"),
                                   links=tuple(ParamLink(**k) for k in s.get("links", ())))
                elif kind == "script":
                    p.add_script(s["name"], Script(s["code"], RUN) if s.get("code") else None,
                                 tuple(ScriptInput(**k) for k in s.get("inputs", ())))
                elif kind == "fixture":
                    tp = Transform2D(**s["train_pose"]) if s.get("train_pose") else None
                    p.add_fixture(s["name"], *s["sources"], train_pose=tp)
                elif kind == "gauge":
                    p.add_gauge(s["name"], Tool.from_dict(s["tool"]), *s["sources"], field=s.get("field"))
                else:
                    raise ValueError(f"loại bước {kind!r} không hợp lệ (cần 'tool', 'geometry', 'fixture', 'gauge' hoặc 'script')")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Bước {i + 1} ({s.get('name', '?')}): {exc}") from None
        for o in d.get("outputs", []):
            try:
                p._add_output(JobOutput(**o))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Mục outputs: {exc}") from None
        return p

    def __repr__(self) -> str:
        return f"Pipeline({self.name!r}, {len(self.steps)} bước: {', '.join(self.names())})"


def _last_converter(steps, first: bool = False) -> ToolStep | None:
    found = [s for s in steps if isinstance(s, ToolStep) and s.tool.changes_image]
    return found[0 if first else -1] if found else None


class _SourceFailed(ValueError):
    """Bước nguồn không có kết quả: bước nhận bị BỎ QUA, nguyên nhân gốc nằm ở bước nguồn."""


def _receive(step: ToolStep, done: dict[str, StepResult]) -> dict[str, Received]:
    """Giá trị mọi tham số nhận qua dây ở lần chạy này. Không có số thì ném lỗi: KHÔNG lùi về giá trị cố định đã đặt."""
    out = {}
    for k in step.links:
        p = step.tool.param(k.param)
        if k.source == UNWIRED:
            raise ValueError(f"Chưa nối {p.label!r}")
        src = done[k.source]
        if not src.success:
            raise _SourceFailed(f"nguồn {k.source!r} của {p.label!r} " + ("bị bỏ qua" if src.skipped else f"lỗi: {src.result.message}"))
        try:
            x = number_at(src.result, k.output)
        except ValueError as exc:
            raise ValueError(f"{p.label!r} không nhận được số: {k.source} {exc}") from None
        out[k.param] = Received(k.apply(x, p), k.low, k.high, f"{k.formula()}, đo được {fmt(x)}")
    return out


def _with_received(tool: Tool, received: dict[str, Received]) -> Tool:
    """Bản sao của tool mang các giá trị vừa nhận, dùng cho đúng ảnh này: tool gốc giữ nguyên giá trị người dùng đặt. Ngoài giới hạn ⇒ ValueError."""
    if not received:
        return tool
    bad = [f"{tool.param(n).label!r} nhận {fmt(v.value)}, ngoài giới hạn {fmt(v.low)} … {fmt(v.high)} ({v.formula})"
           for n, v in received.items() if not v.ok]
    if bad:
        raise ValueError("; ".join(bad))
    tool = copy.copy(tool)
    tool.set_params(**{n: v.value for n, v in received.items()})
    return tool


def _check_entry(name: str, script: Script, entry: str) -> None:
    if not isinstance(script, Script) or script.entry != entry:
        raise ValueError(f"{name}: chỗ này cần code có hàm {entry}(ctx)")


def _run_code(code: Script, result: ToolResult, allowed: bool) -> None:
    """Chạy after_run rồi thêm đầu ra mới vào `result`. Code hỏng ⇒ bước LỖI; số đo gốc vẫn còn trong `result` để xem."""
    t0 = time.perf_counter()
    try:
        if not allowed:
            raise ValueError(CODE_OFF)
        values = run_tool_script(code, result).values
        result.values.update(values)
        result.code_units = dict(code.outputs)
    except ValueError as exc:
        result.success, result.message = False, str(exc)
    result.elapsed_ms += (time.perf_counter() - t0) * 1000


def _run_script(step: ScriptStep, done: dict[str, StepResult], allowed: bool) -> StepResult:
    """Như Gauge: nguồn nào không có kết quả ⇒ BỎ QUA, nguồn KHÔNG ĐẠT vẫn dùng được."""
    t0 = time.perf_counter()
    r, skipped = ToolResult("Script"), False
    try:
        inputs = script_inputs(step, done)
        if step.script is None:
            raise ValueError("Chưa có code: bấm đúp bước này để viết")
        if not allowed:
            raise ValueError(CODE_OFF)
        got = run_step_script(step.script, inputs)
        r.values, r.passed, r.code_units = got.values, got.passed, dict(step.script.outputs)
        r.message = "code kết luận không đạt" if got.passed is False else ""
    except _SourceFailed as exc:
        r.success, r.message, skipped = False, f"Bỏ qua: {exc}", True
    except ValueError as exc:
        r.success, r.message = False, str(exc)
    r.elapsed_ms = (time.perf_counter() - t0) * 1000
    return StepResult(step.name, "script", r, skipped=skipped, sources=tuple(k.source for k in step.inputs if k.source != UNWIRED))


def script_inputs(step: ScriptStep, done: dict[str, StepResult]) -> dict[str, float]:
    """Số mà mỗi đầu vào của bước Script nhận trên ảnh này. Thiếu số nào thì ném lỗi, không điền thay."""
    lost = [k.name for k in step.inputs if k.source == UNWIRED]
    if lost:
        raise ValueError("Chưa nối " + ", ".join(map(repr, lost)))
    out = {}
    for k in step.inputs:
        src = done[k.source]
        if not src.success:
            raise _SourceFailed(f"nguồn {k.source!r} " + ("bị bỏ qua" if src.skipped else f"lỗi: {src.result.message}"))
        try:
            out[k.name] = number_at(src.result, k.output)
        except ValueError as exc:
            raise ValueError(f"Đầu vào {k.name!r}: {k.source} {exc}") from None
    return out


def _output_value(step: StepResult | None, out: JobOutput) -> float | bool | str | None:
    if step is None or not step.success:
        return None
    text = step.result.values.get(out.output)
    if isinstance(text, str):                 # chuỗi từ CodeReader / Ocr (buổi 24). Rỗng = không đọc được, như mọi số đo thiếu
        return text or None
    if out.output == "passed":
        ok = read_output(step, Terminal("passed", BOOL))
        return None if ok is None else bool(ok)
    try:
        return number_at(step.result, out.output)
    except ValueError:
        return None


def _place_text(step: ToolStep) -> str:
    return (PLACE_IN if isinstance(step, GeometryStep) else ROI_IN).text


def _missing_inputs(step: FixtureStep | GaugeStep | GeometryStep) -> list[str]:
    """Các đầu vào NGUỒN chưa nối (không kể Fixture và dây vào tham số)."""
    if isinstance(step, (GaugeStep, GeometryStep)):
        terms = step.tool.source_terminals(getattr(step, "field", None))
    else:
        terms = FIXTURE_ONE if len(step.sources) == 1 else FIXTURE_TWO
    return [t.text for t, src in zip(terms, step.sources) if src == UNWIRED]


def _unwired_text(step: FixtureStep | GaugeStep | GeometryStep) -> str:
    return "Chưa nối " + ", ".join(repr(t) for t in _missing_inputs(step))


# --- nét vẽ --------------------------------------------------------------------------------------
def roi_outline(roi: ROI) -> list[list[tuple[float, float]]]:
    """Đường bao của ROI (một hoặc vài polyline khép kín / cung) để vẽ trên ảnh."""
    if isinstance(roi, RectROI):
        x0, y0, x1, y1 = roi.x - 0.5, roi.y - 0.5, roi.x + roi.width - 0.5, roi.y + roi.height - 0.5
        return [[(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]]
    if isinstance(roi, RotatedRectROI):
        c = [tuple(map(float, p)) for p in roi.corners()]
        return [c + [c[0]]]
    if isinstance(roi, CircleROI):
        t = np.linspace(0, 2 * np.pi, 73)
        return [[(float(roi.cx + roi.radius * np.cos(a)), float(roi.cy + roi.radius * np.sin(a))) for a in t]]
    if isinstance(roi, AnnulusROI):
        inner, outer = roi.outline(roi.r_inner), roi.outline(roi.r_outer)
        if roi.is_full:
            return [inner, outer]
        return [inner + outer[::-1] + [inner[0]]]
    if isinstance(roi, PolygonROI):
        pts = [tuple(map(float, p)) for p in roi.points]
        return [pts + [pts[0]]]
    return []


def roi_graphics(roi: ROI, color=COLOR_ROI, label: str = "") -> list[Graphic]:
    lines = roi_outline(roi)
    return [Graphic("polyline", pts, color, label=label if i == 0 else "") for i, pts in enumerate(lines)]


def axis_graphics(pose: Transform2D, length: float = 60.0, label: str = "") -> list[Graphic]:
    """Hai trục của hệ tọa độ fixture: x (đỏ, có đầu mũi tên) và y (lục), gốc tại điểm mốc."""
    ox, oy = pose.tx, pose.ty
    out = []
    for (ux, uy), color, name in (((1, 0), COLOR_AXIS_X, "x"), ((0, 1), COLOR_AXIS_Y, "y")):
        L = length if name == "x" else length * 0.6
        ex, ey = pose.apply_vector(ux * L, uy * L)
        tip = (float(ox + ex), float(oy + ey))
        # đầu mũi tên: hai vạch ngắn lùi lại 8 px, lệch ±25°
        hx, hy = pose.apply_vector(ux * (L - 8), uy * (L - 8))
        side = pose.apply_vector(-uy * 4, ux * 4)
        a1 = (float(ox + hx + side[0]), float(oy + hy + side[1]))
        a2 = (float(ox + hx - side[0]), float(oy + hy - side[1]))
        out.append(Graphic("polyline", [(float(ox), float(oy)), tip], color, label=label if name == "x" else ""))
        out.append(Graphic("polyline", [a1, tip, a2], color))
    return out
