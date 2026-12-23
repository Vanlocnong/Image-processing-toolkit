"""Pipeline — chạy tuần tự nhiều bước, bước sau dùng kết quả bước trước (buổi 11, Giai đoạn 4).

Ba loại bước:

    ToolStep(name, tool, roi, fixture=None)
        chạy tool trên ảnh. Nếu có `fixture` (tên một FixtureStep phía trên): ROI vẽ trên ảnh train được
        dời/xoay theo vật trước khi chạy: roi_now = roi.transformed(T).
    FixtureStep(name, sources)
        không xử lý ảnh: đọc kết quả của 1 hoặc 2 ToolStep phía trên để ra pose_now, rồi T = pose_now @ pose_train⁻¹.
          1 nguồn  : pose của tool đó (PatternMatch: vị trí + góc; CircleFinder/Blob: chỉ vị trí)
          2 nguồn  : gốc = điểm 1, trục x hướng về điểm 2 (vị trí + góc từ hai điểm xa nhau)
    GaugeStep(name, tool, sources, field=None)          (buổi 12)
        không xử lý ảnh: đo từ kết quả 1 hoặc 2 bước phía trên (kể cả Fixture) rồi so dung sai ⇒ passed.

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

Nguyên tắc AN TOÀN: Fixture không đặt được (không thấy dấu định vị) ⇒ mọi bước dùng nó bị BỎ QUA và báo lỗi,
KHÔNG chạy với ROI chưa dời hay với T của ảnh trước. Đo nhầm chỗ mà vẫn báo OK nguy hiểm hơn nhiều so với báo lỗi.
Pipeline không giữ trạng thái giữa hai lần run (trừ pose_train): mỗi ảnh tính lại từ đầu.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .fixture import Fixture, FixtureError, offset_from_train, pose_from_points, pose_from_result
from .roi import ROI, AnnulusROI, CircleROI, PolygonROI, RectROI, RotatedRectROI
from .tool import Graphic, ResultTool, Tool, ToolResult
from .transform import Transform2D

COLOR_ROI = (0, 200, 255)          # ROI đã dời theo fixture (xanh lơ)
COLOR_AXIS_X = (255, 80, 80)       # trục x của fixture (đỏ)
COLOR_AXIS_Y = (80, 220, 80)       # trục y của fixture (lục)

DAT, KHONG_DAT, LOI = "ĐẠT", "KHÔNG ĐẠT", "LỖI"      # kết luận cho cả ảnh: viewer, CSV, tự kiểm tra dùng chung

FORMAT = "vision_toolkit.pipeline"
VERSION = 2                        # 2 (buổi 12): thêm bước "gauge". File không có gauge vẫn ghi version 1.


@dataclass
class ToolStep:
    name: str
    tool: Tool
    roi: ROI | None = None            # vẽ trên ảnh TRAIN (tọa độ ảnh train)
    fixture: str | None = None        # tên FixtureStep; None = ROI đứng yên theo ảnh


@dataclass
class FixtureStep:
    name: str
    sources: tuple[str, ...]          # 1 hoặc 2 tên ToolStep phía trên
    fixture: Fixture = field(default_factory=Fixture)
    axis_length: float = 60.0         # độ dài trục vẽ trên ảnh (px), chỉ để nhìn


@dataclass
class GaugeStep:
    name: str
    tool: ResultTool                  # GaugeTool (tools/gauge.py); core không import tools, chỉ biết giao diện này
    sources: tuple[str, ...]          # tên bước phía trên (ToolStep hoặc FixtureStep)
    field: str | None = None          # mode "value": tên kết quả cần lấy, vd. "width"


@dataclass
class StepResult:
    """Kết quả một bước. `result` luôn là ToolResult (bước Fixture cũng vậy) để bảng kết quả xử lý chung một kiểu.

    roi        ROI THỰC SỰ dùng trên ảnh này (đã dời theo fixture)
    transform  T đã áp lên ROI (ToolStep) hoặc T do bước này tính ra (FixtureStep); None nếu không có
    skipped    True = không chạy vì fixture phía trên lỗi
    """
    name: str
    kind: str                         # "tool" | "fixture" | "gauge"
    result: ToolResult
    roi: ROI | None = None
    transform: Transform2D | None = None
    skipped: bool = False
    sources: tuple[str, ...] = ()     # tên bước mà Fixture / Gauge này lấy kết quả: để lần ngược về nguyên nhân gốc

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

    def __getitem__(self, name: str) -> ToolResult:
        return self.steps[name].result

    @property
    def success(self) -> bool:
        """Mọi bước chạy được (không lỗi, không bị bỏ qua)."""
        return all(s.success for s in self.steps.values())

    @property
    def passed(self) -> bool:
        """Đạt: mọi bước chạy được VÀ không bước nào báo passed=False."""
        return self.success and all(s.result.passed is not False for s in self.steps.values())

    @property
    def verdict(self) -> str:
        """Ba kết luận, không phải hai: LỖI (không đo được) khác KHÔNG ĐẠT (đo được, ngoài dung sai)."""
        return DAT if self.passed else KHONG_DAT if self.success else LOI

    def graphics(self, rois: bool = True) -> list[Graphic]:
        """Gộp nét vẽ của mọi bước; mỗi bước có thêm ROI đã dời (xanh lơ, ghi tên bước)."""
        out = []
        for s in self.steps.values():
            if rois and s.roi is not None:
                out += roi_graphics(s.roi, COLOR_ROI, s.name)
            if s.success or s.kind != "fixture":
                out += s.result.graphics
        return out

    def to_dict(self) -> dict:
        return {"success": self.success, "passed": self.passed, "elapsed_ms": round(self.elapsed_ms, 3),
                "steps": {n: {"kind": s.kind, "skipped": s.skipped, **s.result.to_dict(),
                              "transform": s.transform.to_dict() if s.transform else None}
                          for n, s in self.steps.items()}}


class Pipeline:
    def __init__(self, name: str = "pipeline", steps: list | None = None):
        self.name = name
        self.steps: list[ToolStep | FixtureStep | GaugeStep] = []
        for s in steps or []:
            self._add(s)

    # --- dựng pipeline ---------------------------------------------------------------------------
    def add_tool(self, name: str, tool: Tool, roi: ROI | None = None, fixture: str | None = None) -> "Pipeline":
        return self._add(ToolStep(name, tool, roi, fixture))

    def add_fixture(self, name: str, *sources: str, train_pose: Transform2D | None = None) -> "Pipeline":
        return self._add(FixtureStep(name, tuple(sources), Fixture(train_pose)))

    def add_gauge(self, name: str, tool: ResultTool, *sources: str, field: str | None = None) -> "Pipeline":
        return self._add(GaugeStep(name, tool, tuple(sources), field))

    def _add(self, step) -> "Pipeline":
        """Kiểm tra ngay lúc thêm (không đợi lúc chạy): tên trùng, tham chiếu tới bước chưa có / sai loại, sai loại ROI."""
        if not step.name or step.name in self.names():
            raise ValueError(f"Tên bước {step.name!r} rỗng hoặc trùng")
        if isinstance(step, ToolStep):
            if isinstance(step.tool, ResultTool):
                raise ValueError(f"{step.name}: {step.tool.name} đo từ kết quả bước khác, thêm bằng add_gauge")
            step.tool.check_roi(step.roi)
            if step.fixture is not None and not isinstance(self._get(step.fixture), FixtureStep):
                raise ValueError(f"{step.name}: {step.fixture!r} không phải bước Fixture")
            if step.fixture is not None and step.roi is None:
                raise ValueError(f"{step.name}: dùng fixture thì cần ROI (không có ROI thì không có gì để dời)")
        elif isinstance(step, FixtureStep):
            if len(step.sources) not in (1, 2):
                raise ValueError(f"{step.name}: Fixture cần 1 hoặc 2 nguồn, nhận {len(step.sources)}")
            for src in step.sources:
                if not isinstance(self._get(src), ToolStep):
                    raise ValueError(f"{step.name}: nguồn {src!r} không phải một bước Tool")
        elif isinstance(step, GaugeStep):
            if not isinstance(step.tool, ResultTool):
                raise TypeError(f"{step.name}: add_gauge cần GaugeTool, nhận {type(step.tool).__name__}")
            try:
                step.tool.check_sources(len(step.sources), step.field)
            except ValueError as exc:
                raise ValueError(f"{step.name}: {exc}") from None
            for src in step.sources:
                if isinstance(self._get(src), GaugeStep):
                    raise ValueError(f"{step.name}: nguồn {src!r} là Gauge, cần bước Tool hoặc Fixture")
        else:
            raise TypeError(f"Bước phải là ToolStep, FixtureStep hoặc GaugeStep, nhận {type(step).__name__}")
        self.steps.append(step)
        return self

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
        return all(s.fixture.trained for s in self.steps if isinstance(s, FixtureStep))

    # --- chạy ------------------------------------------------------------------------------------
    def train(self, image: np.ndarray) -> PipelineResult:
        """Chạy trên ảnh train và lấy pose của từng Fixture làm pose_train.

        Chạy theo thứ tự nên fixture trên được train xong (T = I trên ảnh này) trước khi fixture dưới đo nguồn của nó.
        Fixture nào không đặt được ⇒ FixtureError, pose_train cũ giữ nguyên (không train "nửa vời").
        """
        old = {s.name: s.fixture.train_pose for s in self.steps if isinstance(s, FixtureStep)}
        try:
            res = self._run(image, training=True)
            bad = [s for s in res.steps.values() if s.kind == "fixture" and not s.success]
            if bad:
                raise FixtureError(f"Không train được Fixture {bad[0].name}: {bad[0].result.message}")
            return res
        except Exception:
            for s in self.steps:
                if isinstance(s, FixtureStep):
                    s.fixture.train_pose = old[s.name]
            raise

    def run(self, image: np.ndarray) -> PipelineResult:
        if not self.trained:
            raise FixtureError("Pipeline chưa train: gọi train(ảnh_train) trước (hoặc nạp file có train_pose)")
        return self._run(image, training=False)

    def _run(self, image: np.ndarray, training: bool) -> PipelineResult:
        t0 = time.perf_counter()
        done: dict[str, StepResult] = {}
        for step in self.steps:
            if isinstance(step, ToolStep):
                done[step.name] = self._run_tool(step, image, done)
            elif isinstance(step, FixtureStep):
                done[step.name] = self._run_fixture(step, done, training)
            else:
                done[step.name] = self._run_gauge(step, done)
        return PipelineResult(done, (time.perf_counter() - t0) * 1000)

    @staticmethod
    def _run_tool(step: ToolStep, image: np.ndarray, done: dict[str, StepResult]) -> StepResult:
        if step.fixture is None:
            return StepResult(step.name, "tool", step.tool.run(image, step.roi), step.roi)
        fx = done[step.fixture]
        if not fx.success:
            r = ToolResult(step.tool.name, success=False,
                           message=f"Bỏ qua: Fixture {step.fixture!r} không đặt được ({fx.result.message})")
            return StepResult(step.name, "tool", r, None, None, skipped=True)
        T = fx.transform
        roi = step.roi.transformed(T)
        return StepResult(step.name, "tool", step.tool.run(image, roi), roi, T)

    @staticmethod
    def _run_fixture(step: FixtureStep, done: dict[str, StepResult], training: bool) -> StepResult:
        t0 = time.perf_counter()
        try:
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
                       graphics=axis_graphics(pose, step.axis_length, step.name))
        r.elapsed_ms = (time.perf_counter() - t0) * 1000
        return StepResult(step.name, "fixture", r, None, T, sources=step.sources)

    @staticmethod
    def _run_gauge(step: GaugeStep, done: dict[str, StepResult]) -> StepResult:
        """Nguồn nào không có kết quả ⇒ BỎ QUA. Nguồn KHÔNG ĐẠT (passed=False) vẫn đo được nên vẫn gauge."""
        for n in step.sources:
            if not done[n].success:
                why = "bị bỏ qua" if done[n].skipped else f"lỗi: {done[n].result.message}"
                r = ToolResult(step.tool.name, success=False, message=f"Bỏ qua: nguồn {n!r} {why}")
                return StepResult(step.name, "gauge", r, skipped=True, sources=step.sources)
        r = step.tool.run_results([done[n].result for n in step.sources], step.field)
        return StepResult(step.name, "gauge", r, sources=step.sources)

    # --- lưu / nạp -------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        steps = []
        for s in self.steps:
            if isinstance(s, ToolStep):
                steps.append({"type": "tool", "name": s.name, "tool": s.tool.to_dict(),
                              "roi": s.roi.to_dict() if s.roi else None, "fixture": s.fixture})
            elif isinstance(s, GaugeStep):
                steps.append({"type": "gauge", "name": s.name, "tool": s.tool.to_dict(),
                              "sources": list(s.sources), "field": s.field})
            else:
                tp = s.fixture.train_pose
                steps.append({"type": "fixture", "name": s.name, "sources": list(s.sources),
                              "train_pose": {k: float(v) for k, v in tp.to_dict().items()} if tp else None})
        version = 2 if any(isinstance(s, GaugeStep) for s in self.steps) else 1
        return {"format": FORMAT, "version": version, "name": self.name, "steps": steps}

    @staticmethod
    def from_dict(d: dict) -> "Pipeline":
        if d.get("format") != FORMAT:
            raise ValueError(f"Không phải file Pipeline của Vision Toolkit (format = {d.get('format')!r})")
        if d.get("version", 0) > VERSION:
            raise ValueError(f"File version {d['version']} mới hơn phần mềm (đọc được tới {VERSION})")
        p = Pipeline(d.get("name", "pipeline"))
        for i, s in enumerate(d.get("steps", [])):
            kind = s.get("type")
            try:
                if kind == "tool":
                    roi = ROI.from_dict(s["roi"]) if s.get("roi") else None
                    p.add_tool(s["name"], Tool.from_dict(s["tool"]), roi, s.get("fixture"))
                elif kind == "fixture":
                    tp = Transform2D(**s["train_pose"]) if s.get("train_pose") else None
                    p.add_fixture(s["name"], *s["sources"], train_pose=tp)
                elif kind == "gauge":
                    p.add_gauge(s["name"], Tool.from_dict(s["tool"]), *s["sources"], field=s.get("field"))
                else:
                    raise ValueError(f"loại bước {kind!r} không hợp lệ (cần 'tool', 'fixture' hoặc 'gauge')")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Bước {i + 1} ({s.get('name', '?')}): {exc}") from None
        return p

    def __repr__(self) -> str:
        return f"Pipeline({self.name!r}, {len(self.steps)} bước: {', '.join(self.names())})"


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
