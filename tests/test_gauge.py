"""Buổi 12: GaugeTool (đo từ kết quả bước khác, so dung sai) và GaugeStep trong Pipeline."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.synthetic import PLATE_GAUGES, make_plate, plate_gauge_pipeline
from vision_toolkit.core import AnnulusROI, Pipeline, Tool, ToolResult, Transform2D
from vision_toolkit.io.pipeline_file import load_pipeline, save_pipeline
from vision_toolkit.tools import CircleFinderTool, GaugeTool
from vision_toolkit.tools.gauge import line_angle_near, point_line_foot, value_from_result

ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / "vision_toolkit" / "jobs" / "buoi12_do_luong.json"
TRAIN_POSE = (320.0, 240.0, 0.0)
GAUGES = [g[0] for g in PLATE_GAUGES]


def pt(x, y):
    return ToolResult("CircleFinder", pose=Transform2D(x, y))


def ln(x, y, a):
    return ToolResult("LineFinder", pose=Transform2D(x, y, a), values={"angle_deg": a})


def num(**values):
    return ToolResult("Caliper", values=values)


# --- so dung sai -------------------------------------------------------------------------------------

@pytest.mark.parametrize("x, ok", [(24.0, True), (24.1, True), (23.9, True), (24.1001, False), (23.8999, False)])
def test_limits_are_inclusive(x, ok):
    r = GaugeTool(nominal=24, tol_minus=0.1, tol_plus=0.1).run_results([num(width=x)], "width")
    assert r.success and r.passed is ok
    assert bool(r.message) is (not ok)


def test_one_sided_and_asymmetric():
    at_least = GaugeTool(nominal=21, tol_minus=0, tol_plus=None)
    assert at_least.run_results([num(r=500.0)], "r").passed
    assert at_least.run_results([num(r=21.0)], "r").passed
    r = at_least.run_results([num(r=20.9)], "r")
    assert not r.passed and "dưới" in r.message
    g = GaugeTool(nominal=10, tol_minus=0.5, tol_plus=0.1)
    r = g.run_results([num(width=9.75)], "width")
    assert r.passed and r["usage"] == pytest.approx(0.5)          # dùng dung sai phía DƯỚI (0.5), không phải 0.1
    assert not g.run_results([num(width=10.2)], "width").passed


def test_bad_tolerance_rejected_and_old_kept():
    with pytest.raises(ValueError, match="ít nhất một giới hạn"):
        GaugeTool(tol_minus=None, tol_plus=None)
    g = GaugeTool(nominal=5, tol_minus=0.2)
    with pytest.raises(ValueError, match="≥ 0"):
        g.set_params(tol_minus=-0.5)
    assert g.tol_minus == 0.2


# --- hình học ----------------------------------------------------------------------------------------

def test_distance_and_point_line_invariant_under_motion():
    p1, p2, q, a = (10.0, 20.0), (40.0, 60.0), (0.0, 100.0), 0.0
    for T in (Transform2D(), Transform2D(33.3, -7.1, 143.0), Transform2D(-5, 8, -88.0)):
        m1, m2, mq = (tuple(map(float, T.apply(*p))) for p in (p1, p2, q))
        d = GaugeTool(mode="distance", nominal=50).run_results([pt(*m1), pt(*m2)])
        assert d["measured"] == pytest.approx(50, abs=1e-9) and d.passed
        h = GaugeTool(mode="point_line", nominal=80).run_results([pt(*m1), ln(*mq, a + T.angle_deg)])
        assert h["measured"] == pytest.approx(80, abs=1e-9)


def test_foot_is_perpendicular():
    p, q, a = (3.0, 4.0), (100.0, -20.0), 37.0
    f = point_line_foot(p, q, a)
    d = (math.cos(math.radians(a)), math.sin(math.radians(a)))
    assert (p[0] - f[0]) * d[0] + (p[1] - f[1]) * d[1] == pytest.approx(0, abs=1e-9)
    assert (f[0] - q[0]) * d[1] - (f[1] - q[1]) * d[0] == pytest.approx(0, abs=1e-9)      # chân nằm trên đường


@pytest.mark.parametrize("a1, a2, nominal, want", [
    (0.0, 89.99, 90, 89.99), (0.0, -89.99, 90, 90.01),            # cùng một cạnh đứng, LineFinder báo hai kiểu
    (179.9, 0.05, 0, 0.15), (176.0, -4.02, 0, -0.02), (10, 40, 30, 30), (40, 10, -30, -30)])
def test_line_angle_has_no_wrap_jump(a1, a2, nominal, want):
    assert line_angle_near(a1, a2, nominal) == pytest.approx(want, abs=1e-9)


# --- an toàn: không có số thì không bao giờ ĐẠT ----------------------------------------------------

@pytest.mark.parametrize("res, field, msg", [
    (num(width=None), "width", "không đo được"), (num(width=float("nan")), "width", "hữu hạn"),
    (num(width=1.0), "wdith", "Các số có sẵn"), (num(edges=[]), "edges.0.x", "không có kết quả")])
def test_missing_value_is_error_not_pass(res, field, msg):
    r = GaugeTool(nominal=0, tol_minus=None, tol_plus=1e6).run_results([res], field)
    assert not r.success and r.passed is None and msg in r.message


def test_circle_center_is_not_a_line():
    r = GaugeTool(mode="angle").run_results([pt(0, 0), ln(0, 0, 0)])
    assert not r.success and "không cho đường thẳng" in r.message


def test_nested_field_and_direct_run_refused():
    assert value_from_result(ToolResult("Blob", values={"blobs": [{"area": np.float64(5)}]}), "blobs.0.area") == 5
    r = GaugeTool().run(np.zeros((5, 5), np.uint8))
    assert not r.success and "Pipeline" in r.message


# --- Pipeline ----------------------------------------------------------------------------------------

def test_structure_checked_when_adding():
    p = Pipeline().add_tool("a", CircleFinderTool(), AnnulusROI(10, 10, 2, 5))
    with pytest.raises(ValueError, match="cần 2 nguồn"):
        p.add_gauge("g", GaugeTool(mode="distance"), "a")
    with pytest.raises(ValueError, match="cần `field`"):
        p.add_gauge("g", GaugeTool(), "a")
    with pytest.raises(ValueError, match="Chưa có bước"):
        p.add_gauge("g", GaugeTool(), "b", field="r")
    with pytest.raises(ValueError, match="add_gauge"):
        p.add_tool("g", GaugeTool())
    with pytest.raises(TypeError, match="GaugeTool"):
        p.add_gauge("g", CircleFinderTool(), "a", field="r")
    p.add_gauge("g", GaugeTool(nominal=3), "a", field="r")
    with pytest.raises(ValueError, match="là Gauge"):
        p.add_gauge("g2", GaugeTool(), "g", field="measured")
    assert p.names() == ["a", "g"]


@pytest.fixture(scope="module")
def pipe():
    return plate_gauge_pipeline(make_plate(TRAIN_POSE, seed=1), TRAIN_POSE)


def failed(res):
    return {n for n in GAUGES if res[n].passed is False}


@pytest.mark.parametrize("pose", [(346.3, 221.7, 0.0), (318.6, 243.2, 38.0), (324.4, 238.1, 176.0)])
def test_good_plate_passes_at_any_pose(pipe, pose):
    res = pipe.run(make_plate(pose, seed=21))
    assert res.passed, {n: res[n].message for n in GAUGES}


@pytest.mark.parametrize("kw, want", [
    ({"slot_width": 27.0}, {"g_rong_ranh"}),
    ({"slot_width": 24.2}, {"g_rong_ranh"}),
    ({"hole_r": 21.5}, {"g_r_phai"}),
    ({"hole_shift": (1.0, 0.0)}, {"g_kc_2lo"}),
    ({"hole_shift": (0.0, 1.0)}, {"g_lo_phai_canh", "g_song_song"}),       # khoảng cách 2 lỗ KHÔNG thấy lỗi này
])
def test_each_defect_fails_exactly_its_gauges(pipe, kw, want):
    res = pipe.run(make_plate((315.2, 244.7, -8.0), seed=22, **kw))
    assert res.success and not res.passed and failed(res) == want


def test_missing_mark_skips_all_gauges(pipe):
    res = pipe.run(make_plate((329.0, 241.5, 20.0), mark=False, seed=7))
    assert not res.success and not res.passed
    assert all(res.steps[n].skipped and res[n].passed is None for n in GAUGES)


def test_round_trip_and_versions(pipe, tmp_path):
    d = json.loads(save_pipeline(tmp_path / "p.json", pipe).read_text(encoding="utf-8"))
    assert d["version"] == 2
    p2, _ = load_pipeline(tmp_path / "p.json")
    assert p2.to_dict() == pipe.to_dict()
    old = json.loads((JOB.parent / "buoi11_tam_chi_tiet.json").read_text(encoding="utf-8"))
    assert old["version"] == 1 and Pipeline.from_dict(old).to_dict()["version"] == 1       # job cũ vẫn mở được


def test_loading_job_needs_no_manual_tool_import():
    """Bug có sẵn, lộ ra ở buổi 12: chỉ import io.pipeline_file thì registry rỗng ⇒ "Không biết Tool"."""
    code = ("from vision_toolkit.io.pipeline_file import load_pipeline; "
            f"print(len(load_pipeline({str(JOB)!r})[0].steps))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert out.stdout.strip() == "15", out.stderr


def test_gauge_tool_json():
    g = GaugeTool(mode="distance", nominal=240, tol_minus=None, tol_plus=0.15)
    assert Tool.from_dict(json.loads(json.dumps(g.to_dict()))).get_params() == g.get_params()
