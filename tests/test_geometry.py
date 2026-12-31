"""Buổi 25: tool dựng hình (CreateLine, CreateCircle, IntersectLineLine), bước dựng hình trong job và trên viewer."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from vision_toolkit.core import Pipeline, RectROI, Tool, ToolResult, Transform2D, job_edit
from vision_toolkit.core.links import ParamLink
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI, UNWIRED
from vision_toolkit.core.terminals import job_graph
from vision_toolkit.io.image_source import load_gray
from vision_toolkit.io.job_config import load_job
from vision_toolkit.tools import CreateCircleTool, CreateLineTool, GaugeTool, HistogramTool, IntersectLineLineTool
from vision_toolkit.tools.geometry import circle_through, clip_to_image, intersect

ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / "vision_toolkit" / "jobs" / "buoi25_dung_hinh.json"
PLATE = ROOT / "samples" / "plate"
SIZE = (640, 480)


def point(x, y):
    return ToolResult("Blob", pose=Transform2D(x, y))


def line(x, y, a):
    return ToolResult("LineFinder", pose=Transform2D(x, y, a))


def build(tool, *sources, T=None):
    return tool.run_geometry(list(sources), T, SIZE)


@pytest.fixture
def job():
    return load_job(JOB).pipeline


@pytest.fixture(scope="module")
def train_image():
    return load_gray(PLATE / "train.png")


# --- toán ---

def test_line_through_two_points_goes_from_first_to_second():
    r = build(CreateLineTool(mode="points"), point(100, 100), point(100, 50))
    assert (r["x"], r["y"], r["angle_deg"]) == pytest.approx((100, 100, -90))
    assert build(CreateLineTool(mode="points"), point(100, 50), point(100, 100))["angle_deg"] == pytest.approx(90)
    r = build(CreateLineTool(mode="points"), point(100, 100), point(100.3, 100.3))
    assert not r.success and "trùng nhau" in r.message


@pytest.mark.parametrize("given,want", [(0, 30), (90, 120), (-90, -60), (170, -160)])
def test_line_relative_to_another_line(given, want):
    r = build(CreateLineTool(mode="point_line", angle_deg=given), point(10, 20), line(300, 300, 30))
    assert (r["x"], r["y"], r["angle_deg"]) == pytest.approx((10, 20, want))


def test_line_at_fixed_angle_and_by_numbers():
    assert build(CreateLineTool(mode="point_angle", angle_deg=45), point(1, 2))["angle_deg"] == 45
    tool = CreateLineTool(mode="numbers", x=100, y=50, angle_deg=10)
    r = build(tool, T=Transform2D.rotation_about(100, 50, 90))
    assert (r["x"], r["y"], r["angle_deg"]) == pytest.approx((100, 50, 100))
    r = build(tool, T=Transform2D(7, -3, 0))
    assert (r["x"], r["y"], r["angle_deg"]) == pytest.approx((107, 47, 10))


def test_intersection_does_not_depend_on_which_way_a_line_points():
    """LineFinder có thể trả 89.9° hoặc −90.1° cho cùng một cạnh: giao điểm và góc phải như nhau."""
    for a in (89.9, -90.1):
        r = build(IntersectLineLineTool(), line(0, 50, 0), line(200, 300, a))
        x = 200 + (50 - 300) / math.tan(math.radians(89.9))
        assert (r["x"], r["y"], r["angle_deg"]) == pytest.approx((x, 50, 89.9))


def test_near_parallel_lines_are_an_error_not_a_far_away_point():
    for b in (0.0, 4.9, -4.9, 179.0):
        r = build(IntersectLineLineTool(), line(0, 50, 0), line(0, 80, b))
        assert not r.success and "song song" in r.message and r.pose is None
    assert build(IntersectLineLineTool(), line(0, 50, 0), line(0, 80, 5.1)).success
    assert not build(IntersectLineLineTool(min_angle=0.1), line(0, 50, 0), line(0, 80, 0)).success


def test_a_point_is_not_a_line():
    r = build(IntersectLineLineTool(), line(0, 50, 0), point(5, 5))
    assert not r.success and "không cho đường thẳng" in r.message


def test_circle_through_three_points():
    t = np.deg2rad([10, 130, 250])
    cx, cy, r, gain = circle_through([(5000 + 30 * np.cos(a), -20 + 30 * np.sin(a)) for a in t])
    assert (cx, cy, r) == pytest.approx((5000, -20, 30))
    assert gain == pytest.approx(math.sqrt(4 / 3))           # ba điểm cách đều: hai hướng, mỗi hướng phương sai 2/3
    r = build(CreateCircleTool(mode="points"), *(point(100 + 50 * np.cos(a), 100 + 50 * np.sin(a)) for a in t))
    assert (r["cx"], r["cy"], r["r"]) == pytest.approx((100, 100, 50))


@pytest.mark.parametrize("pts", [[(0, 0), (10, 10), (20, 20)], [(0, 0), (100, 0), (50, 0.2)], [(0, 0), (0.2, 0), (50, 40)], [(5, 5)] * 3])
def test_three_points_on_a_line_or_on_top_of_each_other_are_refused(pts):
    r = build(CreateCircleTool(mode="points"), *(point(*p) for p in pts))
    assert not r.success and r.pose is None


def test_error_gain_predicts_the_real_scatter():
    """error_gain là công thức: so với độ tản thật khi rung các đầu vào 0.05 px."""
    rng, s = np.random.default_rng(1), 0.05
    true = np.array([(300 + 80 * np.cos(a), 200 + 80 * np.sin(a)) for a in np.deg2rad([0, 40, 95])])
    gain = circle_through(true)[3]
    c = np.array([circle_through(true + rng.normal(0, s, (3, 2)))[:2] for _ in range(4000)])
    assert np.sqrt(((c - (300, 200)) ** 2).sum(axis=1).mean()) == pytest.approx(gain * s, rel=0.05)
    p = []
    for _ in range(4000):                                    # hai đường gặp nhau 20°, mỗi đường rung theo phương vuông góc với nó
        e1, e2, a = *rng.normal(0, s, 2), math.radians(20)
        p.append(intersect((0, e1), 0, (-math.sin(a) * e2, math.cos(a) * e2), 20)[0])
    got = build(IntersectLineLineTool(), line(0, 0, 0), line(0, 0, 20))["error_gain"]
    assert np.sqrt((np.array(p) ** 2).sum(axis=1).mean()) == pytest.approx(got * s, rel=0.05)


def test_drawn_line_is_clipped_to_the_image():
    assert clip_to_image((100, 100), 0, SIZE) == [(-0.5, 100), (639.5, 100)]
    assert clip_to_image((100, -50), 0, SIZE) == []
    a, b = clip_to_image((-1000, -1000), 45, SIZE)
    assert a == pytest.approx((-0.5, -0.5)) and b == pytest.approx((479.5, 479.5))


@pytest.mark.parametrize("tool", [CreateLineTool(mode="numbers", x=1.5), CreateCircleTool(mode="points"), IntersectLineLineTool(min_angle=10)])
def test_round_trip_through_json(tool):
    back = Tool.from_dict(json.loads(json.dumps(tool.to_dict())))
    assert type(back) is type(tool) and back.get_params() == tool.get_params()


# --- trong job ---

def test_sample_job_finds_corners_that_are_not_in_the_image(job):
    """So với tư thế thật của tấm trong từng ảnh, kể cả khi tấm xoay 176°."""
    truth = json.loads((PLATE / "ground_truth.json").read_text(encoding="utf-8"))["images"]
    want = {"goc_tren_trai": (-190, -120), "goc_tren_phai": (190, -120), "goc_duoi_trai": (-190, 120), "tam_tam": (0, 0), "giua_hai_lo": (0, 60)}
    for name in ("train", "lech_2_xoay_nho", "lech_4_xoay_lon", "lech_5_nguoc", "lech_6_xoay_lech"):
        res, T = job.run(load_gray(PLATE / f"{name}.png")), Transform2D(*truth[name]["pose"])
        assert res.verdict == DAT, name
        for step, uv in want.items():
            x, y = T.apply(*uv)
            assert math.hypot(res[step]["x" if "x" in res[step].values else "cx"] - x, res[step].pose.ty - y) < 0.06, (name, step)


def test_sample_job_catches_a_shifted_hole_and_skips_when_the_part_is_lost(job):
    res = job.run(load_gray(PLATE / "loi_lo_khoan_lech.png"))
    assert res.verdict == KHONG_DAT and res["g_goc_toi_lo_trai"].passed
    assert res["g_goc_toi_lo_phai"].passed is False and res["g_hai_lo_song_song"].passed is False
    res = job.run(load_gray(PLATE / "loi_mat_dau_F.png"))
    assert res.verdict == LOI and all(res.steps[n].skipped for n in ("goc_tren_trai", "tam_tam", "noi_hai_lo", "vong_dem"))


def test_job_file_round_trip_and_version(job, train_image):
    d = json.loads(json.dumps(job.to_dict()))
    assert d["version"] == 7                                  # phần mềm cũ từ chối mở, không đọc sai
    back = Pipeline.from_dict(d)
    assert back.to_dict() == job.to_dict() and job_graph(back) == job_graph(job)
    assert all(k.ok for k in job_graph(job).links)
    a, b = (p.run(train_image).to_dict()["steps"] for p in (job, back))
    assert all(a[n]["values"] == b[n]["values"] for n in a)


def small(train_pose=None):
    """Một Fixture bám điểm, và một vòng tròn gõ số đi theo Fixture đó."""
    from vision_toolkit.tools import BlobTool
    p = Pipeline("t")
    p.add_tool("dom", BlobTool(polarity="dark"))
    p.add_fixture("fx", "dom", train_pose=train_pose)
    p.add_geometry("vong", CreateCircleTool(mode="numbers", cx=60, cy=40, radius=10), fixture="fx")
    return p


def spot(x, y):
    img = np.full((120, 160), 220, np.uint8)
    img[y - 5:y + 6, x - 5:x + 6] = 20
    return img


def test_typed_numbers_follow_the_fixture_like_a_roi():
    p = small()
    p.train(spot(50, 50))
    assert (p.run(spot(50, 50))["vong"]["cx"], p.run(spot(50, 50))["vong"]["cy"]) == pytest.approx((60, 40))
    r = p.run(spot(71, 43))["vong"]
    assert (r["cx"], r["cy"], r["r"]) == pytest.approx((81, 33, 10), abs=0.01)


def test_losing_the_fixture_is_an_error_not_a_shape_standing_still():
    p = small()
    p.train(spot(50, 50))
    job_edit.remove_step(p, "fx")
    assert p.step("vong").fixture == UNWIRED and p.unwired() == [("vong", "Dời theo")]
    res = p.run(spot(50, 50), partial=True)
    assert res.steps["vong"].status == LOI and "Dời theo" in res["vong"].message
    job_edit.disconnect(p, "vong", "roi_T")                   # người dùng chủ động chọn đứng yên
    assert p.run(spot(71, 43))["vong"]["cx"] == 60


def test_radius_takes_a_measured_number_within_limits(job, train_image):
    res = job.run(train_image)
    assert res["vong_dem"]["r"] == pytest.approx(1.5 * res["lo_phai"]["r"])
    job_edit.link_param(job, "vong_dem", ParamLink("radius", "lo_phai", "r", 40, 50, gain=1.5))
    st = job.run(train_image).steps["vong_dem"]
    assert st.status == LOI and "ngoài giới hạn" in st.result.message


def test_which_parameters_accept_a_wire():
    nen = ("nen", "mean", 0, 255)
    for tool, param, why in ((CreateCircleTool(mode="points"), "radius", "không có tác dụng"),
                             (CreateCircleTool(mode="numbers"), "cx", "ảnh train"), (CreateLineTool(mode="numbers"), "angle_deg", "ảnh train"),
                             (CreateCircleTool(mode="numbers"), "radius", ""), (CreateLineTool(mode="point_line"), "angle_deg", "")):
        p = Pipeline("t").add_tool("nen", HistogramTool())
        job_edit.insert_step(p, job_edit.new_geometry(p, "h", tool))
        got = job_edit.param_error(p, *nen[:2], "h", param)
        assert (why in got) if why else not got, (tool, param, got)


def test_pipeline_refuses_bad_geometry_steps():
    p = Pipeline("t").add_tool("nen", HistogramTool())
    p.add_gauge("g", GaugeTool(nominal=1), "nen", field="mean")
    with pytest.raises(ValueError, match="cần 2 nguồn"):
        p.add_geometry("a", IntersectLineLineTool(), "nen")
    with pytest.raises(ValueError, match="chỉ cho ra số"):
        p.add_geometry("a", CreateCircleTool(), "g")
    with pytest.raises(ValueError, match="add_geometry"):
        p.add_tool("a", CreateLineTool(), RectROI(0, 0, 5, 5))
    with pytest.raises(TypeError):
        p.add_gauge("a", CreateLineTool(), "nen", "nen")
    with pytest.raises(TypeError):
        p.add_geometry("a", GaugeTool(mode="distance"), "nen", "nen")
    assert p.names() == ["nen", "g"]


def test_changing_mode_keeps_only_wires_that_still_make_sense(job):
    assert job_edit.set_geometry(job, "truc_giua", mode="points") == []
    assert job.step("truc_giua").sources == ("tam_tam", UNWIRED)            # đường thẳng không thay cho điểm 2
    job_edit.set_geometry(job, "truc_giua", mode="numbers", x=5)
    s = job.step("truc_giua")
    assert s.sources == () and s.fixture == UNWIRED and s.tool.x == 5       # job có Fixture: bắt người dùng chọn
    job_edit.set_geometry(job, "truc_giua", mode="point_angle")
    assert job.step("truc_giua").fixture is None
    with pytest.raises(ValueError, match="không có tác dụng"):
        job_edit.set_geometry(job, "vong_dem", mode="points")               # đang có dây vào bán kính


def test_same_source_twice_only_where_it_makes_sense():
    p = small()
    job_edit.insert_step(p, job_edit.new_geometry(p, "truc_y", CreateLineTool(mode="point_line", angle_deg=90)))
    job_edit.connect(p, "fx", "pose", "truc_y", "src0")
    job_edit.connect(p, "fx", "x_axis", "truc_y", "src1")
    p.train(spot(50, 50))
    assert p.run(spot(50, 50))["truc_y"]["angle_deg"] == pytest.approx(90)
    job_edit.insert_step(p, job_edit.new_geometry(p, "d", CreateLineTool(mode="points")))
    job_edit.connect(p, "fx", "pose", "d", "src0")
    assert "không được cùng lấy" in job_edit.connect_error(p, "fx", "pose", "d", "src1")


def test_fixture_on_a_built_corner_retrains_when_the_edge_changes(job, train_image):
    """Góc dựng từ cạnh, Fixture bám góc: đổi ROI của cạnh thì pose_train cũ không còn đúng, dù Fixture không nối thẳng vào cạnh."""
    job_edit.insert_step(job, job_edit.new_fixture("fx_goc", 2))
    job_edit.connect(job, "goc_tren_trai", "pose", "fx_goc", "src0")
    job_edit.connect(job, "goc_tren_phai", "pose", "fx_goc", "src1")
    job.train_missing(train_image)
    assert job.trained and job.run(train_image)["fx_goc"]["angle_deg"] == pytest.approx(0, abs=0.02)
    edge = job.step("canh_trai")
    tool = copy.copy(edge.tool)
    tool.set_params(n_calipers=6)
    assert job_edit.replace_tool(job, "canh_trai", tool, edge.roi) == ["fx_goc"]
    job.train_missing(train_image)
    assert job_edit.set_geometry(job, "goc_tren_trai", min_angle=20) == ["fx_goc"]
    job.train_missing(train_image)
    assert job_edit.replace_tool(job, "vet_ban", job.step("vet_ban").tool, job.step("vet_ban").roi) == []


def test_deleting_and_renaming_a_source_reaches_geometry_steps(job, train_image):
    job_edit.rename_step(job, "canh_tren", "canh_A")
    assert job.step("goc_tren_trai").sources == ("canh_A", "canh_trai") and job.run(train_image).verdict == DAT
    assert set(job_edit.remove_step(job, "canh_A")) == {"goc_tren_trai", "goc_tren_phai", "truc_giua", "g_hai_lo_song_song"}
    res = job.run(train_image, partial=True)
    assert res.steps["goc_tren_trai"].status == LOI and res.steps["tam_tam"].skipped and res.verdict == LOI


def test_no_code_on_geometry_steps(job):
    from vision_toolkit.core.script import AFTER_RUN, Script
    with pytest.raises(ValueError, match="Script"):
        job_edit.set_code(job, "tam_tam", Script("def after_run(ctx):\n    ctx.out['a'] = 1", AFTER_RUN))


# --- viewer ---

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox                # noqa: E402

from tests.test_job_edit import drag, find                                     # noqa: E402
from vision_toolkit.gui import viewer                                          # noqa: E402
from vision_toolkit.gui.geometry_dialog import GEOMETRY_MODES, NOTES, GeometryDialog      # noqa: E402
from vision_toolkit.gui.tool_registry import GEOMETRY                          # noqa: E402


@pytest.fixture
def win(monkeypatch):
    app = QApplication.instance() or QApplication([])
    w = viewer.MainWindow()
    w.boxes = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: w.boxes.append(a[2]))
    w.resize(1500, 950)
    w.show()
    assert w.load_pipeline_file(JOB)
    app.processEvents()
    yield w
    w.close()


def test_every_mode_has_a_menu_line_and_a_note():
    for name, spec in GEOMETRY.items():
        modes = next((p.choices for p in spec.tool_cls.PARAMS if p.name == "mode"), ("",))
        assert tuple(GEOMETRY_MODES[name]) == modes
        assert all(NOTES[name, m] for m in modes)


def test_build_a_corner_with_the_mouse(win):
    t = win.pipe_tree
    t.setCurrentItem(find(t, "lo_trai"))             # đang chọn một bước nguồn ở trên: bước mới vẫn phải nằm dưới mọi cạnh
    assert win.add_geometry_step("IntersectLineLine") and win.pipeline_result.verdict == LOI
    name = t.current_step()
    drag(t, find(t, "canh_phai", "pose"), find(t, name, "src0", True))
    drag(t, find(t, "canh_duoi", "pose"), find(t, name, "src1", True))
    assert win.pipeline_result.verdict == DAT
    assert (win.pipeline_result[name]["x"], win.pipeline_result[name]["y"]) == pytest.approx((510, 360), abs=0.06)
    drag(t, find(t, "lo_trai", "pose"), find(t, name, "src0", True))
    assert "một điểm không có góc" in win.statusBar().currentMessage()
    for _ in range(3):
        win.undo()
    assert not win.unsaved_changes()


def test_dialog_changes_only_what_the_user_changed(win, monkeypatch):
    def edit(dlg):
        assert dlg.spins["angle_deg"].isEnabled() and not dlg.spins["x"].isEnabled()
        dlg.spins["angle_deg"].setValue(80)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(GeometryDialog, "exec", edit)
    win.activate_step("truc_giua")
    assert win.pipeline.step("truc_giua").tool.angle_deg == 80 and win.pipeline_result.verdict == KHONG_DAT
    win.undo()
    monkeypatch.setattr(GeometryDialog, "exec", lambda dlg: QDialog.DialogCode.Accepted)
    win.activate_step("truc_giua")
    assert not win.unsaved_changes()


def test_dialog_locks_a_wired_radius(win):
    dlg = GeometryDialog(win.pipeline.step("vong_dem"), win)
    assert not dlg.spins["radius"].isEnabled() and "Bán kính" in dlg.note.text() and dlg.changes() == {}


def test_right_click_menu_and_table(win):
    t = win.pipe_tree
    texts = [a.text() for a in t.build_menu(find(t, "vong_dem")).actions()]
    assert "Sửa cách dựng…" in texts and "Cho tham số nhận số đo…" in texts and "Viết code…" not in texts
    i = win.pipeline.names().index("goc_tren_trai")
    win.pipe_table.selectRow(i)
    assert win.pipe_table.item(i, 3).text() == "IntersectLineLine ← canh_tren, canh_trai"
    assert [win.table.item(k, 0).text() for k in range(win.table.rowCount())][-1] == "sai số nhân lên"


def test_folder_run_writes_built_measurements(job, tmp_path):
    import shutil

    from vision_toolkit.core.batch import run_batch
    from vision_toolkit.io.image_source import FolderSource
    from vision_toolkit.io.result_logger import ResultLogger
    (tmp_path / "anh").mkdir()
    for name in ("train", "loi_lo_khoan_lech"):
        shutil.copy(PLATE / f"{name}.png", tmp_path / "anh")
    with ResultLogger(tmp_path / "kq", job) as log:
        counts = run_batch(job, FolderSource(tmp_path / "anh"), log.add).counts
    assert (counts[DAT], counts[KHONG_DAT]) == (1, 1)
    assert "goc_tren_trai,IntersectLineLine,OK,error_gain" in (tmp_path / "kq" / "chi_tiet.csv").read_text(encoding="utf-8-sig")
    assert "goc_toi_lo_phai" in (tmp_path / "kq" / "ket_qua.csv").read_text(encoding="utf-8-sig")
