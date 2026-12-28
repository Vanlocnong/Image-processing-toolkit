"""Buổi 21: sửa job (core/job_edit.py) và thao tác trên cây tool."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from vision_toolkit.core import RectROI, job_edit
from vision_toolkit.core.batch import run_batch
from vision_toolkit.core.pipeline import DAT, LOI, UNWIRED, Pipeline, ToolStep
from vision_toolkit.core.terminals import job_graph
from vision_toolkit.io.image_source import load_gray
from vision_toolkit.io.job_config import load_job, save_job
from vision_toolkit.io.tool_file import save_tool
from vision_toolkit.tools import GaugeTool, HistogramTool

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "vision_toolkit" / "jobs"
PLATE = ROOT / "samples" / "plate"
GAUGE_JOB = JOBS / "buoi12_do_luong.json"


@pytest.fixture
def job():
    return load_job(GAUGE_JOB).pipeline


@pytest.fixture(scope="module")
def train_image():
    return load_gray(PLATE / "train.png")


# --- xóa ---

def test_removing_a_fixture_never_leaves_rois_standing_still(job, train_image):
    """Điểm an toàn của buổi này: ROI mất Fixture phải LỖI, kể cả trên ảnh train nơi ROI đứng yên vẫn đo đúng."""
    assert job_edit.remove_step(job, "fx_mau") == ["lo_trai", "lo_phai"]
    assert job.step("lo_trai").fixture == UNWIRED
    res = job.run(train_image, partial=True)
    assert res.verdict == LOI and res.steps["lo_trai"].status == "LỖI" and res.steps["fx_2lo"].status == "LỖI"
    assert res.steps["be_rong_ranh"].status == "BỎ QUA"
    roi_in = next(t for t in job_graph(job).node("lo_trai").inputs if t.name == "roi_T")
    assert not roi_in.optional                                    # cây hiện "chưa nối", không phải "đứng yên theo ảnh"


def test_incomplete_job_is_refused_outside_the_viewer(job, train_image):
    job_edit.remove_step(job, "lo_phai")
    assert ("g_r_phai", "Giá trị đo") in job.unwired() and job.step("g_r_phai").field is None
    with pytest.raises(ValueError, match="chưa nối"):
        job.run(train_image)
    with pytest.raises(ValueError, match="chưa nối"):
        run_batch(job, [])


def test_incomplete_job_survives_the_file(job, tmp_path):
    old_version = job.to_dict()["version"]
    job_edit.remove_step(job, "lo_phai")
    d = job.to_dict()
    assert old_version < 4 == d["version"]                        # phần mềm cũ từ chối mở, không đọc sai
    back = Pipeline.from_dict(json.loads(json.dumps(d)))
    assert back.unwired() == job.unwired() and job_graph(back) == job_graph(job)


def test_empty_job_is_not_a_pass(train_image):
    assert Pipeline("t").run(train_image).verdict == LOI


# --- thứ tự ---

def test_move_range_is_exactly_what_the_pipeline_accepts(job):
    """Thử mọi bước ở mọi vị trí: được phép khi và chỉ khi Pipeline dựng lại được theo thứ tự đó."""
    names = job.names()
    for name in names:
        for index in range(len(names)):
            steps = [s for s in job.steps if s.name != name]
            steps.insert(index, job.step(name))
            try:
                Pipeline("t", steps)
                legal = True
            except ValueError:
                legal = False
            assert (job_edit.move_error(job, name, index) == "") == legal, (name, index)


def test_moving_keeps_numbers(job, train_image):
    before = job.run(train_image).to_dict()["steps"]
    job_edit.move_step(job, "vet_ban", len(job.steps) - 1)
    job_edit.move_step(job, "lo_phai", 2)
    after = job.run(train_image).to_dict()["steps"]
    assert after.keys() == before.keys()
    assert all(after[n]["values"] == before[n]["values"] for n in before)


# --- dây ---

def test_connect_agrees_with_graph_for_every_pair(job):
    """Thử mọi đầu ra với mọi đầu vào: hỏi "được" thì nối được và dây hiện đúng nguồn; hỏi "không" thì job còn nguyên."""
    g, allowed = job_graph(job), 0
    for src in g.nodes:
        for out in src.outputs:
            for dst in g.nodes:
                for into in dst.inputs:
                    p = Pipeline("t", list(job.steps))
                    args = (src.key, out.name, dst.key, into.name)
                    if job_edit.connect_error(p, *args):
                        with pytest.raises(ValueError):
                            job_edit.connect(p, *args)
                        assert p.steps == job.steps
                        continue
                    job_edit.connect(p, *args)
                    link = job_graph(p).into(dst.key, into.name)
                    assert link.src == src.key and link.ok
                    allowed += 1
    assert allowed > 20


@pytest.mark.parametrize("args, why", [
    (("lo_trai", "pose", "g_song_song", "src0"), "không có góc"),
    (("g_r_trai", "measured", "g_rong_ranh", "src0"), "Gauge"),
    (("fx_2lo", "T", "lo_trai", "roi_T"), "nằm dưới"),
    (("lo_trai", "pose", "g_kc_2lo", "src1"), "cùng lấy từ"),
    (("lo_trai", "pose", "fx_2lo", "src0"), "đã có"),
    (("fx_mau", "pose", "fx_2lo", "src0"), "tool đo trên ảnh"),
])
def test_refusals_say_why(job, args, why):
    assert why in job_edit.connect_error(job, *args)


def test_rewiring_a_fixture_forgets_its_old_train_pose(job, train_image):
    """Giữ pose_train của nguồn cũ thì T trộn hai điểm mốc khác nhau: ROI bị dời sai mà không báo gì."""
    job_edit.disconnect(job, "fx_2lo", "src0")
    assert job.untrained() == ["fx_2lo"]
    job_edit.connect(job, "lo_trai", "pose", "fx_2lo", "src0")
    assert job.untrained() == ["fx_2lo"]
    other = job.step("fx_mau").fixture.train_pose
    assert job.train_missing(train_image) == {} and job.trained and job.step("fx_mau").fixture.train_pose is other
    assert job.run(train_image).verdict == DAT


def test_connect_replaces_the_measured_field(job, train_image):
    job_edit.connect(job, "lo_phai", "r", "g_rong_ranh", "src0")
    assert (job.step("g_rong_ranh").sources, job.step("g_rong_ranh").field) == (("lo_phai",), "r")
    assert job.run(train_image)["g_rong_ranh"]["measured"] == pytest.approx(22, abs=0.02)


def test_disconnecting_the_roi_is_a_choice_not_an_error(job, train_image):
    job_edit.disconnect(job, "vet_ban", "roi_T")
    assert job.step("vet_ban").fixture is None and not job.unwired() and job.run(train_image).verdict == DAT


def test_rename_follows_every_reference(job, train_image):
    job_edit.rename_step(job, "lo_trai", "lo_A")
    assert job.trained and not job.unwired() and job.run(train_image).verdict == DAT
    for bad in ("", "@x", "lo_phai"):
        with pytest.raises(ValueError):
            job_edit.rename_step(job, "lo_A", bad)


def test_insert_is_all_or_nothing(job):
    before = list(job.steps)
    with pytest.raises(ValueError):
        job_edit.insert_step(job, ToolStep("h", HistogramTool(), RectROI(0, 0, 9, 9), "fx_2lo"), 0)      # Fixture nằm dưới
    assert job.steps == before


@pytest.mark.parametrize("mode", ["value", "distance", "point_line", "angle"])
@pytest.mark.parametrize("unit", ["px", "mm"])
def test_new_gauge_is_drawn_and_fails_until_wired(mode, unit):
    p = Pipeline("t")
    job_edit.insert_step(p, job_edit.new_gauge("g", GaugeTool(mode=mode, unit=unit)))
    assert job_graph(p).node("g").outputs
    res = p.run(np.zeros((20, 20), np.uint8), partial=True)
    assert res.verdict == LOI and "Chưa nối" in res["g"].message


def test_history_restores_and_keeps_failed_change_out():
    state = {"v": [0]}
    h = job_edit.History(lambda: copy.deepcopy(state["v"]), lambda s: state.update(v=s), limit=3)
    for i in range(1, 6):
        h.run(f"lần {i}", lambda i=i: state["v"].append(i))

    def broken():
        state["v"].append(99)
        raise ValueError
    with pytest.raises(ValueError):
        h.run("hỏng", broken)
    assert state["v"] == [0, 1, 2, 3, 4, 5]
    assert [h.undo() for _ in range(4)] == ["lần 5", "lần 4", "lần 3", ""] and state["v"] == [0, 1, 2]
    assert h.redo() == "lần 3" and state["v"] == [0, 1, 2, 3]
    h.run("rẽ nhánh", lambda: state["v"].append(7))
    assert h.redo() == ""


# --- viewer ---

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt, QTimer                                  # noqa: E402
from PySide6.QtTest import QTest                                               # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox                        # noqa: E402

from vision_toolkit.gui import app_paths, viewer                                # noqa: E402
from vision_toolkit.gui.job_tree import IS_INPUT, NODE, TERM                    # noqa: E402

LEFT = Qt.MouseButton.LeftButton


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def empty(app, monkeypatch):
    """Viewer chưa mở gì. Hộp cảnh báo ghi vào w.boxes thay vì chặn test."""
    w = viewer.MainWindow()
    w.boxes = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: w.boxes.append(a[2]))
    w.resize(1500, 950)
    w.show()
    app.processEvents()
    yield w
    w.close()


@pytest.fixture
def win(empty, app):
    empty.load_pipeline_file(GAUGE_JOB)
    app.processEvents()
    return empty


def find(tree, key, name=None, is_input=False):
    return next(i for i in tree._all_items() if tree._id(i) == (key, name, is_input))


def drag(tree, start, end, dy=0, release=True):
    tree.scrollToItem(start, tree.ScrollHint.PositionAtCenter)
    QApplication.processEvents()
    a = QPoint(80, tree.visualItemRect(start).center().y())
    QTest.mousePress(tree.viewport(), LEFT, pos=a)
    QTest.mouseMove(tree.viewport(), a + QPoint(0, 15))
    tree.scrollToItem(end, tree.ScrollHint.PositionAtCenter)
    b = QPoint(150, tree.visualItemRect(end).center().y() + dy)
    QTest.mouseMove(tree.viewport(), b)
    if release:
        QTest.mouseRelease(tree.viewport(), LEFT, pos=b)
    return b


def put_on_panel(win, step, tmp_path):
    save_tool(tmp_path / "t.json", step.tool, step.roi)
    assert win.load_tool_file(tmp_path / "t.json")


def test_drag_wire_both_directions(win):
    t = win.pipe_tree
    drag(t, find(t, "lo_phai", "r"), find(t, "g_r_trai", "src0", True))
    assert win.pipeline.step("g_r_trai").sources == ("lo_phai",)
    drag(t, find(t, "g_r_trai", "src0", True), find(t, "lo_trai", "r"))              # kéo ngược từ đầu vào
    assert win.pipeline.step("g_r_trai").sources == ("lo_trai",) and not win.unsaved_changes()


def test_bad_drop_changes_nothing_and_explains(win):
    t, before = win.pipe_tree, win.pipeline.to_dict()
    drag(t, find(t, "lo_trai", "pose"), find(t, "g_song_song", "src0", True))
    assert "không có góc" in win.statusBar().currentMessage()
    drag(t, find(t, "canh_tren"), find(t, "dinh_vi"), dy=-8)
    assert "phải nằm dưới fx_2lo" in win.statusBar().currentMessage()
    b = drag(t, find(t, "lo_phai", "r"), find(t, "g_r_trai", "src0", True), release=False)
    QTest.keyClick(t, Qt.Key.Key_Escape)
    QTest.mouseRelease(t.viewport(), LEFT, pos=b)
    assert win.pipeline.to_dict() == before and not win.history.undo_label


def test_drop_on_step_name_connects_when_only_one_input_fits(win):
    t = win.pipe_tree
    drag(t, find(t, "lo_phai", "r"), find(t, "g_r_trai"))
    assert win.pipeline.step("g_r_trai").sources == ("lo_phai",)
    drag(t, find(t, "lo_trai", "pose"), find(t, "canh_tren"))             # một SỐ thì từ buổi 22 thả vào đây là nối vào tham số
    assert "không có đầu vào" in win.statusBar().currentMessage()


def test_drag_step_reorders_and_keeps_selection_by_name(win):
    t = win.pipe_tree
    drag(t, find(t, "lo_phai"), find(t, "lo_trai"), dy=-8)
    assert win.pipeline.names()[2:4] == ["lo_phai", "lo_trai"] and win.pipeline_result.verdict == DAT
    assert t.current_step() == "lo_phai" and win.pipe_table.selectedItems()[0].text() == "lo_phai"


def test_delete_key_in_tree_removes_step_not_roi(win):
    win.view.set_roi(viewer.re_.RoiShape(viewer.re_.RECT, 100, 100, 40, 40, 0))
    t = win.pipe_tree
    t.setFocus()
    t.setCurrentItem(find(t, "vet_ban"))
    QTest.keyClick(t, Qt.Key.Key_Delete)
    assert "vet_ban" not in win.pipeline.names() and win.view.roi is not None
    t.setCurrentItem(find(t, "g_r_trai", "src0", True))
    QTest.keyClick(t, Qt.Key.Key_Delete)
    assert win.pipeline.unwired() == [("g_r_trai", "Giá trị đo")] and "1 đầu vào chưa nối" in win.pipe_name.text()
    win.undo()
    win.undo()
    assert not win.unsaved_changes() and win.pipeline_result.verdict == DAT


def test_undo_covers_tolerance_and_training(win):
    """Dung sai và tư thế train nằm trong đối tượng sửa tại chỗ: phải được chép sâu thì hoàn tác mới về đúng."""
    tool = win.pipeline.step("g_rong_ranh").tool
    win.apply_gauge("g_rong_ranh", {**tool.get_params(), "tol_plus": 0.7})
    win.remove_step("g_r_trai")
    win.undo()
    assert win.pipeline.step("g_rong_ranh").tool.tol_plus == 0.7
    win.undo()
    assert not win.unsaved_changes()
    win.redo()
    assert win.pipeline.step("g_rong_ranh").tool.tol_plus == 0.7


def test_unit_that_cannot_be_measured_is_refused(win):
    """Lỗi có từ buổi 18: đổi Gauge đang đo điểm khớp sang mm làm cây tool văng KeyError."""
    win.connect_wire("dinh_vi", "best_score", "g_rong_ranh", "src0")
    tool = win.pipeline.step("g_rong_ranh").tool
    assert not win.apply_gauge("g_rong_ranh", {**tool.get_params(), "unit": "mm"})
    assert win.pipeline.step("g_rong_ranh").tool.unit == "px" and "mm" in win.boxes[-1]


def test_new_fixture_trains_on_train_image_not_the_open_one(win):
    win.open_image(PLATE / "lech_4_xoay_lon.png")
    want = win.pipeline.step("fx_2lo").fixture.train_pose
    win.disconnect_wire("fx_2lo", "src0")
    win.connect_wire("lo_trai", "pose", "fx_2lo", "src0")
    got = win.pipeline.step("fx_2lo").fixture.train_pose
    assert (got.tx, got.ty, got.angle_deg) == pytest.approx((want.tx, want.ty, want.angle_deg), abs=1e-6)
    assert win.pipeline_result.verdict == DAT


def test_build_job_from_nothing(empty, tmp_path):
    w, src = empty, load_job(GAUGE_JOB).pipeline
    w.open_image(PLATE / "train.png")
    put_on_panel(w, src.step("dinh_vi"), tmp_path)
    assert w.add_tool_step("mau") and w.pipeline_train_image == PLATE / "train.png"
    w.add_fixture_step(1)
    assert w.pipeline_result.verdict == LOI
    w.connect_wire("mau", "pose", "fx_1", "src0")
    put_on_panel(w, src.step("lo_trai"), tmp_path)
    assert w.add_tool_step("lo", "fx_1") and w.view.roi is None
    w.add_gauge_step("value")
    w.connect_wire("lo", "r", "g_1", "src0")
    w.apply_gauge("g_1", {"nominal": 22.0, "tol_minus": 0.05, "tol_plus": 0.05, "unit": "px"})
    for name in ("train", "lech_4_xoay_lon", "lech_5_nguoc"):
        w.open_image(PLATE / f"{name}.png")
        assert w.pipeline_result.verdict == DAT, name
    assert w.save_pipeline_file(tmp_path / "cua_toi.json")
    back = load_job(tmp_path / "cua_toi.json")
    assert back.pipeline.name == "cua_toi" and back.image == "samples/plate/train.png" and not w.boxes


def test_roi_drawn_on_shifted_image_is_stored_for_the_train_image(win, tmp_path):
    """Vẽ ROI trên ảnh vật đã xoay: ROI lưu trong job phải về đúng chỗ trên ảnh train, không bị dời hai lần."""
    train_roi = win.pipeline.step("lo_trai").roi
    win.open_image(PLATE / "lech_4_xoay_lon.png")
    now = win.pipeline_result.steps["lo_trai"].roi
    save_tool(tmp_path / "t.json", win.pipeline.step("lo_trai").tool, now)
    win.load_tool_file(tmp_path / "t.json")
    assert win.add_tool_step("lo_moi", "fx_2lo")
    roi = win.pipeline.step("lo_moi").roi
    assert (roi.cx, roi.cy) == pytest.approx((train_roi.cx, train_roi.cy), abs=0.2)
    assert win.pipeline_result["lo_moi"]["r"] == pytest.approx(22, abs=0.05)
    win.open_image(PLATE / "loi_mat_dau_F.png")                        # Fixture không đặt được: từ chối thay vì lưu ROI sai chỗ
    win.load_tool_file(tmp_path / "t.json")
    assert not win.add_tool_step("lo_khac", "fx_2lo") and "train.png" in win.boxes[-1]


def test_add_dialog_offers_nearest_fixture_and_position(win, tmp_path):
    put_on_panel(win, win.pipeline.step("lo_trai"), tmp_path)
    t = win.pipe_tree
    t.setCurrentItem(find(t, "lo_phai"))
    seen = {}

    def press():
        dlg = QApplication.activeModalWidget()
        seen.update(fixture=dlg.fixture.currentData(), where=dlg.where.text())
        dlg.fixture.setCurrentIndex(dlg.fixture.findData("fx_2lo"))       # Fixture nằm dưới bước đang chọn
        seen["where2"] = dlg.where.text()
        dlg.name.setText("lo_3")
        dlg.accept()
    QTimer.singleShot(200, press)
    assert win.add_tool_dialog()
    assert seen == {"fixture": "fx_mau", "where": "sau lo_phai", "where2": "sau fx_2lo"}
    assert win.pipeline.names()[4:6] == ["fx_2lo", "lo_3"]


def test_context_menu_offers_only_legal_wires(win):
    t = win.pipe_tree
    menu = t.build_menu(find(t, "g_song_song", "src0", True))
    sub = next(a.menu() for a in menu.actions() if a.text() == "Nối từ")
    texts = [a.text() for a in sub.actions()]
    assert texts and all("Đường thẳng" in s or "Trục x" in s for s in texts)
    roi = [a.text() for a in t.build_menu(find(t, "lo_trai", "roi_T", True)).actions()]
    assert any("đứng yên theo ảnh" in s for s in roi)


def test_sample_jobs_are_not_overwritten(win, monkeypatch):
    before, asked = GAUGE_JOB.read_bytes(), []
    monkeypatch.setattr(viewer.QFileDialog, "getSaveFileName", lambda *a: asked.append(a[2]) or ("", ""))
    win.remove_step("vet_ban")
    assert not win.save_job() and asked[0].endswith("buoi12_do_luong_cua_toi.json") and GAUGE_JOB.read_bytes() == before
    assert not app_paths.is_sample_job(JOBS / "do_mm_chay_thu_muc.json") and app_paths.is_sample_job(JOBS / "vidu_blob_parts.json")


def test_saved_job_of_user_is_overwritten_without_asking(win, tmp_path):
    f = save_job(tmp_path / "buoi12_do_luong.json", load_job(GAUGE_JOB))       # trùng tên nhưng nằm ngoài thư mục job mẫu
    win.load_pipeline_file(f)
    win.remove_step("vet_ban")
    assert win.save_job() and "vet_ban" not in load_job(f).pipeline.names()


def test_unwired_input_stays_visible_when_hiding_unused(win):
    win.tree_wired.setChecked(True)
    win.disconnect_wire("g_r_trai", "src0")
    assert find(win.pipe_tree, "g_r_trai", "src0", True)


def test_removing_every_step_leaves_no_verdict(win):
    for name in list(win.pipeline.names()):
        assert win.remove_step(name)
    assert win.pipe_verdict.text() == "—" and win.pipe_tree.topLevelItemCount() == 0
    win.undo()
    assert len(win.pipeline.steps) == 1
