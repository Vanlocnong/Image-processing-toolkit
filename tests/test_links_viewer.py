"""Buổi 22 trên viewer: kéo số đo vào tham số và [Outputs], hộp thoại giới hạn, sửa tool đã nằm trong job."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt                                                  # noqa: E402
from PySide6.QtTest import QTest                                               # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox               # noqa: E402

from tests.test_job_edit import drag, find                                     # noqa: E402
from tests.test_links import JOB, JOBS, LIGHT, PLATE                           # noqa: E402
from vision_toolkit.core.links import ParamLink                                # noqa: E402
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI                   # noqa: E402
from vision_toolkit.core.terminals import OUTPUTS_NODE                         # noqa: E402
from vision_toolkit.gui import viewer                                          # noqa: E402
from vision_toolkit.gui.link_dialog import ParamLinkDialog                     # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, monkeypatch):
    w = viewer.MainWindow()
    w.boxes = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: w.boxes.append(a[2]))
    w.resize(1500, 950)
    w.show()
    assert w.load_pipeline_file(JOB)
    app.processEvents()
    yield w
    w.close()


def menu_texts(menu):
    """Chữ của mọi mục, kể cả trong menu con."""
    return [t for a in menu.actions() for t in ([a.text()] + (menu_texts(a.menu()) if a.menu() else []))]


def say(win):
    return win.statusBar().currentMessage()


def accept(monkeypatch, **values):
    """Hộp thoại nối dây: điền vài ô rồi bấm OK. Trả về danh sách hộp thoại đã mở."""
    opened = []

    def run(dlg):
        opened.append(dlg)
        for name, v in values.items():
            getattr(dlg, name).setValue(v)
        return QDialog.DialogCode.Accepted if dlg.link is not None else QDialog.DialogCode.Rejected
    monkeypatch.setattr(ParamLinkDialog, "exec", run)
    return opened


# --- nối số đo ---

def test_drop_number_on_a_tool_name_opens_the_dialog_and_links(win, monkeypatch):
    t = win.pipe_tree
    win.disconnect_wire("vet_ban", "param:threshold")
    assert win.pipeline_result["vet_ban"]["threshold"] == 160
    opened = accept(monkeypatch)
    drag(t, find(t, "nen", "mean"), find(t, "vet_ban"))
    dlg = opened[0]
    dlg.param.setCurrentIndex(0)
    assert dlg.param.currentText() == "Ngưỡng cố định" and "160" in dlg.preview.text()
    link, = win.pipeline.step("vet_ban").links
    assert (link.param, link.source, link.output) == ("threshold", "nen", "mean")
    assert win.pipeline_result["vet_ban"]["threshold"] == pytest.approx(160, abs=0.1)        # nối xong số chưa nhảy
    win.undo()
    assert not win.pipeline.step("vet_ban").links


def test_cancelled_or_unchanged_dialog_changes_nothing(win, monkeypatch):
    monkeypatch.setattr(ParamLinkDialog, "exec", lambda d: QDialog.DialogCode.Rejected)
    before = win.pipeline.to_dict()
    assert not win.link_param_dialog("", "", "vet_ban", "threshold")
    accept(monkeypatch)
    assert win.link_param_dialog("", "", "vet_ban", "threshold")
    assert win.pipeline.to_dict() == before and win.history.undo_label == ""


def test_dialog_opens_the_existing_link_and_refuses_bad_limits(win):
    dlg = ParamLinkDialog(win.pipeline, win.pipeline_result, "vet_ban", "threshold")
    assert (dlg.gain.value(), dlg.low.value(), dlg.high.value()) == (0.84, 100, 215)
    ok = dlg.buttons.button(dlg.buttons.StandardButton.Ok)
    dlg.low.setValue(300)
    assert dlg.link is None and not ok.isEnabled() and "giới hạn dưới" in dlg.preview.text()
    dlg.low.setValue(180)
    assert dlg.link is not None and "NGOÀI giới hạn" in dlg.preview.text()          # được phép, nhưng nói trước
    names = {dlg.source.itemData(i)[0] for i in range(dlg.source.count())}
    assert "nen" in names and not any(n.startswith("g_") for n in names)              # Gauge nằm dưới vet_ban
    dlg.close()


def test_drops_that_make_no_sense_are_refused(win, monkeypatch):
    opened, t, before = accept(monkeypatch), win.pipe_tree, win.pipeline.to_dict()
    drag(t, find(t, "nen", "mean"), find(t, "g_kc_2lo"))
    assert "bản vẽ" in say(win) or "không có đầu vào" in say(win)
    drag(t, find(t, "vet_ban", "count"), find(t, "nen"))
    assert "nằm dưới" in say(win)
    drag(t, find(t, "lo_trai", "pose"), find(t, OUTPUTS_NODE))
    assert not opened and win.pipeline.to_dict() == before


def test_tree_shows_received_value_and_out_of_range(win):
    t = win.pipe_tree

    def row(*key):
        return " ".join(p[0] for p in t.row_parts(find(t, *key)))
    assert "159.7" in row("vet_ban", "param:threshold", True)
    win.open_image(LIGHT / "den_hong_040.png")
    assert "ngoài 100 … 215" in row("vet_ban", "param:threshold", True) and win.pipeline_result.verdict == LOI
    assert "—" in row(OUTPUTS_NODE, "out:so_vet", True)
    assert "Bấm đúp để sửa" in find(t, "vet_ban", "param:threshold", True).toolTip(0)


# --- [Outputs] ---

def test_drag_into_outputs_adds_and_never_replaces(win):
    t = win.pipe_tree
    drag(t, find(t, "g_r_trai", "measured"), find(t, OUTPUTS_NODE))
    assert win.pipeline.outputs[-1].name == "g_r_trai" and "g_r_trai" in win.pipeline_result.outputs
    drag(t, find(t, "g_r_phai", "measured"), find(t, OUTPUTS_NODE, "out:rong_ranh", True))
    assert win.pipeline.outputs[0].source == "g_rong_ranh" and win.pipeline.outputs[-1].name == "g_r_phai"
    drag(t, find(t, "g_r_trai", "measured"), find(t, OUTPUTS_NODE))
    assert "đã có" in say(win)
    assert win.unsaved_changes() == ["mục [Outputs]"]
    win.undo()
    win.undo()
    assert not win.unsaved_changes()


def test_keys_and_menu_on_an_output_row(win):
    t = win.pipe_tree
    t.setCurrentItem(find(t, OUTPUTS_NODE, "out:so_vet", True))
    QTest.keyClick(t, Qt.Key.Key_Up, Qt.KeyboardModifier.AltModifier)
    assert [o.name for o in win.pipeline.outputs][1] == "so_vet"
    assert t.current_step() == ""                                 # không phải một bước: nút Xóa bước không đụng tới
    texts = menu_texts(t.build_menu(find(t, OUTPUTS_NODE, "out:so_vet", True)))
    assert any("Bỏ khỏi [Outputs]" in x for x in texts)
    t.setCurrentItem(find(t, OUTPUTS_NODE, "out:so_vet", True))
    QTest.keyClick(t, Qt.Key.Key_Delete)
    assert "so_vet" not in [o.name for o in win.pipeline.outputs] and "vet_ban" in win.pipeline.names()
    assert win.rename_output("rong_ranh", "rãnh") and win.pipeline.outputs[0].name == "rãnh"


def test_menu_offers_parameters_and_outputs(win):
    t = win.pipe_tree
    texts = menu_texts(t.build_menu(find(t, "nen", "std")))
    assert "vet_ban ▸ một tham số…" in texts and "[Outputs]" in texts and not any("dinh_vi ▸" in x for x in texts)
    assert "Sửa tham số và ROI…" in menu_texts(t.build_menu(find(t, "vet_ban")))
    assert "Sửa tham số và ROI…" not in menu_texts(t.build_menu(find(t, "fx_mau")))


def test_removed_source_can_be_wired_again_from_the_red_row(win, monkeypatch):
    t = win.pipe_tree
    assert win.connect_wire("lo_trai", "r", OUTPUTS_NODE, "out:do_sang_nen")
    win.undo()
    win.remove_step("nen")
    assert win.pipeline_result.verdict == LOI and "2 đầu vào chưa nối" in win.pipe_name.text()
    t.setCurrentItem(find(t, "vet_ban", "param:threshold", True))
    QTest.keyClick(t, Qt.Key.Key_Delete)
    assert not win.pipeline.step("vet_ban").links and win.pipeline_result["vet_ban"]["threshold"] == 160


# --- sửa tool trong job ---

def test_edit_changes_only_what_the_user_touched(win):
    before = win.pipeline.step("lo_trai")
    params, roi = before.tool.get_params(), before.roi
    win.activate_step("lo_trai")
    assert win.edit_box.isVisible() and not win.tool_combo.isEnabled() and win.view.roi is not None
    win.form.set_value("n_calipers", 36)
    assert win.unsaved_changes() == ["bước lo_trai đang sửa, chưa Áp dụng"] and win.pipeline.step("lo_trai") is before
    assert win.apply_step_edit()
    now = win.pipeline.step("lo_trai")
    assert now.tool.get_params() == {**params, "n_calipers": 36} and now.roi == roi
    assert win.pipeline.trained and "fx_2lo" in say(win) and win.pipeline_result.verdict == DAT
    assert not win.edit_box.isVisible() and win.tool_combo.isEnabled() and win.view.roi is None
    win.undo()
    assert win.pipeline.step("lo_trai").tool.n_calipers == params["n_calipers"] and not win.unsaved_changes()


def test_roi_edited_on_a_moved_part_is_stored_for_the_train_image(win):
    """Vẽ trên ảnh vật xoay −17.3°: ROI trong job phải là ROI ảnh train với đúng phần đã đổi."""
    old = win.pipeline.step("vet_ban").roi
    win.open_image(LIGHT / "tot_den_120.png")
    win.begin_step_edit("vet_ban")
    shown = win.view.roi
    assert abs(shown.angle - old.angle_deg) > 10
    from dataclasses import replace
    win.view.set_roi(replace(shown, width=100.0))
    assert win.apply_step_edit()
    roi = win.pipeline.step("vet_ban").roi
    assert (roi.cx, roi.cy, roi.width, roi.angle_deg) == pytest.approx((old.cx, old.cy, 100, old.angle_deg), abs=1e-6)


def test_edit_follows_the_part_across_images(win):
    win.begin_step_edit("vet_ban")
    win.form.set_value("min_area", 30)
    first = win.view.roi
    win.open_image(LIGHT / "vet_den_080.png")
    assert win.editing is not None and win.form.values()["min_area"] == 30 and win.view.roi != first
    assert win.form.values()["threshold"] == pytest.approx(127.7, abs=0.2) and not win.form.widgets["threshold"].isEnabled()
    assert win.last_result.values["count"] == 1
    assert win.apply_step_edit()
    tool = win.pipeline.step("vet_ban").tool
    assert (tool.min_area, tool.threshold) == (30, 160)            # số nhận qua dây không ghi đè giá trị cố định
    assert win.pipeline_result.verdict == KHONG_DAT


def test_unplaceable_roi_does_not_get_lost_or_guessed(win):
    win.begin_step_edit("vet_ban")
    win.form.set_value("min_area", 30)
    win.open_image(PLATE / "loi_mat_dau_F.png")
    assert win.view.roi is None and "không đặt được" in win.edit_note.text()
    from vision_toolkit.gui import roi_edit
    win.view.set_roi(roi_edit.RoiShape("rotated", 300, 200, 50, 50))
    assert not win.apply_step_edit() and win.boxes and win.editing is not None
    win.view.set_roi(None)
    roi = win.pipeline.step("vet_ban").roi
    assert win.apply_step_edit() and win.pipeline.step("vet_ban").roi == roi and win.pipeline.step("vet_ban").tool.min_area == 30


def test_half_done_edit_blocks_other_changes_and_saving(win, tmp_path):
    win.begin_step_edit("vet_ban")
    win.form.set_value("min_area", 30)
    names = win.pipeline.names()
    assert not win.remove_step("nen") and win.pipeline.names() == names and "đang sửa dở vet_ban" in say(win)
    assert not win.save_job() and not win.begin_step_edit("nen") and not win.load_tool_file(JOBS / "vidu_blob_parts.json")
    win.cancel_step_edit()
    assert win.editing is None and not win.unsaved_changes() and win.view.roi is None
    win.begin_step_edit("vet_ban")
    assert win.begin_step_edit("nen") and win.editing.step.name == "nen"      # chưa đổi gì thì chuyển bước thoải mái
    assert win.load_pipeline_file(JOBS / "buoi12_do_luong.json") and win.editing is None


def test_bad_parameter_keeps_the_edit_open(win):
    win.begin_step_edit("vet_ban")
    win.form.set_value("threshold_mode", "otsu")                    # ngưỡng cố định đang nhận dây
    assert not win.apply_step_edit() and win.editing is not None and "không có tác dụng" in win.boxes[-1]
    win.form.set_value("threshold_mode", "fixed")
    win.form.set_value("max_area", 5)
    assert not win.apply_step_edit() and "max_area" in win.boxes[-1]
    win.cancel_step_edit()


def test_retraining_the_pattern_inside_a_job(win):
    """Mẫu mới có tâm khác: Fixture bám vào nó phải train lại, ROI phía sau vẫn đúng chỗ."""
    from vision_toolkit.gui import roi_edit
    win.begin_step_edit("dinh_vi")
    win.view.set_roi(roi_edit.RoiShape("rect", 193.5, 172.5, 60, 60))
    assert win.train_from_roi()
    win.view.set_roi(None)
    old = win.pipeline.step("fx_mau").fixture.train_pose
    assert win.apply_step_edit(), win.boxes
    new = win.pipeline.step("fx_mau").fixture.train_pose
    assert abs(new.tx - old.tx) > 1 and win.pipeline_result.verdict == DAT
    win.open_image(LIGHT / "tot_den_120.png")
    assert win.pipeline_result.verdict == DAT


def test_new_rows_fit_the_panel(win):
    """Khung Pipeline không rộng ra vì các dòng mới, và mọi dây vẽ được."""
    t = win.pipe_tree
    assert len(t.paths()) == len(t.graph.links) and not t.grab().isNull()
    assert win.pipe_dock.width() < 620


def test_link_param_from_code_is_undoable(win):
    assert win.link_param("vet_ban", ParamLink("min_area", "nen", "std", 0, 50, gain=2))
    assert win.pipeline_result.steps["vet_ban"].received["min_area"].value < 50
    win.undo()
    assert not win.unsaved_changes()
