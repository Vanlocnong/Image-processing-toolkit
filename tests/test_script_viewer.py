"""Buổi 23 trên viewer: tab Code, bước Script, hỏi trước khi chạy code của file lạ."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt                                                  # noqa: E402
from PySide6.QtTest import QTest                                               # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox                        # noqa: E402

from tests.test_job_edit import drag, find                                     # noqa: E402
from tests.test_links import JOBS, PLATE                                       # noqa: E402
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI                   # noqa: E402
from vision_toolkit.gui import app_paths, viewer                               # noqa: E402
from vision_toolkit.gui.batch_dialog import BatchWorker                        # noqa: E402
from vision_toolkit.gui.code_panel import AllowCodeDialog                      # noqa: E402

JOB, PLAIN = JOBS / "buoi23_code.json", JOBS / "buoi12_do_luong.json"
KHE_HO = 'def after_run(ctx):\n    ctx.out["khe_ho"] = ctx.result["width"] - 23.8\n'


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, monkeypatch, tmp_path):
    monkeypatch.setattr(app_paths, "trusted_code_file", lambda: tmp_path / "nho" / "tin.json")
    w = viewer.MainWindow()
    w.boxes = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: w.boxes.append(a[2]))
    w.resize(1500, 950)
    w.show()
    w.activateWindow()
    assert w.load_pipeline_file(PLAIN)
    app.processEvents()
    yield w
    w.ask_unsaved = False
    w.close()


def say(win):
    return win.statusBar().currentMessage()


def write(win, step, text):
    assert win.begin_step_edit(step, code=True)
    win.code_panel.edit.setPlainText(text)


def test_code_tab_adds_an_output_that_can_be_wired(win):
    write(win, "be_rong_ranh", KHE_HO)
    p = win.code_panel
    assert win.panel_tabs.currentWidget() is p and win.edit_box.isVisible()
    assert ('ctx.result["width"]', "24.0005") in [(p.names.item(i, 0).text(), p.names.item(i, 1).text()) for i in range(p.names.rowCount())]
    p.try_btn.click()
    assert "khe_ho = 0.200512" in p.message.text() and not win.pipeline.codes()          # chạy thử không đổi job
    win.edit_apply.click()
    assert win.pipeline_result["be_rong_ranh"]["khe_ho"] == pytest.approx(0.2, abs=0.01) and win.pipeline.trained
    assert win.panel_tabs.currentIndex() == 0 and not p.edit.isEnabled()
    t = win.pipe_tree
    assert "khe_ho (từ code)" in " ".join(x[0] for x in t.row_parts(find(t, "be_rong_ranh", "khe_ho")))
    win.add_gauge_step("value")
    drag(t, find(t, "be_rong_ranh", "khe_ho"), find(t, "g_1", "src0", True))
    assert win.pipeline.step("g_1").field == "khe_ho"
    win.undo(), win.undo(), win.undo()
    assert not win.unsaved_changes()


def test_script_step_from_menu_to_verdict(win):
    win.add_script_step()
    t = win.pipe_tree
    drag(t, find(t, "lo_trai", "r"), find(t, "script_1"))
    drag(t, find(t, "lo_phai", "r"), find(t, "script_1"))
    assert [k.name for k in win.pipeline.step("script_1").inputs] == ["lo_trai_r", "lo_phai_r"]
    assert win.pipeline_result.verdict == LOI                                             # chưa có code thì không được ĐẠT
    win.activate_step("script_1")
    p = win.code_panel
    assert win.panel_tabs.currentWidget() is p and not win.panel_tabs.isTabEnabled(0)
    p.edit.setPlainText("def run(ctx):\n    ctx.passed = abs() < 0.15\n")
    cur = p.edit.textCursor()
    cur.setPosition(p.edit.toPlainText().index("abs(") + 4)
    p.edit.setTextCursor(cur)
    p.names.cellDoubleClicked.emit(0, 0)
    QTest.keyClicks(p.edit, " - ")
    p.names.cellDoubleClicked.emit(1, 0)
    assert 'abs(ctx.inp["lo_trai_r"] - ctx.inp["lo_phai_r"])' in p.edit.toPlainText()
    p.try_btn.click()
    assert "Kết luận: ĐẠT" in p.message.text()
    win.open_image(PLATE / "loi_lo_nho.png")                                              # đổi ảnh giữa chừng: giữ code, đổi số
    p.try_btn.click()
    assert "KHÔNG ĐẠT" in p.message.text()
    win.edit_apply.click()
    assert win.pipeline_result["script_1"].passed is False and win.pipeline_result.verdict == KHONG_DAT
    win.open_image(PLATE / "train.png")
    assert win.pipeline_result.verdict == DAT and win.panel_tabs.isTabEnabled(0)


def test_errors_stay_in_the_editor_and_the_job_is_untouched(win):
    before = win.pipeline.to_dict()
    write(win, "be_rong_ranh", "def after_run(ctx):\n    ctx.out['a'] = 1 +\n")
    win.panel_tabs.setCurrentIndex(0)
    win.edit_apply.click()
    p = win.code_panel
    assert win.editing is not None and win.panel_tabs.currentWidget() is p and "dòng 2" in p.message.text()
    assert p.edit.extraSelections()[0].cursor.blockNumber() == 1
    p.edit.setPlainText("def after_run(ctx):\n    ctx.out['a'] = 1 / 0\n")
    assert not p.edit.extraSelections()
    p.check_btn.click()
    assert "Đầu ra: a" in p.message.text()
    p.try_btn.click()
    assert "chia cho 0" in p.message.text() and p.edit.extraSelections()
    assert not win.remove_step("vet_ban") and "đang sửa dở" in say(win) and "đang sửa" in " ".join(win.unsaved_changes())
    win.edit_cancel.click()
    assert win.pipeline.to_dict() == before and win.editing is None


def test_code_and_parameters_are_applied_together_and_undone_together(win):
    write(win, "vet_ban", 'def after_run(ctx):\n    ctx.out["tong"] = ctx.result["count"] * 2\n')
    win.form.set_value("min_area", 33)
    assert win.apply_step_edit()
    s = win.pipeline.step("vet_ban")
    assert s.tool.min_area == 33 and s.code.names == ("tong",)
    win.undo()
    assert not win.unsaved_changes()
    write(win, "vet_ban", "")
    assert win.apply_step_edit() and "Không có gì thay đổi" in say(win)


def test_keys_typed_in_the_editor_do_not_reach_the_window(win):
    """F, 1, L, Delete, PgDn, Ctrl+Z là phím tắt của cửa sổ: gõ code thì không được đổi ảnh, xóa ROI hay hoàn tác job."""
    write(win, "be_rong_ranh", "")
    e, path, zoom, mode, roi = win.code_panel.edit, win.path, win.view.zoom(), win.view.label_mode, win.view.roi
    e.setFocus()
    QTest.keyClicks(e, "def f1L8:")
    for key in (Qt.Key.Key_Return, Qt.Key.Key_PageDown, Qt.Key.Key_Tab):
        QTest.keyClick(e, key)
    assert e.toPlainText() == "def f1L8:\n        "
    QTest.keyClick(e, Qt.Key.Key_Backtab)
    assert e.toPlainText() == "def f1L8:\n    "
    QTest.keyClick(e, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClick(e, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClick(e, Qt.Key.Key_Delete)
    assert (win.path, win.view.zoom(), win.view.label_mode, win.view.roi) == (path, zoom, mode, roi) and win.editing is not None


def test_input_can_be_renamed_and_removed_on_the_tree(win):
    assert win.load_pipeline_file(JOB)
    t = win.pipe_tree
    assert win.rename_script_input("hai_lo_deu", "r_trai", "trai")
    assert win.pipeline_result.verdict == DAT
    t.setCurrentItem(find(t, "hai_lo_deu", "in:trai", True))
    QTest.keyClick(t, Qt.Key.Key_Delete)
    assert "không có 'trai'" in win.pipeline_result["hai_lo_deu"].message and win.pipeline_result.verdict == LOI
    win.undo()
    texts = [a.text() for a in t.build_menu(find(t, "hai_lo_deu")).actions()]
    assert "Viết code…" in texts and "Cho tham số nhận số đo…" not in texts


# --- quyền chạy code ---

@pytest.fixture
def foreign(tmp_path):
    d = json.loads(JOB.read_text(encoding="utf-8"))
    path = tmp_path / "nhan_tu_nguoi_khac.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    return path


def answer(monkeypatch, yes):
    asked = []

    def run(dlg):
        asked.append(dlg.view.toPlainText())
        (dlg.allow_btn if yes else dlg.deny_btn).click()
        return dlg.result()
    monkeypatch.setattr(AllowCodeDialog, "exec", run)
    return asked


def test_foreign_code_asks_first_and_no_means_no(win, foreign, monkeypatch):
    win.ask_unsaved = True
    asked = answer(monkeypatch, False)
    assert win.load_pipeline_file(foreign)
    assert "chot = 23.80" in asked[0] and win.pipeline_result.verdict == LOI and "chưa được phép" in win.pipe_name.text()
    worker = BatchWorker(win.pipeline, None, foreign.parent, win.run_config)
    assert not worker.pipeline.code_allowed                                               # chạy cả thư mục cũng không lách được
    assert not win.allow_code() and win.pipeline_result.verdict == LOI
    asked = answer(monkeypatch, True)
    assert win.allow_code() and win.pipeline_result.verdict == DAT
    assert BatchWorker(win.pipeline, None, foreign.parent, win.run_config).pipeline.code_allowed
    assert win.load_pipeline_file(foreign) and len(asked) == 1 and win.pipeline_result.verdict == DAT        # đã cho phép: không hỏi lại
    foreign.write_text(foreign.read_text(encoding="utf-8").replace("23.80", "23.81"), encoding="utf-8")
    assert win.load_pipeline_file(foreign) and len(asked) == 2                            # code bị sửa: hỏi lại


def test_without_a_person_foreign_code_never_runs(win, foreign, monkeypatch):
    asked = answer(monkeypatch, True)
    assert win.load_pipeline_file(foreign) and not asked and win.pipeline_result.verdict == LOI


def test_writing_own_code_does_not_unlock_the_foreign_code(win, foreign, monkeypatch):
    assert win.load_pipeline_file(foreign)
    asked = answer(monkeypatch, False)
    write(win, "vet_ban", 'def after_run(ctx):\n    ctx.out["tong"] = 1\n')
    assert win.apply_step_edit() and len(asked) == 1 and "chot" in asked[0]
    assert not win.pipeline.code_allowed and win.pipeline_result.verdict == LOI


def test_own_code_is_not_asked_about_after_saving(win, monkeypatch, tmp_path):
    win.ask_unsaved = True
    asked = answer(monkeypatch, False)
    write(win, "be_rong_ranh", KHE_HO)
    assert win.apply_step_edit() and win.save_pipeline_file(tmp_path / "cua_toi.json")
    assert win.load_pipeline_file(tmp_path / "cua_toi.json") and not asked and win.pipeline_result.verdict == DAT
