"""Buổi 24: chuỗi đi qua cả job. Tham số chữ, Gauge so hai chuỗi, [Outputs], CSV, job mẫu, và phần viewer (dạy bộ chữ, sửa trong job)."""
import csv
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from tests.synthetic import FONT_LINES, font_rois
from tests.test_links import JOBS
from vision_toolkit.core import Param, RectROI, run_batch
from vision_toolkit.core.job_edit import connect
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI
from vision_toolkit.core.tool import ToolResult
from vision_toolkit.io.image_source import FolderSource, load_gray
from vision_toolkit.io.pipeline_file import load_pipeline, save_pipeline
from vision_toolkit.io.result_logger import ResultLogger
from vision_toolkit.tools import GaugeTool
from vision_toolkit.tools.gauge import edit_distance

JOB = JOBS / "buoi24_ma_va_chu.json"
LABELS = JOBS.parents[1] / "samples" / "ma_va_chu"
TRUTH = json.loads((LABELS / "ground_truth.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pipe():
    return load_pipeline(JOB)[0]


# --- tham số chữ, so hai chuỗi ---------------------------------------------------------------------

def test_text_param():
    p = Param("mau", "text", "")
    assert p.validate("VT##") == "VT##" and not p.linkable
    for bad in (5, None, "x" * 501):
        with pytest.raises(ValueError):
            p.validate(bad)


@pytest.mark.parametrize("a,b,n", [("VT24", "VT24", 0), ("VT24", "VT42", 2), ("VT24", "T24", 1), ("", "abc", 3), ("abc", "", 3), ("187", "1187", 1)])
def test_edit_distance(a, b, n):
    assert edit_distance(a, b) == n


def compare(a, b):
    return GaugeTool(mode="text").run_results([ToolResult("Ocr", values={"text": t}) for t in (a, b)])


def test_gauge_compares_strings_and_ignores_spaces():
    assert compare("VT 24", "VT24").passed
    r = compare("VT24", "VT25")
    assert not r.passed and r["measured"] == 1 and "'VT24' khác 'VT25'" in r.message


def test_two_unreadable_strings_are_never_equal():
    r = compare("", "")
    assert not r.success and not r.passed and "không đọc được" in r.message
    r = GaugeTool(mode="text").run_results([ToolResult("Caliper", values={"width": 5.0}), ToolResult("Ocr", values={"text": "A"})])
    assert not r.success and "không cho chuỗi" in r.message


# --- job mẫu ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", TRUTH)
def test_sample_job_on_every_label(pipe, name):
    gt = TRUTH[name]
    res = pipe.run(load_gray(LABELS / f"{name}.png"))
    assert res.verdict == gt["verdict"]
    assert res.outputs["so_seri"] == (None if name == "loi_ma_hong" else gt["code"])
    read = res["chu_in"]["text"]
    assert read == gt["printed"] or (name == "loi_chu_nhoe" and read == gt["printed"][:6] + "?" + gt["printed"][7:])


def test_strings_reach_the_csv(pipe, tmp_path):
    with ResultLogger(tmp_path / "ra", pipe, source="nhãn") as log:
        s = run_batch(pipe, FolderSource(LABELS), log.add)
    assert s.total == len(TRUTH)
    rows = {r["anh"].removesuffix(".png"): r for r in csv.DictReader(open(tmp_path / "ra" / "ket_qua.csv", encoding="utf-8-sig", newline=""))}
    assert rows["loi_in_nham"]["so_seri"] == "VT24A00187" and rows["loi_in_nham"]["chu_in"] == "VT24A00178"
    assert rows["loi_ma_hong"]["so_seri"] == ""
    assert "VT24A00187" in (tmp_path / "ra" / "chi_tiet.csv").read_text(encoding="utf-8-sig")
    stats = list(csv.DictReader(open(tmp_path / "ra" / "tong_hop.csv", encoding="utf-8-sig", newline="")))
    seri = next(r for r in stats if r["phep_do"] == "so_seri")
    assert not any(seri[k] for k in ("trung_binh", "nho_nhat", "lon_nhat"))        # chuỗi không có trung bình


def test_round_trip_keeps_font_and_result(pipe, tmp_path):
    save_pipeline(tmp_path / "a.json", pipe, "x.png")
    again = load_pipeline(tmp_path / "a.json")[0]
    img = load_gray(LABELS / "tot_nguoc.png")
    assert again.to_dict() == pipe.to_dict() and again.run(img).outputs == pipe.run(img).outputs


def test_only_strings_connect_to_a_string_input(pipe):
    p = load_pipeline(JOB)[0]
    connect(p, "ma_1d", "text", "chu_dung", "src1")
    assert p.run(load_gray(LABELS / "loi_in_nham.png")).verdict == DAT          # giờ so hai mã với nhau, chữ in sai không ai xét
    with pytest.raises(ValueError):
        connect(p, "ma_1d", "module_px", "chu_dung", "src1")


# --- viewer ----------------------------------------------------------------------------------------

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt                                                   # noqa: E402
from PySide6.QtTest import QTest                                                # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox                         # noqa: E402

from tests.test_job_edit import drag, find                                      # noqa: E402
from vision_toolkit.core.terminals import OUTPUTS_NODE                          # noqa: E402
from vision_toolkit.gui import viewer                                           # noqa: E402
from vision_toolkit.gui.roi_edit import RECT, RoiShape                          # noqa: E402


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
    app.processEvents()
    yield w
    w.ask_unsaved = False
    w.close()


def put_roi(win, roi):
    win.view.set_roi(RoiShape(RECT, roi.x + roi.width / 2 - 0.5, roi.y + roi.height / 2 - 0.5, roi.width, roi.height))


def teach(win, k, text):
    put_roi(win, font_rois()[k])
    win.font_box.text.setText(text)
    win.font_box.teach_btn.click()


def test_teach_then_read(win):
    win.tool_combo.setCurrentText("Ocr")
    box = win.font_box
    assert box.isVisible() and not box.clear_btn.isEnabled()
    win.open_image(LABELS / "bang_chu" / "bang_chu_1.png")
    for k, line in enumerate(FONT_LINES):
        teach(win, k, line)
    assert len(win.font) == 36 and "36 ký tự, 36 mẫu" in box.info.text() and box.strip.pixmap().height() > 100
    assert box.strip_area.height() <= 150 and box.strip.width() <= box.strip_area.width()         # cuộn trong khung, không tràn ngang
    assert win.last_result.passed and win.last_result["text"] == FONT_LINES[2]
    teach(win, 0, FONT_LINES[0])
    assert len(win.font) == 36 and "đã có sẵn" in win.statusBar().currentMessage()
    win.tool_combo.setCurrentText("Caliper")
    assert not box.isVisible()


def test_wrong_count_teaches_nothing_and_shows_the_boxes(win):
    win.tool_combo.setCurrentText("Ocr")
    win.open_image(LABELS / "bang_chu" / "bang_chu_1.png")
    teach(win, 0, "012345678")
    assert win.font == () and "Tách được 10 ký tự nhưng bạn gõ 9" in win.font_box.info.text()
    assert win.last_result["count"] == 10


def test_forget_and_clear(win, monkeypatch):
    win.tool_combo.setCurrentText("Ocr")
    win.open_image(LABELS / "bang_chu" / "bang_chu_1.png")
    teach(win, 0, FONT_LINES[0])
    box = win.font_box
    box.text.setText("37")
    box.forget_btn.click()
    assert "".join(g.char for g in win.font) == "01245689" and "Chưa dạy số: 3 7" in box.info.text()
    box.text.setText("X")
    box.forget_btn.click()
    assert len(win.font) == 8 and "muốn bỏ" in box.info.text()
    answer = [QMessageBox.StandardButton.No]
    monkeypatch.setattr(QMessageBox, "question", lambda *a: answer[0])
    box.clear_btn.click()
    assert len(win.font) == 8
    answer[0] = QMessageBox.StandardButton.Yes
    box.clear_btn.click()
    assert win.font == () and not box.strip.isVisible()


def test_tool_file_keeps_the_font(win, tmp_path):
    win.tool_combo.setCurrentText("Ocr")
    win.open_image(LABELS / "bang_chu" / "bang_chu_1.png")
    teach(win, 0, FONT_LINES[0])
    win.form.widgets["pattern"].setText("##########")
    assert win.save_tool_file(tmp_path / "ocr.json")
    win._set_font(())
    win.load_tool_file(tmp_path / "ocr.json")
    assert len(win.font) == 10 and win.last_result["text"] == FONT_LINES[0]
    assert win.form.values()["pattern"] == "##########"


def test_warns_about_untaught_lookalikes(win):
    """Chưa dạy B thì B bị đọc thành 8 với điểm trên 0.9: ngưỡng không chặn được, nên phải nói trước."""
    win.tool_combo.setCurrentText("Ocr")
    win.open_image(LABELS / "bang_chu" / "bang_chu_1.png")
    teach(win, 0, FONT_LINES[0])
    assert "B thành 8" in win.font_box.info.text()
    teach(win, 1, FONT_LINES[1])
    assert "B thành 8" not in win.font_box.info.text() and "S thành 5" in win.font_box.info.text()


def test_teach_inside_a_job(win):
    """Đưa bước chu_in lên bảng, bỏ rồi dạy lại số 8: job chỉ đổi khi bấm Áp dụng, hoàn tác được."""
    assert win.load_pipeline_file(JOB)
    old = win.pipeline.step("chu_in").tool.font
    assert win.begin_step_edit("chu_in")
    assert win.font_box.isVisible() and len(win.font) == len(old) and not win._tool_dirty()
    win.font_box.text.setText("8")
    win.font_box.forget_btn.click()
    assert win._tool_dirty() and win.pipeline.step("chu_in").tool.font is old
    win.edit_apply.click()
    assert "8" not in {g.char for g in win.pipeline.step("chu_in").tool.font}
    assert win.pipeline_result.verdict == KHONG_DAT and "?" in win.pipeline_result["chu_in"]["text"]      # chưa dạy 8 thì không được đoán
    win.undo()
    assert win.pipeline_result.verdict == DAT and not win.unsaved_changes()


def test_build_the_comparison_with_the_mouse(win):
    assert win.load_pipeline_file(JOB)
    win.open_image(LABELS / "loi_in_nham.png")
    assert win.pipeline_result.verdict == KHONG_DAT
    t = win.pipe_tree
    assert "VT24A00178" in " ".join(x[0] for x in t.row_parts(find(t, "chu_in", "text")))
    assert win.add_gauge_step("text")
    assert win.pipeline_result.verdict == LOI                                    # chưa nối dây
    name = win.pipeline.steps[-1].name
    drag(t, find(t, "ma_1d", "text"), find(t, name, "src0", True))
    drag(t, find(t, "chu_in", "text"), find(t, name, "src1", True))
    assert win.pipeline_result[name]["measured"] == 2 and win.pipeline_result.steps[name].status == KHONG_DAT
    before = len(win.pipeline.outputs)
    drag(t, find(t, "ma_1d", "text"), find(t, OUTPUTS_NODE))
    assert len(win.pipeline.outputs) == before + 1


def test_pattern_field_reports_a_bad_read(win):
    win.tool_combo.setCurrentText("CodeReader")
    win.open_image(LABELS / "train.png")
    win.view.set_roi(None)
    win.run_tool()
    assert win.last_result["count"] == 2                                         # không vẽ ROI: tìm trên cả ảnh
    put_roi(win, RectROI(120, 215, 120, 120))
    field = win.form.widgets["pattern"]
    QTest.keyClicks(field, "AB*")
    assert not win.last_result.passed
    field.selectAll()
    QTest.keyClicks(field, "VT##@#####")
    QTest.keyClick(field, Qt.Key.Key_Return)
    assert win.last_result.passed and win.last_result["text"] == "VT24A00187"
