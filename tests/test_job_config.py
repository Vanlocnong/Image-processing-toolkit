"""Buổi 19: cấu hình job (Pipeline + cách chạy thư mục trong một file), ghi file an toàn, dòng lệnh."""
import csv
import json
import os
import shutil
from pathlib import Path

import pytest

from vision_toolkit.io import pipeline_file
from vision_toolkit.io.job_config import Job, RunConfig, changed_parts, load_job, save_job
from vision_toolkit.io.pipeline_file import load_pipeline, write_text_safely
from vision_toolkit.run_folder import main as run_folder

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "vision_toolkit" / "jobs"
FULL = JOBS / "buoi19_do_mm_ca_thu_muc.json"
PARTS = ROOT / "samples" / "calib" / "vat"


def test_round_trip_keeps_everything(tmp_path):
    job = load_job(FULL)
    assert job.run == RunConfig("samples/calib/vat", "viet_nam", "tat_ca") and job.pipeline.calibration is not None
    job.notes["ghi_chu"] = "đồ gá số 2"
    f = save_job(tmp_path / "Thư mục có dấu.json", job)
    again = load_job(f)
    assert again.to_dict() == job.to_dict() and again.notes == {"ghi_chu": "đồ gá số 2"}


@pytest.mark.parametrize("name", sorted(p.name for p in JOBS.glob("buoi*.json") if p != FULL))
def test_old_jobs_open_with_empty_run_and_are_unchanged(name, tmp_path):
    """Job cũ mở rồi lưu lại: nội dung y nguyên, không tự mọc thêm mục "run". Riêng Gauge lưu từ trước buổi 18 chưa có "unit",
    lưu lại thì được ghi rõ là px (đúng nghĩa cũ)."""
    job = load_job(JOBS / name)
    assert job.run == RunConfig()
    old, new = json.loads((JOBS / name).read_text("utf-8")), json.loads(save_job(tmp_path / name, job).read_text("utf-8"))
    for s in old["steps"]:
        if s["type"] == "gauge":
            s["tool"]["params"].setdefault("unit", "px")
    assert old == new


def test_plain_pipeline_reader_still_opens_full_job():
    pipe, info = load_pipeline(FULL)
    assert pipe.trained and info["run"]["csv_style"] == "viet_nam"


@pytest.mark.parametrize("run, said", [
    ({"csv_style": "excel"}, "csv_style"), ({"overlays": "all"}, "overlays"), ({"csv_style": ["a"]}, "csv_style"),
    ({"image_folder": 3}, "image_folder"), ({"image_folder": " "}, "image_folder"), ({"thu_muc": "x"}, "thu_muc"), ([1], "run")])
def test_bad_run_section_says_what_is_wrong(tmp_path, run, said):
    d = json.loads(FULL.read_text("utf-8"))
    d["run"] = run
    f = tmp_path / "sai.json"
    f.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError, match=said):
        load_job(f)


def test_notes_cannot_overwrite_pipeline():
    job = load_job(FULL)
    job.notes["steps"] = "hỏng"
    assert isinstance(job.to_dict()["steps"], list)


def test_changed_parts_compares_content_not_history():
    job = load_job(JOBS / "buoi12_do_luong.json")
    saved = job.to_dict()
    tool = job.pipeline.step("g_rong_ranh").tool
    tool.set_params(nominal=25.0)
    assert any("dung sai" in s for s in changed_parts(saved, job.to_dict()))
    tool.set_params(nominal=24.0)
    assert changed_parts(saved, job.to_dict()) == []
    job.run = RunConfig(csv_style="quoc_te")
    assert len(changed_parts(saved, job.to_dict())) == 1


# --- ghi file an toàn ---

def test_failed_write_keeps_old_file(tmp_path, monkeypatch):
    f = tmp_path / "job.json"
    write_text_safely(f, "bản cũ")

    def broken(*a):
        raise OSError("mất điện")
    monkeypatch.setattr(pipeline_file.os, "fsync", broken)
    with pytest.raises(OSError, match="mất điện"):
        write_text_safely(f, "bản mới")
    assert f.read_text("utf-8") == "bản cũ" and [p.name for p in tmp_path.iterdir()] == ["job.json"]


def test_read_only_file_is_respected(tmp_path, monkeypatch):
    f = tmp_path / "job.json"
    write_text_safely(f, "giữ")
    monkeypatch.setattr(pipeline_file.os, "access", lambda p, mode: False)      # chạy bằng root thì chmod không chặn được
    with pytest.raises(PermissionError):
        write_text_safely(f, "mới")
    assert f.read_text("utf-8") == "giữ"


# --- dòng lệnh ---

def _only(d: Path) -> Path:
    runs = list(d.iterdir())
    assert len(runs) == 1
    return runs[0]


def test_command_line_uses_folder_and_style_from_job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                                # thư mục hiện tại không được ảnh hưởng tới đường dẫn trong job
    assert run_folder([str(FULL), "--out", str(tmp_path / "ra")]) == 1          # có 1 ảnh KHÔNG ĐẠT
    out = _only(tmp_path / "ra")
    text = (out / "ket_qua.csv").read_text("utf-8-sig")
    assert text.splitlines()[0].count(";") > 5 and len(text.splitlines()) == 5
    assert len(list((out / "overlay").iterdir())) == 4
    # bản sao job trong thư mục kết quả chạy lại được và ra đúng số cũ
    assert run_folder([str(out / "job.json"), "--out", str(tmp_path / "lại")]) == 1

    def numbers(d):
        with open(d / "ket_qua.csv", encoding="utf-8-sig", newline="") as f:
            return [{k: v for k, v in r.items() if k not in ("thoi_gian", "ms")} for r in csv.DictReader(f, delimiter=";")]
    assert numbers(out) == numbers(_only(tmp_path / "lại"))


def test_command_line_overrides_job(tmp_path):
    one = tmp_path / "một ảnh"
    one.mkdir()
    shutil.copy(PARTS / "vat_giua.png", one)
    assert run_folder([str(FULL), str(one), "--csv", "quoc_te", "--overlay", "khong", "--out", str(tmp_path / "ra")]) == 0
    out = _only(tmp_path / "ra")
    assert ";" not in (out / "ket_qua.csv").read_text("utf-8-sig").splitlines()[0] and not (out / "overlay").exists()
    run = json.loads((out / "job.json").read_text("utf-8"))["run"]
    assert run == {"image_folder": str(one), "csv_style": "quoc_te", "overlays": "khong"}


def test_command_line_without_any_folder(tmp_path, capsys):
    assert run_folder([str(JOBS / "buoi12_do_luong.json"), "--out", str(tmp_path / "ra")]) == 2
    assert "chưa ghi thư mục ảnh" in capsys.readouterr().err and not (tmp_path / "ra").exists()


# --- viewer ---

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox     # noqa: E402

from vision_toolkit.gui import app_paths                                 # noqa: E402
from vision_toolkit.gui.viewer import MainWindow                         # noqa: E402


@pytest.fixture
def win(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app_paths, "results_dir", lambda: tmp_path / "kết quả")
    w = MainWindow()
    w.resize(1500, 900)
    w.show()
    app.processEvents()
    yield w
    w.ask_unsaved = False
    w.close()


@pytest.fixture
def answers(monkeypatch):
    """Trả lời hộp thoại "Job chưa lưu" lần lượt theo danh sách; ghi lại câu hỏi."""
    todo, asked = [], []

    def fake_exec(box):
        asked.append(box.text())
        want = todo.pop(0)
        next(b for b in box.buttons() if b.text() == want).click()
    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    return todo, asked


def _copy(tmp_path, name="buoi12_do_luong.json") -> Path:
    return Path(shutil.copy(JOBS / name, tmp_path / "job của tôi.json"))


def _set_nominal(win, value):
    t = win.pipeline.step("g_rong_ranh").tool
    return win.apply_gauge("g_rong_ranh", {**t.get_params(), "nominal": value})


def test_edit_marks_unsaved_and_save_writes_same_file(win, tmp_path):
    f = _copy(tmp_path)
    assert win.load_pipeline_file(f) and "chưa lưu" not in win.job_label.text()
    _set_nominal(win, 25.0)
    assert "chưa lưu" in win.job_label.text() and win.unsaved_changes()
    assert win.save_job() and "chưa lưu" not in win.job_label.text()
    assert load_job(f).pipeline.step("g_rong_ranh").tool.nominal == 25.0


@pytest.mark.parametrize("answer, moved, on_disk", [("Lưu", True, 25.0), ("Bỏ thay đổi", True, 24.0), ("Hủy", False, 24.0)])
def test_opening_other_job_asks_first(win, tmp_path, answers, answer, moved, on_disk):
    f = _copy(tmp_path)
    win.ask_unsaved = True
    win.load_pipeline_file(f)
    _set_nominal(win, 25.0)
    answers[0].append(answer)
    assert win.load_pipeline_file(FULL) is moved
    assert "dung sai" in answers[1][0] and len(answers[1]) == 1
    assert win.pipeline.name == ("do_mm_ca_thu_muc" if moved else "tam_chi_tiet_do_luong")
    assert load_job(f).pipeline.step("g_rong_ranh").tool.nominal == on_disk


def test_broken_file_does_not_ask_or_lose_current_job(win, tmp_path, answers, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    win.ask_unsaved = True
    win.load_pipeline_file(_copy(tmp_path))
    _set_nominal(win, 25.0)
    d = json.loads(FULL.read_text("utf-8"))
    d["run"] = {"csv_style": "excel"}
    (tmp_path / "sai.json").write_text(json.dumps(d), encoding="utf-8")
    assert not win.load_pipeline_file(tmp_path / "sai.json") and answers[1] == []
    assert win.pipeline.step("g_rong_ranh").tool.nominal == 25.0


def test_closing_window_asks_and_failed_save_keeps_it_open(win, tmp_path, answers, monkeypatch):
    from vision_toolkit.gui import viewer
    win.ask_unsaved = True
    win.load_pipeline_file(_copy(tmp_path))
    _set_nominal(win, 25.0)
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warned.append(a[2])))

    def full(*a):
        raise OSError("hết chỗ")
    monkeypatch.setattr(viewer, "save_job", full)
    answers[0].extend(["Lưu", "Hủy", "Bỏ thay đổi"])
    assert not win.close() and "hết chỗ" in warned[0]
    assert not win.close()
    assert win.close()


def test_batch_dialog_is_filled_from_job_and_saves_back(win, tmp_path):
    f = _copy(tmp_path, FULL.name)
    win.load_pipeline_file(f)
    dlg = win.open_batch_dialog()
    assert Path(dlg.folder_edit.text()) == PARTS and dlg.current_config() == win.run_config
    dlg.folder_edit.editingFinished.emit()                     # chỉ rời ô, không đổi gì
    assert not win.unsaved_changes()
    dlg.style_combo.setCurrentIndex(dlg.style_combo.findData("quoc_te"))
    assert win.unsaved_changes() and load_job(f).run.csv_style == "viet_nam"      # chưa bấm Lưu thì file chưa đổi
    dlg.folder_edit.setText(str(tmp_path))
    dlg.save_btn.click()
    assert load_job(f).run == RunConfig(str(tmp_path), "quoc_te", "tat_ca") and not win.unsaved_changes()


def test_job_without_run_is_not_marked_just_by_opening_dialog(win, tmp_path):
    win.load_pipeline_file(_copy(tmp_path))
    dlg = win.open_batch_dialog()
    dlg.folder_edit.editingFinished.emit()
    assert not win.unsaved_changes()


def test_missing_folder_is_reported_when_dialog_opens(win, tmp_path):
    job = load_job(FULL)
    job.run = RunConfig(str(tmp_path / "ổ đã rút"))
    win.load_pipeline_file(save_job(tmp_path / "j.json", job))
    dlg = win.open_batch_dialog()
    assert "Không thấy thư mục" in dlg.status.text() and not dlg.start()


def test_dialog_of_previous_job_cannot_change_current_job(win, tmp_path):
    f = _copy(tmp_path)
    win.load_pipeline_file(FULL)
    old = win.open_batch_dialog()
    win.load_pipeline_file(f)
    assert not old.isVisible()
    before = f.read_bytes()
    old.save_btn.click()
    assert win.run_config == RunConfig() and f.read_bytes() == before


def test_bundled_job_in_exe_is_not_overwritten(win, tmp_path, monkeypatch):
    f = tmp_path / "goi" / "a.json"
    f.parent.mkdir()
    shutil.copy(JOBS / "buoi12_do_luong.json", f)
    win.load_pipeline_file(f)
    monkeypatch.setattr(app_paths, "is_frozen", lambda: True)
    monkeypatch.setattr(app_paths, "resource_root", lambda: tmp_path / "goi")
    monkeypatch.setattr(win, "_save_dir", lambda: tmp_path)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(tmp_path / "mới.json"), "")))
    before = f.read_bytes()
    _set_nominal(win, 25.0)
    assert win.save_job() and f.read_bytes() == before
    assert win.job_path.name == "mới.json" and (tmp_path / "mới.json").is_file()


# --- hai lỗi giao diện còn lại của buổi 18 ---

def test_calibration_of_job_leaves_with_it(win, tmp_path):
    win.load_pipeline_file(FULL)
    assert "mm/px" in win.calib_label.text() and "job" not in win.calib_label.text()
    win.load_pipeline_file(JOBS / "buoi12_do_luong.json")
    assert win.calibration is None and win.calib_label.text() == "Chưa hiệu chuẩn"
    win.load_pipeline_file(FULL)
    win.close_pipeline()
    assert win.calibration is None and win.job_label.text() == ""


def test_calibration_opened_by_user_stays_but_label_tells_the_truth(win):
    calib = load_job(FULL).pipeline.calibration
    win.set_calibration(calib)
    win.load_pipeline_file(JOBS / "buoi12_do_luong.json")
    assert win.calibration is calib and "đo bằng px" in win.calib_label.text()
    win.attach_calibration()
    assert "job" not in win.calib_label.text() and win.unsaved_changes()


@pytest.mark.parametrize("job", ["buoi12_do_luong.json", "buoi18_do_mm.json"])
def test_result_column_fits_in_panel(win, job):
    """Cột Kết quả kết thúc trong khung, và chữ dài nhất đủ chỗ sau khi xuống dòng."""
    win.load_pipeline_file(JOBS / job)
    win.pipe_tabs.setCurrentWidget(win.pipe_table)          # buổi 20: bảng nằm ở tab thứ hai
    QApplication.processEvents()
    t = win.pipe_table
    assert t.columnViewportPosition(2) + t.columnWidth(2) <= t.viewport().width() + 1
    for row in range(t.rowCount()):
        need = t.sizeHintForIndex(t.model().index(row, 2)).height()
        assert t.rowHeight(row) >= need


def test_pipeline_panel_does_not_grow(win):
    """Thêm nút không được làm khung Pipeline rộng quá mức tối thiểu: mỗi px ở đây là một px ảnh bị mất, nhãn trên ảnh hết chỗ."""
    win.load_pipeline_file(JOBS / "buoi12_do_luong.json")
    QApplication.processEvents()
    assert win.pipe_dock.widget().minimumSizeHint().width() <= win.pipe_dock.minimumWidth()
