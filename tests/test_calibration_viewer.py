"""Buổi 18: hiệu chuẩn qua viewer (Qt offscreen)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import csv
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QDialogButtonBox      # noqa: E402

from vision_toolkit.core.pipeline import DAT, KHONG_DAT            # noqa: E402
from vision_toolkit.gui.calibration_dialog import CalibrationDialog  # noqa: E402
from vision_toolkit.gui.viewer import MainWindow                   # noqa: E402
from vision_toolkit.run_folder import main as run_folder           # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CALIB, JOBS = ROOT / "samples" / "calib", ROOT / "vision_toolkit" / "jobs"


@pytest.fixture
def win():
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.show()
    app.processEvents()
    yield w
    w.close()


def calibrated_dialog(win):
    assert win.open_image(CALIB / "tam_mau.png")
    dlg = CalibrationDialog(win.image, "", win)
    assert dlg.compute(), dlg.status.text()
    return dlg


def test_dialog_compares_both_models_and_resets_when_pitch_changes(win):
    dlg = calibrated_dialog(win)
    ok = dlg.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert dlg.table.rowCount() == 2 and ok.isEnabled()
    assert dlg.calibration.model == "homography" and dlg.calibration.rms_mm < 0.002
    dlg.model.setCurrentIndex(1)
    assert dlg.calibration.model == "scale" and dlg.calibration.rms_mm > 0.5
    dlg.pitch[0].setValue(9.97)
    assert dlg.calibration is None and not ok.isEnabled() and dlg.table.rowCount() == 0


def test_dialog_explains_failure(win):
    dlg = CalibrationDialog(np.full((100, 100), 90, np.uint8), "", win)
    assert not dlg.compute() and "Không hiệu chuẩn được" in dlg.status.text()


def test_calibrate_then_single_tool_and_cursor_show_mm(win, tmp_path):
    win.apply_calibration_dialog(calibrated_dialog(win))
    assert len(win.view.graphics) > 187 and "mm/px" in win.calib_label.text()
    f = tmp_path / "cam.json"
    assert win.save_calibration_file(f)
    win.set_calibration(None)
    assert win.open_job_file(f) and win.calibration is not None
    win._show_cursor(640, 480)
    assert " mm " in win.statusBar().currentMessage()
    job = json.loads((JOBS / "buoi18_do_mm.json").read_text(encoding="utf-8"))
    hole = next(s for s in job["steps"] if s["name"] == "lo_trai")
    t = tmp_path / "lo.json"
    t.write_text(json.dumps({"format": "vision_toolkit.tool", "version": 1, "tool": hole["tool"], "roi": hole["roi"]}), encoding="utf-8")
    assert win.open_image(CALIB / "vat" / "vat_giua.png") and win.open_job_file(t)
    mm = float(win.summary.text().split("bán kính = ")[1].split(" mm")[0])
    assert mm == pytest.approx(6.0, abs=0.005)
    win.set_image(np.zeros((100, 120), np.uint8))
    win._show_cursor(5, 5)
    assert " mm " not in win.statusBar().currentMessage()            # ảnh khác cỡ: không hiện số mm sai


def test_job_brings_its_calibration_and_swapping_needs_a_click(win):
    assert win.load_pipeline_file(JOBS / "buoi18_do_mm.json")
    own = win.pipeline.calibration
    assert win.calibration is own and win.pipeline_result.verdict == DAT
    dlg = calibrated_dialog(win)
    dlg.model.setCurrentIndex(1)
    win.apply_calibration_dialog(dlg)
    assert win.pipeline.calibration is own                           # viewer không tự đổi hiệu chuẩn của job
    assert win.open_image(CALIB / "vat" / "vat_trai.png") and win.pipeline_result.verdict == DAT
    assert win.attach_calibration() and win.pipeline_result.verdict == KHONG_DAT


def test_folder_run_writes_mm_units(tmp_path):
    assert run_folder([str(JOBS / "buoi18_do_mm.json"), str(CALIB / "vat"), "--out", str(tmp_path)]) == 1
    d = next(tmp_path.iterdir())
    rows = {r["anh"]: r["ket_luan"] for r in csv.DictReader(open(d / "ket_qua.csv", encoding="utf-8-sig", newline=""))}
    assert rows == {"loi_ranh_rong.png": KHONG_DAT, "vat_giua.png": DAT, "vat_phai.png": DAT, "vat_trai.png": DAT}
    units = {r["phep_do"]: r["don_vi"] for r in csv.DictReader(open(d / "tong_hop.csv", encoding="utf-8-sig", newline=""))}
    assert units["g_kc_2lo"] == units["g_r_trai"] == "mm" and units["g_vuong_goc"] == "°"
