"""Buổi 26: cửa sổ Chuyển đổi ảnh và bước ImageConvert trên viewer."""
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox          # noqa: E402

from tests.synthetic import BAYER_GAINS, make_bayer                                     # noqa: E402
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI               # noqa: E402
from vision_toolkit.gui import roi_edit as re_                              # noqa: E402
from vision_toolkit.gui.convert_dialog import ConvertDialog                 # noqa: E402
from vision_toolkit.gui.viewer import MainWindow                            # noqa: E402
from vision_toolkit.io.image_source import load_gray                        # noqa: E402
from vision_toolkit.tools.image_convert import ImageConvertTool           # noqa: E402
from vision_toolkit.io.raw_file import load_raw                             # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BAYER, JOBS, PLATE = ROOT / "samples" / "bayer", ROOT / "vision_toolkit" / "jobs", ROOT / "samples" / "plate"
GAINS = dict(gain_r=BAYER_GAINS[0], gain_b=BAYER_GAINS[1])


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def warnings(monkeypatch):
    got = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: got.append(a[2])))
    return got


@pytest.fixture
def win(app, warnings):
    w = MainWindow()
    yield w
    w.close()


def test_view_shows_the_converted_image_and_tools_measure_it(win):
    assert win.open_job_file(JOBS / "buoi26_anh_bayer.json")
    assert win.pipeline_result.verdict == DAT
    assert win.view.image is win.pipeline_result.image and win.image is not win.view.image
    win.tool_combo.setCurrentText("Histogram")
    win.view.set_roi(re_.RoiShape(re_.RECT, 320, 20, 40, 20, 0))
    assert win.run_tool()["std"] < 3 < win.image[10:30, 300:340].std()      # ảnh vào còn bàn cờ Bayer
    win.open_image(BAYER / "loi_ranh_27.png")
    assert win.pipeline_result.verdict == KHONG_DAT and win.view.image is win.pipeline_result.image
    win.close_pipeline()
    assert win.view.image is win.image


def test_zoom_survives_the_swap(win):
    win.open_image(BAYER / "train.png")
    win.view.set_zoom(4)
    win.new_job()
    win.add_convert_step(**GAINS)
    assert win.view.image is not win.image and win.view.zoom() == pytest.approx(4)


def test_build_a_job_on_a_bayer_image_from_nothing(win):
    win.open_image(BAYER / "train.png")
    win.new_job()
    assert win.add_convert_step(**GAINS) and win.pipeline_train_image == BAYER / "train.png"
    win.tool_combo.setCurrentText("Histogram")
    win.view.set_roi(re_.RoiShape(re_.RECT, 320, 20, 40, 20, 0))
    assert win.add_tool_step("nen") and win.pipeline.names() == ["doi_anh_1", "nen"]
    assert win.pipeline_result["nen"]["std"] < 3


def test_adding_the_step_to_an_old_job_retrains_it(win, warnings):
    win.open_job_file(JOBS / "buoi12_do_luong.json")
    win.pipeline_train_image = BAYER / "train.png"
    win.open_image(BAYER / "lech_2_xoay_nho.png")
    assert win.pipeline_result.verdict == KHONG_DAT
    assert win.add_convert_step(**GAINS) and win.pipeline.trained and win.pipeline_result.verdict == DAT
    assert not win.add_convert_step() and "cùng chiều" in warnings[-1]
    win.undo()
    assert win.pipeline_result.verdict == KHONG_DAT and win.view.image is win.image


def test_edit_the_step_in_its_own_window(win, monkeypatch):
    win.open_job_file(JOBS / "buoi26_anh_bayer.json")
    seen = []

    def go(dlg):
        seen.append((dlg.windowTitle(), dlg.image is win.image, dlg.open_btn.isVisibleTo(dlg)))
        dlg.form.set_value("method", "green")
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(ConvertDialog, "exec", go)
    win.activate_step("doi_anh")
    assert seen == [("ImageConvert: doi_anh", True, False)]
    assert win.pipeline.step("doi_anh").tool.method == "green" and win.pipeline.trained and win.pipeline_result.verdict == DAT
    win.undo()
    assert win.pipeline.step("doi_anh").tool.method == "edge_aware" and not win.unsaved_changes()
    assert win.begin_step_edit("doi_anh") and win.editing is None          # chuột phải ▸ Sửa: cùng một cửa sổ


def test_editing_a_tool_above_shows_its_own_image(win):
    win.open_job_file(JOBS / "buoi26_anh_bayer.json")
    assert win.begin_step_edit("lo_trai") and win.view.image is win.pipeline_result.image
    win.cancel_step_edit()
    win.open_image(BAYER / "train.png")
    win.new_job()
    win.tool_combo.setCurrentText("Histogram")
    win.view.set_roi(re_.RoiShape(re_.RECT, 320, 20, 40, 20, 0))
    win.add_tool_step("tho")
    win.add_convert_step(**GAINS)
    win.move_step("doi_anh_1", 1)
    assert win.begin_step_edit("tho") and win.view.image is win.image
    win.cancel_step_edit()
    assert win.view.image is win.pipeline_result.image


def test_open_raw_directly(win, warnings, tmp_path):
    assert win.open_image(BAYER / "raw" / "train.raw")
    assert "10 bit, RGGB" in win.statusBar().currentMessage() and win.image.dtype == np.uint8
    win.open_job_file(JOBS / "buoi12_do_luong.json")
    win.open_image(BAYER / "raw" / "loi_ranh_27.raw")
    assert win.pipeline_result.verdict == KHONG_DAT
    win.add_convert_step()
    assert win.pipeline_result.verdict == LOI and "đổi hai lần" in win.pipeline_result["doi_anh_1"].message
    shutil.copy(BAYER / "raw" / "train.raw", tmp_path / "le.raw")
    assert not win.open_image(tmp_path / "le.raw") and "le.json" in warnings[-1]


def test_dialog_raw_to_gray_file(win, tmp_path):
    win.open_image(BAYER / "raw" / "train.raw")
    dlg = win.open_convert_dialog()
    v = dlg.form.values()                                                  # mở lại file gốc, không dùng bản xám viewer đang giữ
    assert dlg.image.max() > 255 and (v["pattern"], v["bits"], v["black_level"], v["gain_r"]) == ("RGGB", 10, 64, 1.6)
    assert np.array_equal(dlg.result.image, win.image) and not dlg.raw_btn.isEnabled()
    assert dlg.save_image(tmp_path / "xám") and np.array_equal(load_gray(tmp_path / "xám.png"), win.image)
    dlg.form.set_value("direction", "gray_to_bayer")
    assert dlg.result is None and not dlg.save_btn.isEnabled() and "đã là ảnh từ cảm biến" in dlg.note.text()
    dlg.close()


def test_dialog_gray_to_bayer_and_raw(win, warnings, tmp_path):
    win.open_image(PLATE / "train.png")
    dlg = win.open_convert_dialog()
    for name, value in (("direction", "gray_to_bayer"), ("pattern", "GBRG"), ("bits", 10), ("black_level", 64), ("gain_r", 1.5)):
        dlg.form.set_value(name, value)
    dlg.packing.setCurrentIndex(1)
    assert "không có màu" in dlg.note.text() and dlg.save_raw(tmp_path / "ra")
    img, c = load_raw(tmp_path / "ra.raw")
    assert np.array_equal(img, dlg.result.image) and (c.pattern, c.bits, c.packing, c.gain_r) == ("GBRG", 10, "mipi", 1.5)
    assert not dlg.save_image(tmp_path / "a.jpg") and not dlg.save_image(tmp_path / "a.bmp") and len(warnings) == 2
    dlg._to_viewer()
    assert win.image is dlg.result.image
    dlg.close()


def test_dialog_explains_a_raw_without_config(win, tmp_path, monkeypatch):
    raw = tmp_path / "x.raw"
    shutil.copy(BAYER / "raw" / "train.raw", raw)
    dlg = win.open_convert_dialog()
    assert not dlg.save_btn.isEnabled()                                    # chưa có ảnh nào
    assert not dlg.open_file(raw) and "x.json" in dlg.source.text() and dlg.config_btn.isEnabled()
    other = tmp_path / "cấu hình khác.json"
    other.write_text(json.dumps({"w": 640, "h": 480, "bpp": 10, "cfa": "RGGB", "lens": 1}), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(other), "")))
    dlg._browse_config()
    assert dlg.result is not None and "lens" in dlg.source.text()
    dlg.close()


def test_mono_raw_disables_what_has_no_meaning(win, tmp_path):
    raw = tmp_path / "m.raw"
    raw.write_bytes(bytes(range(64)))
    (tmp_path / "m.json").write_text('{"width": 8, "height": 8, "bits": 8, "pattern": "MONO"}', encoding="utf-8")
    dlg = win.open_convert_dialog()
    assert dlg.open_file(raw) and not dlg.form.widgets["pattern"].isEnabled() and dlg.result.image[0, 5] == 5
    dlg.close()


def test_menu_of_the_step_has_no_code_entry(win):
    win.open_job_file(JOBS / "buoi26_anh_bayer.json")
    tree = win.pipe_tree
    texts = {n: [a.text() for a in tree.build_menu(next(i for i in tree._node_items() if i.text(0) == n or i.data(0, 256).key == n)).actions()]
             for n in ("doi_anh", "lo_trai")}
    assert "Sửa cách đổi ảnh…" in texts["doi_anh"] and "Viết code…" not in texts["doi_anh"] and "Viết code…" in texts["lo_trai"]


def test_step_window_opens_with_other_than_default_values(app, monkeypatch):
    """Điền tham số lúc cửa sổ chưa dựng xong từng gọi _changed quá sớm: lỗi chỉ in ra stderr nên các test khác vẫn đạt."""
    early = []
    real = ConvertDialog._changed
    monkeypatch.setattr(ConvertDialog, "_changed", lambda self, *a: (early.append(hasattr(self, "note")), real(self, *a)))
    tool = ImageConvertTool(pattern="GBRG", gain_r=1.6, gain_b=1.4, black_level=3)
    dlg = ConvertDialog(make_bayer(np.full((32, 32), 120.0), "GBRG"), None, None, tool)
    assert early and all(early)
    assert ImageConvertTool(**dlg.form.values()).get_params() == tool.get_params() and dlg.changes() == {}
    dlg.deleteLater()
