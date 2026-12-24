"""Test viewer PySide6 chạy không cần màn hình (Qt offscreen). Bỏ qua nếu chưa cài PySide6."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # phải đặt TRƯỚC khi tạo QApplication

import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt                  # noqa: E402
from PySide6.QtTest import QTest               # noqa: E402
from PySide6.QtWidgets import QApplication     # noqa: E402

from tests.synthetic import make_bars, make_slanted_bars                      # noqa: E402
from vision_toolkit.core import RectROI, RotatedRectROI                        # noqa: E402
from vision_toolkit.gui import roi_edit as re_                                 # noqa: E402
from vision_toolkit.gui.qt_image import gray_to_qimage, qimage_to_gray        # noqa: E402
from vision_toolkit.gui.viewer import MainWindow                               # noqa: E402
from vision_toolkit.io.image_source import load_gray                           # noqa: E402
from vision_toolkit.tools import CaliperTool                                   # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app):
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    app.processEvents()
    yield w
    w.close()


# --- chuyển ảnh ---

@pytest.mark.parametrize("width", [320, 321, 1, 7])
def test_qimage_round_trip_any_width(app, width):
    """Bề rộng lẻ (không chia hết 4) là chỗ dễ sai stride."""
    img = np.random.default_rng(0).integers(0, 256, (13, width), dtype=np.uint8)
    assert np.array_equal(qimage_to_gray(gray_to_qimage(img)), img)
    assert np.array_equal(qimage_to_gray(gray_to_qimage(img[:, ::2])), img[:, ::2])   # mảng không liền


def test_load_gray_unicode_path_and_color(tmp_path):
    folder = tmp_path / "Ảnh mẫu thử"
    folder.mkdir()
    gray = np.arange(60, dtype=np.uint8).reshape(6, 10)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    buf.tofile(str(folder / "màu.png"))
    assert np.array_equal(load_gray(folder / "màu.png"), gray)
    ok, buf = cv2.imencode(".png", (gray.astype(np.uint16) * 100))
    buf.tofile(str(folder / "16bit.png"))
    assert load_gray(folder / "16bit.png").dtype == np.uint16


# --- tọa độ hiển thị ---

def test_pixel_center_lands_on_integer_scene_coordinate(win, app):
    """Pixel (10, 7) sáng; ở zoom 16× điểm scene (10, 7) phải rơi đúng giữa ô sáng trên màn hình."""
    img = np.zeros((20, 30), np.uint8)
    img[7, 10] = 255
    win.set_image(img)
    win.view.set_zoom(16)
    win.view.centerOn(10, 7)
    app.processEvents()
    shot = win.view.viewport().grab().toImage()

    def gray_at(x, y):
        p = win.view.mapFromScene(x, y)
        return shot.pixelColor(p).value()
    assert gray_at(10, 7) == 255
    assert gray_at(10.4, 7.4) == 255 and gray_at(9.6, 6.6) == 255      # vẫn trong pixel
    assert gray_at(10.6, 7) == 0 and gray_at(10, 6.4) == 0              # đã sang pixel bên cạnh


# --- chạy Tool qua viewer ---

def test_viewer_result_equals_direct_tool_call(win, app):
    img = make_bars([(120.4, 200.7)])
    win.set_image(img)
    win.form.set_value("mode", "pair")
    win.form.set_value("expected_width", 80)
    win.view.set_roi(re_.RoiShape.from_roi(RectROI(80, 20, 160, 200)))
    app.processEvents()
    r = win.last_result
    direct = CaliperTool(mode="pair", expected_width=80).run(img, RectROI(80, 20, 160, 200))
    assert r.success and r["width"] == pytest.approx(direct["width"], abs=1e-12)
    assert r["width"] == pytest.approx(80.3, abs=0.07)
    assert win.table.rowCount() == 2
    assert f"{direct['width']:.3f}" in win.summary.text()
    assert len(win.view.graphics) == 4             # ROI + 2 cạnh + đường bề rộng


def test_mouse_drag_creates_rotated_roi_and_measures(win, app):
    """Kéo chuột thật (QTest) cắt ngang thanh nghiêng 5° → ROI xoay đúng hướng → đo đúng 80.3."""
    img = make_slanted_bars([(-40.15, 40.15)], 5)
    win.set_image(img)
    win.roi_editor.kind.setCurrentIndex(win.roi_editor.kind.findData(re_.ROTATED))
    win.form.set_value("mode", "pair")
    c = np.array([159.5, 119.5])
    u = np.array([np.cos(np.deg2rad(5)), np.sin(np.deg2rad(5))])
    p0, p1 = c - 60 * u, c + 60 * u
    vp = win.view.viewport()
    to_screen = lambda p: win.view.mapFromScene(*p)
    QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, to_screen(p0))
    QTest.mouseMove(vp, to_screen((p0 + p1) / 2))
    QTest.mouseMove(vp, to_screen(p1))
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, to_screen(p1))
    app.processEvents()
    roi = win.view.roi.to_roi()
    assert isinstance(roi, RotatedRectROI)
    px = 1 / win.view.zoom()                        # chuột chỉ chính xác tới 1 px màn hình
    assert roi.angle_deg == pytest.approx(5, abs=1.5 * np.degrees(px / 60))
    assert (roi.cx, roi.cy) == pytest.approx(tuple(c), abs=px)
    assert win.roi_editor.spins["angle"].value() == pytest.approx(roi.angle_deg, abs=1e-3)
    assert win.last_result["width"] == pytest.approx(80.3, abs=0.07)


def test_roi_spinbox_edits_roi(win, app):
    win.set_image(make_bars([(120.4, 200.7)]))
    win.view.set_roi(re_.RoiShape.from_roi(RectROI(80, 20, 160, 200)))
    win.roi_editor.spins["cx"].setValue(200.0)
    app.processEvents()
    assert win.view.roi.to_roi().x == pytest.approx(120, abs=1)


def test_error_is_shown_not_raised(win, app):
    win.set_image(make_bars([(120.4, 200.7)]))
    win.view.set_roi(re_.RoiShape(re_.ROTATED, 10, 10, 60, 20, 30))    # thò ra ngoài ảnh
    app.processEvents()
    assert win.last_result.success is False
    assert "Lỗi" in win.summary.text() and win.view.graphics == []


def test_histogram_without_roi_uses_whole_image(win, app):
    img = make_bars([(120.4, 200.7)])
    win.set_image(img)
    win.tool_combo.setCurrentText("Histogram")
    r = win.run_tool()
    assert r["mean"] == pytest.approx(img.mean())


def test_linefinder_in_viewer(win, app):
    """ToolSpec LineFinder: viewer dựng tool, chạy trên ROI xoay, kết quả trùng gọi trực tiếp, có mũi tên quét."""
    from tests.synthetic import make_slanted_edge
    from vision_toolkit.tools import LineFinderTool
    img = make_slanted_edge(-5, center=(160, 120))
    win.set_image(img)
    win.tool_combo.setCurrentText("LineFinder")
    assert win.view.scan_axis == "x"
    roi = RotatedRectROI(160, 120, 60, 200, -5)
    win.view.set_roi(re_.RoiShape.from_roi(roi))
    app.processEvents()
    r = win.last_result
    direct = LineFinderTool().run(img, roi)
    assert r.success and r["angle_deg"] == pytest.approx(direct["angle_deg"], abs=1e-12)
    assert r["angle_deg"] == pytest.approx(85, abs=0.05)
    assert win.table.rowCount() == 10 and "góc" in win.summary.text()


# --- buổi 6: vành khuyên, CircleFinder, Blob ---

def test_circlefinder_switches_to_annulus_and_measures(win, app):
    from vision_toolkit.core import AnnulusROI
    from vision_toolkit.tools import CircleFinderTool
    img = load_gray("samples/images/circle_defect.png")
    win.set_image(img)
    win.tool_combo.setCurrentText("CircleFinder")
    assert win.roi_editor.current_kind() == re_.ANNULUS            # tool chỉ nhận vành khuyên: tự đổi
    assert win.view.scan_axis == "outward"
    roi = AnnulusROI(160, 120, 55, 90)
    win.view.set_roi(re_.RoiShape.from_roi(roi))
    app.processEvents()
    r = win.last_result
    direct = CircleFinderTool().run(img, roi)
    assert r.success and (r["cx"], r["cy"], r["r"]) == pytest.approx((direct["cx"], direct["cy"], direct["r"]),
                                                                    abs=1e-12)
    assert r["n_used"] == 21 and win.table.rowCount() == 24
    assert "r = " in win.summary.text()
    assert not win.roi_editor.form.isRowVisible(win.roi_editor.spins["width"])
    assert win.roi_editor.spins["r_outer"].value() == 90
    win.form.set_value("scan", "inward")
    assert win.view.scan_axis == "inward"


def test_mouse_drag_creates_annulus(win, app):
    win.set_image(load_gray("samples/images/circle.png"))
    win.tool_combo.setCurrentText("CircleFinder")
    vp = win.view.viewport()
    to_screen = lambda p: win.view.mapFromScene(*p)
    c, e = (160.25, 120.75), (160.25 + 70.5, 120.75)
    QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, to_screen(c))
    QTest.mouseMove(vp, to_screen((195, 120.75)))
    QTest.mouseMove(vp, to_screen(e))
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, to_screen(e))
    app.processEvents()
    roi = win.view.roi.to_roi()
    px = 1 / win.view.zoom()
    assert (roi.cx, roi.cy) == pytest.approx(c, abs=px)
    assert (roi.r_inner + roi.r_outer) / 2 == pytest.approx(70.5, abs=2 * px)
    r = win.last_result
    assert r.success and r["r"] == pytest.approx(70.5, abs=0.05)


def test_spinbox_edits_annulus(win, app):
    win.set_image(load_gray("samples/images/circle.png"))
    win.tool_combo.setCurrentText("CircleFinder")
    win.view.set_roi(re_.AnnulusShape(160, 120, 55, 90))
    win.roi_editor.spins["span"].setValue(180)
    app.processEvents()
    assert win.view.roi.span == 180
    assert win.last_result["arc_deg"] < 181


def test_blob_in_viewer(win, app):
    from vision_toolkit.tools import BlobTool
    img = load_gray("samples/images/blobs.png")
    win.set_image(img)
    win.tool_combo.setCurrentText("Blob")
    roi = RectROI(0, 0, 320, 240)
    win.view.set_roi(re_.RoiShape.from_roi(roi))
    win.form.set_value("connectivity", "4")
    win.form.set_value("exclude_border", True)
    win.form.set_value("expected_count", 4)
    app.processEvents()
    r = win.last_result
    direct = BlobTool(connectivity=4, exclude_border=True, expected_count=4).run(img, roi)
    assert r.success and r.passed and r["count"] == 4
    assert [b["area"] for b in r["blobs"]] == [b["area"] for b in direct["blobs"]]
    assert win.table.rowCount() == 4 and "PASS" in win.summary.text()
    assert win.plot.hist is not None and win.plot.threshold == r["threshold"]


def test_annulus_roi_rejected_by_caliper(win, app):
    win.set_image(load_gray("samples/images/circle.png"))
    win.tool_combo.setCurrentText("CircleFinder")
    win.view.set_roi(re_.AnnulusShape(160, 120, 55, 90))
    win.tool_combo.setCurrentText("Caliper")                     # Caliper không nhận vành khuyên
    app.processEvents()
    assert win.roi_editor.current_kind() == re_.RECT and win.view.roi.kind == re_.RECT


# --- buổi 7: lỗi mở file, PatternMatch ---

def test_load_gray_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Không tìm thấy file ảnh"):
        load_gray(tmp_path / "khong_co.png")
    with pytest.raises(FileNotFoundError):
        load_gray(tmp_path)                                   # thư mục, không phải file


def test_open_missing_file_does_not_crash(win, app, monkeypatch):
    """Bug buổi 6: file không tồn tại → FileNotFoundError văng ra, viewer thoát. Giờ chỉ báo lỗi."""
    from PySide6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))   # hộp thoại modal: chặn
    win.set_image(load_gray("samples/images/blobs.png"))
    assert win.open_image("samples/images/khong_co_file_nay.png") is False
    assert shown and "Không tìm thấy" in shown[0]
    assert win.image is not None and win.path is None             # ảnh cũ vẫn giữ nguyên


def test_pattern_match_train_and_find(win, app):
    from vision_toolkit.tools import PatternMatchTool
    from vision_toolkit.tools.pattern_match import train_template
    img = load_gray("samples/public/camera.png")
    win.set_image(img)
    win.tool_combo.setCurrentText("PatternMatch")
    assert win.train_box.isVisible()
    tpl_roi = RectROI(240, 100, 80, 64)
    win.view.set_roi(re_.RoiShape.from_roi(tpl_roi))
    app.processEvents()
    assert "Chưa có mẫu" in win.summary.text()                    # chưa train: báo, không sập
    assert win.train_from_roi()
    assert win.template.shape == (64, 80)
    search = RectROI(180, 50, 200, 170)
    win.view.set_roi(re_.RoiShape.from_roi(search))
    app.processEvents()
    r = win.last_result
    # viewer mặc định tìm mọi góc −180..180 (buổi 8)
    direct = PatternMatchTool(train_template(img, tpl_roi), angle_min=-180, angle_max=180).run(img, search)
    assert r.success and r.passed and r["count"] == 1
    assert r["matches"][0]["x"] == pytest.approx(direct["matches"][0]["x"], abs=1e-12)
    assert abs(r["matches"][0]["angle"]) < 0.05
    assert win.table.columnCount() == 5
    # Khớp đúng vị trí train (score 1), nhưng đỉnh NCC không đối xứng nên subpixel lệch ~0.013 px, không phải 0.
    assert r["matches"][0]["x"] == pytest.approx(240 + 39.5, abs=0.05)
    assert win.table.rowCount() == 1 and "PASS" in win.summary.text()
    win.tool_combo.setCurrentText("Blob")
    assert not win.train_box.isVisible()


def test_pattern_match_rotation_params_in_form(win, app):
    """Buổi 8: form có khoảng góc + số cấp pyramid; ô levels = minimum hiện "Tự động" và trả None."""
    win.tool_combo.setCurrentText("PatternMatch")
    app.processEvents()
    form = win.form
    assert form.widgets["levels"].specialValueText() == "Tự động"
    vals = form.values()
    assert vals["levels"] is None and vals["angle_min"] == -180 and vals["angle_max"] == 180
    assert vals["smooth_sigma"] == 1.0


# --- buổi 10: lưu / mở Tool + ROI ---

def test_save_and_load_tool_file_restores_everything(win, app, tmp_path):
    img = make_bars([(100, 140)])
    win.set_image(img)
    win.tool_combo.setCurrentText("Caliper")
    win.form.set_value("mode", "pair")
    win.form.set_value("filter_sigma", 1.7)
    roi = RotatedRectROI(120.0, 120.0, 90.0, 30.0, 0.0)
    win.view.set_roi(re_.RoiShape.from_roi(roi))
    app.processEvents()
    width = win.last_result["width"]
    path = tmp_path / "caliper.json"
    assert win.save_tool_file(path)

    win.tool_combo.setCurrentText("Blob")                     # đổi hết đi
    win.view.set_roi(None)
    assert win.load_tool_file(path)
    app.processEvents()
    assert win.tool_combo.currentText() == "Caliper"
    vals = win.form.values()
    assert vals["mode"] == "pair" and vals["filter_sigma"] == pytest.approx(1.7)
    assert win.view.roi.to_roi() == roi
    assert win.last_result["width"] == pytest.approx(width, abs=1e-12)    # tự chạy lại, cùng kết quả


def test_load_tool_file_keeps_hidden_params_and_template(win, app, tmp_path):
    from vision_toolkit.io.tool_file import save_tool
    from vision_toolkit.tools import LineFinderTool, PatternMatchTool
    path = save_tool(tmp_path / "lf.json", LineFinderTool(seed=7, ransac_iterations=50), None)
    assert win.load_tool_file(path)
    assert win.hidden_params == {"min_points": 3, "ransac_iterations": 50, "seed": 7}
    tool = win._build_tool()
    assert tool.seed == 7 and tool.ransac_iterations == 50          # không mất khi chạy / lưu lại

    tpl = (np.arange(30 * 20).reshape(20, 30) % 200).astype(np.uint8)
    path = save_tool(tmp_path / "pm.json", PatternMatchTool(tpl, min_score=0.6), RectROI(0, 0, 50, 40))
    assert win.load_tool_file(path)
    assert win.tool_combo.currentText() == "PatternMatch" and np.array_equal(win.template, tpl)
    assert win.form.values()["min_score"] == pytest.approx(0.6)
    assert win.form.values()["angle_min"] == 0               # giá trị trong file thắng mặc định viewer (−180)


def test_load_bad_tool_file_does_not_crash(win, app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: shown.append(a[2]))
    bad = tmp_path / "x.json"
    bad.write_text("{không phải json", encoding="utf-8")
    assert win.load_tool_file(bad) is False and "JSON" in shown[0]


# --- Pipeline (buổi 11) ---

def test_pipeline_open_run_and_browse(win, app):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    assert win.load_pipeline_file(root / "vision_toolkit" / "jobs" / "buoi11_tam_chi_tiet.json")
    # file job ghi ảnh train ⇒ viewer tự mở ảnh đó và chạy
    assert win.path.name == "train.png"
    assert win.pipeline_result is not None and win.pipeline_result.passed
    assert win.pipe_table.rowCount() == len(win.pipeline.steps)
    assert win.pipe_table.item(0, 1).text() == "OK"
    assert "ĐẠT" in win.pipe_verdict.text()
    # PgDown: ảnh kế tiếp trong thư mục (theo tên) → pipeline tự chạy lại
    assert win.step_image(-1)                                 # trước train.png là loi_vet_ban.png
    assert win.path.name == "loi_vet_ban.png"
    assert "KHÔNG ĐẠT" in win.pipe_verdict.text()
    names = [win.pipe_table.item(i, 0).text() for i in range(win.pipe_table.rowCount())]
    assert win.pipe_table.item(names.index("vet_ban"), 1).text() == "KHÔNG ĐẠT"
    # chọn dòng fixture: bảng Kết quả hiện chi tiết
    win.pipe_table.selectRow(names.index("fx_2lo"))
    app.processEvents()
    assert "fx_2lo" in win.summary.text() and win.table.rowCount() == 7
    win.open_image(root / "samples" / "plate" / "loi_mat_dau_F.png")
    assert "LỖI" in win.pipe_verdict.text()
    assert win.pipe_table.item(names.index("lo_trai"), 1).text() == "BỎ QUA"
    # ROI đã dời được vẽ (xanh lơ) khi chạy ảnh tốt; tắt ô "Vẽ ROI" thì bớt nét
    win.open_image(root / "samples" / "plate" / "lech_4_xoay_lon.png")
    n_with = len(win.pipeline_result.graphics(rois=True))
    assert n_with > len(win.pipeline_result.graphics(rois=False))
    win.close_pipeline()
    assert win.pipeline is None and win.pipe_table.rowCount() == 0


def test_load_bad_pipeline_file_does_not_crash(win, app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    p = tmp_path / "x.json"
    p.write_text('{"format": "vision_toolkit.tool"}', encoding="utf-8")
    assert not win.load_pipeline_file(p)
    assert shown and "Pipeline" in shown[0] and win.pipeline is None


def test_retrain_on_shifted_image_explains_why(win, app, monkeypatch):
    """Bấm "Train lại" khi đang mở ảnh lệch: không train, báo rõ lý do + tên ảnh train; train.png vẫn train được."""
    from pathlib import Path
    from PySide6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    root = Path(__file__).resolve().parents[1]
    assert win.load_pipeline_file(root / "vision_toolkit" / "jobs" / "buoi11_tam_chi_tiet.json")
    old = {s.name: s.fixture.train_pose for s in win.pipeline.steps if hasattr(s, "sources")}
    win.open_image(root / "samples" / "plate" / "lech_4_xoay_lon.png")
    assert not win.train_pipeline()
    assert shown and "ảnh train" in shown[0] and "train.png" in shown[0] and "lech_4_xoay_lon.png" in shown[0]
    # pose_train cũ giữ nguyên, ảnh lệch vẫn chạy ĐẠT
    assert {s.name: s.fixture.train_pose for s in win.pipeline.steps if hasattr(s, "sources")} == old
    win.run_pipeline()
    assert win.pipeline_result.passed
    win.open_image(root / "samples" / "plate" / "train.png")
    assert win.train_pipeline() and win.pipeline_result.passed


# --- Gauge (buổi 12) ---

def test_gauge_rows_edit_tolerance_and_save(win, app, tmp_path, monkeypatch):
    from pathlib import Path
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from vision_toolkit.io.pipeline_file import load_pipeline
    root = Path(__file__).resolve().parents[1]
    assert win.load_pipeline_file(root / "vision_toolkit" / "jobs" / "buoi12_do_luong.json")
    assert win.pipeline_result.passed and win.tool_combo.findText("Gauge") == -1      # chỉ dùng trong Pipeline
    win.open_image(root / "samples" / "plate" / "loi_ranh_27.png")
    row = win.pipeline.names().index("g_rong_ranh")
    assert win.pipe_table.item(row, 1).text() == "KHÔNG ĐẠT" and "KHÔNG ĐẠT" in win.pipe_verdict.text()
    assert "be_rong_ranh.width" in win.pipe_table.item(row, 3).text()
    win.pipe_table.selectRow(row)
    app.processEvents()
    assert win.table.rowCount() == 7 and "27.0" in win.table.item(0, 1).text()
    # nới dung sai ⇒ chạy lại ngay, ĐẠT; giá trị sai ⇒ báo lỗi, giữ giá trị cũ
    assert win.apply_gauge("g_rong_ranh", {"nominal": 24.0, "tol_minus": 0.1, "tol_plus": 3.1})
    assert win.pipeline_result.passed and win.pipe_table.item(row, 1).text() == "OK"
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    assert not win.apply_gauge("g_rong_ranh", {"tol_minus": None, "tol_plus": None}) and shown
    # lưu khi đang mở ảnh LỖI: file job vẫn phải ghi ảnh TRAIN, dung sai mới được giữ
    out = tmp_path / "job.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    win.save_pipeline_dialog()
    p, info = load_pipeline(out)
    assert info["image"] == "samples/plate/train.png" and p.step("g_rong_ranh").tool.tol_plus == 3.1


def test_gauge_dialog_shows_current_values(win, app, monkeypatch):
    from pathlib import Path
    from PySide6.QtWidgets import QDialog, QDoubleSpinBox
    root = Path(__file__).resolve().parents[1]
    win.load_pipeline_file(root / "vision_toolkit" / "jobs" / "buoi12_do_luong.json")

    def fake_exec(dlg):
        spins = {s.objectName(): s for s in dlg.findChildren(QDoubleSpinBox)}
        assert spins["nominal"].value() == 24.0 and spins["tol_plus"].value() == 0.1
        spins["tol_minus"].setValue(spins["tol_minus"].minimum())          # "Không giới hạn dưới"
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(QDialog, "exec", fake_exec)
    win.pipe_table.selectRow(0)                      # dòng PatternMatch: không có gì để sửa, không mở hộp thoại
    win.edit_gauge_dialog()
    assert "Gauge" in win.statusBar().currentMessage()
    win.pipe_table.selectRow(win.pipeline.names().index("g_rong_ranh"))
    win.edit_gauge_dialog()
    assert win.pipeline.step("g_rong_ranh").tool.tol_minus is None


# --- buổi 15: mở file job tự nhận loại, cảnh báo ảnh khác, chạy cả thư mục ---

def _jobs():
    from vision_toolkit.gui.viewer import ROOT_DIR
    return ROOT_DIR / "vision_toolkit" / "jobs"


@pytest.mark.parametrize("dialog", ["load_tool_dialog", "load_pipeline_dialog"])
def test_either_menu_opens_either_kind(win, app, monkeypatch, dialog):
    """Lỗi buổi 14: mở file Tool bằng menu Pipeline thì báo sai định dạng."""
    from PySide6.QtWidgets import QFileDialog
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(_jobs() / "vidu_caliper_bar_slanted.json"), "")))
    getattr(win, dialog)()
    assert win.last_result["width"] == pytest.approx(80.3, abs=0.02) and win.pipeline is None
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(_jobs() / "buoi11_tam_chi_tiet.json"), "")))
    getattr(win, dialog)()
    assert win.pipeline is not None


def test_open_job_file_rejects_other_json(win, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    msgs = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: msgs.append(a[2])))
    (tmp_path / "x.json").write_text("[]", encoding="utf-8")
    assert not win.open_path(tmp_path / "x.json") and not win.open_path(tmp_path / "khong_co.json")
    assert len(msgs) == 2


@pytest.mark.parametrize("answer", ["file", "giu", "huy"])
def test_tool_file_on_other_image_asks(win, app, monkeypatch, answer):
    from vision_toolkit.gui.viewer import SAMPLES_DIR
    win.open_image(SAMPLES_DIR / "circle.png")
    before = win.tool_combo.currentText()
    asked = []
    monkeypatch.setattr(win, "_ask_image", lambda img, found: asked.append((img.name, found)) or answer)
    job = _jobs() / "vidu_blob_parts.json"
    assert win.load_tool_file(job) is (answer != "huy")
    assert asked == [("parts.png", True)]
    assert win.path.name == ("parts.png" if answer == "file" else "circle.png")
    if answer == "huy":
        assert win.tool_combo.currentText() == before and win.view.roi is None
    if answer == "giu":
        assert "CHÚ Ý" in win.statusBar().currentMessage()
    if answer == "file":                       # đang mở đúng ảnh đó rồi: không hỏi nữa
        assert win.load_tool_file(job) and len(asked) == 1


def test_ask_image_box_buttons(win, monkeypatch):
    """Hộp thoại thật: nút mặc định là mở ảnh của file; file ảnh không còn thì không có nút đó."""
    from pathlib import Path
    from PySide6.QtWidgets import QMessageBox
    seen = []

    def fake_exec(box):
        seen.append([b.text() for b in box.buttons()])
        box.defaultButton().click()
    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    assert win._ask_image(Path("a.png"), True) == "file"
    assert win._ask_image(Path("a.png"), False) == "huy"
    assert len(seen[0]) == 3 and len(seen[1]) == 2


@pytest.fixture
def batch(win, app, tmp_path, monkeypatch):
    from vision_toolkit.gui import app_paths
    from vision_toolkit.gui.viewer import PLATE_DIR
    monkeypatch.setattr(app_paths, "results_dir", lambda: tmp_path / "kết quả")
    win.load_pipeline_file(_jobs() / "buoi12_do_luong.json")
    dlg = win.open_batch_dialog()
    dlg.style_combo.setCurrentIndex(dlg.style_combo.findData("quoc_te"))
    dlg.folder_edit.setText(str(PLATE_DIR))
    yield dlg
    dlg.close()


def _wait(app, cond, seconds=60):
    import time
    end = time.monotonic() + seconds
    while not cond():
        assert time.monotonic() < end, "quá thời gian chờ"
        app.processEvents()
        time.sleep(0.005)


def test_batch_dialog_runs_and_opens_image(win, app, batch):
    import csv
    pipe = win.pipeline
    assert batch.start() and not batch.start()                         # bấm Chạy hai lần: chỉ một lô
    pipe.step("g_rong_ranh").tool.set_params(nominal=99.0)             # sửa dung sai GIỮA LÚC chạy: lô không đổi
    _wait(app, lambda: not batch.running)
    assert batch.summary.counts == {"ĐẠT": 7, "KHÔNG ĐẠT": 4, "LỖI": 1}
    assert batch.table.rowCount() == 12 and batch.run_btn.isEnabled()
    with open(batch.run_dir / "ket_qua.csv", encoding="utf-8-sig", newline="") as f:
        assert [r["ket_luan"] for r in csv.DictReader(f)] == [batch.table.item(i, 2).text() for i in range(12)]
    pipe.step("g_rong_ranh").tool.set_params(nominal=24.0)
    batch.table.cellDoubleClicked.emit(9, 0)
    assert win.path.name == "loi_ranh_27.png" and win.pipeline_result.verdict == "KHÔNG ĐẠT"


def test_batch_dialog_stop_and_close_while_running(win, app, batch):
    batch.start()
    _wait(app, lambda: batch.table.rowCount() >= 1)
    batch.stop()
    _wait(app, lambda: not batch.running)
    assert batch.summary.stopped and batch.summary.done < 12
    first = batch.run_dir
    batch.start()
    win.close()                                                        # đóng viewer khi đang chạy: không sập
    assert batch.worker is None or batch.worker.isFinished()
    assert batch.run_dir != first and (batch.run_dir / "tong_hop.csv").is_file()


def test_batch_dialog_reports_problems(win, app, batch, monkeypatch, tmp_path):
    batch.folder_edit.setText("")
    assert not batch.start() and "Chưa chọn thư mục" in batch.status.text()
    batch.folder_edit.setText(str(tmp_path / "không có"))
    assert not batch.start() and not batch.running
    from vision_toolkit.gui import batch_dialog
    from vision_toolkit.gui.viewer import PLATE_DIR

    def full(self, item, image=None):
        raise OSError("hết chỗ")
    monkeypatch.setattr(batch_dialog.ResultLogger, "add", full)
    batch.folder_edit.setText(str(PLATE_DIR))
    batch.start()
    _wait(app, lambda: not batch.running)
    assert "hết chỗ" in batch.status.text() and batch.summary is None


def test_batch_needs_pipeline(win):
    assert win.open_batch_dialog() is None


# --- MTF/SFR (buổi 17) ---

def test_mtf_job_shows_sfr_curve_table_and_label(win, app):
    assert win.load_tool_file(_jobs() / "vidu_mtf_edge_slanted.json")
    r = win.last_result
    assert r.success and r["mtf50"] == pytest.approx(0.180, abs=0.01)
    assert win.plot.sfr is r.values and win.plot.hist is None and win.plot.profile is None
    win.plot.grab()                                             # vẽ thật, không được ném lỗi
    assert win.table.item(0, 0).text() == "MTF50" and "cy/px" in win.table.item(0, 1).text()
    win.form.set_value("pixel_um", 2.0)
    win.run_tool()
    assert any("lp/mm" in win.table.item(i, 1).text() for i in range(win.table.rowCount()))
    win.tool_combo.setCurrentText("Histogram")                  # đổi tool: đồ thị cũ không được ở lại
    win.run_tool()
    assert win.plot.sfr is None


def test_mtf_pipeline_on_sample_chart(win, app):
    from vision_toolkit.gui.viewer import SFR_DIR
    assert win.load_pipeline_file(_jobs() / "buoi17_mtf_5_vung.json")
    assert win.path.name == "tot.png" and win.pipeline_result.verdict == "ĐẠT"
    win.open_image(SFR_DIR / "loi_lech_ong_kinh.png")
    assert win.pipeline_result.verdict == "KHÔNG ĐẠT"
    win.pipe_table.selectRow(2)
    assert win.plot.sfr is not None
