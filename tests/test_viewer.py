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
