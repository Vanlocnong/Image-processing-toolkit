"""Test RotatedRectROI, nội suy song tuyến và Caliper trên cạnh/thanh nghiêng."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.synthetic import make_edge, make_slanted_bars, make_slanted_edge
from vision_toolkit.core import RectROI, RotatedRectROI, bilinear
from vision_toolkit.tools import CaliperTool

IMG_DIR = Path(__file__).resolve().parents[1] / "samples" / "images"
TOL, TOL_WIDTH = 0.05, 0.07
C = ((320 - 1) / 2, (240 - 1) / 2)   # tâm ảnh tự sinh 320x240


# --- hình học ROI ---

def test_axes_follow_image_convention():
    u, v = RotatedRectROI(0, 0, 10, 4, 90).axes
    assert u == pytest.approx([0, 1])     # +90°: u từ +x quay về +y (xuống dưới)
    assert v == pytest.approx([-1, 0])


def test_local_image_round_trip():
    roi = RotatedRectROI(100.3, 80.7, 50, 20, 33)
    x, y = roi.to_image([-25, 0, 12.5], [10, 0, -3])
    u, v = roi.to_local(x, y)
    assert u == pytest.approx([-25, 0, 12.5]) and v == pytest.approx([10, 0, -3])


def test_corners_bbox_and_mask():
    roi = RotatedRectROI(50, 40, 40, 10, 90)          # xoay 90°: thành chữ nhật đứng 10 x 40
    assert np.allclose(roi.corners(), [[55, 20], [55, 60], [45, 60], [45, 20]])
    x, y, w, h = roi.bounding_box()
    assert (x, y) == (45, 20) and w >= 11 and h >= 41
    tilted = RotatedRectROI(50, 40, 40, 10, 30)
    assert tilted.mask((100, 100)).sum() == pytest.approx(400, rel=0.1)   # ≈ diện tích


def test_bad_size_rejected():
    with pytest.raises(ValueError):
        RotatedRectROI(0, 0, 0, 10)


# --- nội suy song tuyến ---

def test_bilinear_example_from_diagram():
    img = np.array([[40, 200], [60, 190]], np.uint8)
    assert bilinear(img, np.array(0.3), np.array(0.6)) == pytest.approx(94.6)


def test_bilinear_is_exact_on_pixel_centres_and_linear_ramps():
    img = np.random.default_rng(0).integers(0, 255, (20, 30)).astype(np.uint8)
    yy, xx = np.mgrid[0:20, 0:30]
    assert np.array_equal(bilinear(img, xx, yy), img)
    ramp = np.tile(np.arange(30, dtype=np.float64) * 3, (20, 1))
    assert bilinear(ramp, np.array([4.25, 10.5]), np.array([3.3, 7.0])) == pytest.approx([12.75, 31.5])


def test_bilinear_refuses_points_outside_image():
    with pytest.raises(ValueError):
        bilinear(np.zeros((10, 10)), np.array([9.5]), np.array([2.0]))


def test_angle_zero_on_pixel_grid_equals_crop():
    img = make_edge(150.3)
    rot = RotatedRectROI(149.5, 119.5, 100, 100, 0)  # lưới từ 100..199, 70..169: đúng tâm pixel
    assert np.array_equal(rot.sample(img), img[70:170, 100:200].astype(np.float64))


# --- Caliper với ROI xoay ---

def test_rotated_angle_zero_matches_rect_roi():
    img = make_edge(150.3)
    a = CaliperTool().run(img, RectROI(100, 70, 100, 100))["edges"][0]
    b = CaliperTool().run(img, RotatedRectROI(149.5, 119.5, 100, 100, 0))["edges"][0]
    assert b["pos"] + 149.5 == pytest.approx(a["pos"], abs=1e-9)  # pos xoay = tính từ tâm ROI
    assert (b["x"], b["y"]) == pytest.approx((a["x"], a["y"]), abs=1e-9)


def test_sample_slanted_image_matches_ground_truth():
    img = cv2.imread(str(IMG_DIR / "edge_slanted.png"), cv2.IMREAD_GRAYSCALE)
    gt = json.loads((IMG_DIR / "ground_truth.json").read_text(encoding="utf-8"))["edge_slanted"]
    t = np.deg2rad(gt["angle_deg"])
    for row in (80, 120, 160):   # cạnh đi qua (160 + (row − 120)·tan 5°, row)
        x_true = gt["edge_x_at_center_row"] + (row - gt["center_row"]) * np.tan(t)
        r = CaliperTool().run(img, RotatedRectROI(x_true, row, 80, 60, gt["roi_angle_deg"]))
        e = r["edges"][0]
        assert e["polarity"] == "dark_to_light"
        assert e["pos"] == pytest.approx(0, abs=TOL)
        assert (e["x"], e["y"]) == pytest.approx((x_true, row), abs=TOL)


@pytest.mark.parametrize("angle", [5, -5, 30, 45, 90, 135, 200])
def test_accuracy_at_many_angles(angle):
    img = make_slanted_edge(angle, offset=0.3)
    e = CaliperTool().run(img, RotatedRectROI(*C, 100, 80, angle))["edges"][0]
    assert e["pos"] == pytest.approx(0.3, abs=TOL)
    n = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    assert (np.array([e["x"], e["y"]]) - C) @ n == pytest.approx(0.3, abs=TOL)  # điểm nằm trên cạnh


@pytest.mark.parametrize("offset", np.round(np.arange(-0.5, 0.51, 0.1), 1))
def test_subpixel_sweep_slanted_5deg(offset):
    e = CaliperTool().run(make_slanted_edge(5, offset=offset), RotatedRectROI(*C, 100, 80, 5))["edges"][0]
    assert e["pos"] == pytest.approx(offset, abs=TOL)


def test_direction_y_scans_along_v():
    img = make_slanted_edge(5, offset=0.3)
    e = CaliperTool(direction="y").run(img, RotatedRectROI(*C, 80, 100, 5 - 90))["edges"][0]
    assert e["pos"] == pytest.approx(0.3, abs=TOL)


def test_slanted_bar_width_needs_rotated_roi():
    """Thanh rộng 80.3 nghiêng 5°: ROI xoay đo đúng, ROI thẳng trục sai ~w/cos5° − w = 0.31 px."""
    img = make_slanted_bars([(-40.15, 40.15)], 5)
    rot = CaliperTool(mode="pair").run(img, RotatedRectROI(*C, 160, 30, 5))
    assert rot["width"] == pytest.approx(80.3, abs=TOL_WIDTH)
    straight = CaliperTool(mode="pair").run(img, RotatedRectROI(*C, 160, 30, 0))
    assert straight["width"] - 80.3 > 0.25


def test_rotated_roi_outside_image_fails_cleanly():
    r = CaliperTool().run(make_edge(150.3), RotatedRectROI(300, 120, 100, 50, 20))
    assert not r.success and "ngoài" in r.message


def test_overlay_drawn_for_rotated_roi():
    r = CaliperTool(mode="pair").run(make_slanted_bars([(-40.15, 40.15)], 30), RotatedRectROI(*C, 160, 30, 30))
    assert r.overlay.shape == (240, 320, 3) and r["width"] == pytest.approx(80.3, abs=TOL_WIDTH)
