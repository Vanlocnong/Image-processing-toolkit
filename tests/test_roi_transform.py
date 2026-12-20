"""Buổi 10: giao diện ROI chung (contains/mask, to_dict, transformed), PolygonROI, Transform2D."""
import json

import cv2
import numpy as np
import pytest

from tests.synthetic import make_blobs, rotate_about, to_uint8
from vision_toolkit.core import (ROI, AnnulusROI, CircleROI, PolygonROI, RectROI, RotatedRectROI, Transform2D)
from vision_toolkit.tools import CaliperTool, CircleFinderTool

ROIS = [
    RectROI(20, 30, 40, 25),
    RotatedRectROI(70.3, 60.7, 50, 18, 33),
    CircleROI(60.2, 50.5, 21.3),
    AnnulusROI(80.5, 60.25, 10, 30, start_deg=-40, span_deg=130),
    PolygonROI([(10, 10), (90, 15), (60, 50), (95, 95), (12, 80)]),            # lõm
]
SHAPE = (120, 140)


@pytest.mark.parametrize("roi", ROIS, ids=lambda r: type(r).__name__)
def test_mask_equals_contains_at_pixel_centers(roi):
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    assert np.array_equal(roi.mask(SHAPE), roi.contains(xx, yy))


@pytest.mark.parametrize("roi", ROIS, ids=lambda r: type(r).__name__)
def test_to_dict_round_trip(roi):
    d = json.loads(json.dumps(roi.to_dict()))
    assert d["type"] == type(roi).__name__
    assert ROI.from_dict(d) == roi


def test_from_dict_errors():
    with pytest.raises(ValueError, match="Không biết loại ROI"):
        ROI.from_dict({"type": "StarROI"})
    with pytest.raises(ValueError, match="radiuss"):
        ROI.from_dict({"type": "CircleROI", "cx": 1, "cy": 1, "radiuss": 2})


T = Transform2D(13.4, -7.9, 27.0)


@pytest.mark.parametrize("roi", ROIS, ids=lambda r: type(r).__name__)
def test_transform_then_inverse_gives_back_same_region(roi):
    back = roi.transformed(T).transformed(T.inverse())
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    # So vùng, không so số: RectROI quay về thành RotatedRectROI góc 0 (cùng vùng, khác loại).
    xs, ys = xx + 0.3, yy + 0.2                      # tránh điểm nằm đúng trên biên (sai số làm tròn)
    assert np.array_equal(back.contains(xs, ys), roi.contains(xs, ys))


@pytest.mark.parametrize("roi", ROIS, ids=lambda r: type(r).__name__)
def test_point_inside_stays_inside_after_transform(roi):
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, SHAPE[1], 2000), rng.uniform(0, SHAPE[0], 2000)
    xt, yt = T.apply(x, y)
    assert np.array_equal(roi.contains(x, y), roi.transformed(T).contains(xt, yt))


def test_rect_becomes_rotated_with_same_pixels_at_identity():
    r = RectROI(10, 20, 30, 40)
    rr = r.transformed(Transform2D())
    assert isinstance(rr, RotatedRectROI) and (rr.cx, rr.cy) == (24.5, 39.5) == r.center
    assert np.array_equal(rr.mask(SHAPE), r.mask(SHAPE))


def test_annulus_arc_rotates_with_transform():
    a = AnnulusROI(0, 0, 5, 10, start_deg=10, span_deg=40).transformed(Transform2D(3, 4, 90, 2))
    assert (a.cx, a.cy, a.r_inner, a.r_outer, a.start_deg, a.span_deg) == pytest.approx((3, 4, 10, 20, 100, 40))


# --- PolygonROI ----------------------------------------------------------------------------------

def test_polygon_concave_contains_and_area():
    L = PolygonROI([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)])     # chữ L, diện tích 64
    assert L.area == pytest.approx(64)
    assert L.contains(2, 8) and L.contains(8, 2) and not L.contains(8, 8)    # (8, 8) là chỗ lõm
    m = L.mask((20, 20))
    assert m.sum() == pytest.approx(64, abs=12)                           # pixel đếm ≈ diện tích


def test_polygon_matches_opencv_point_polygon_test():
    poly = ROIS[-1]
    cnt = np.array(poly.points, np.float32).reshape(-1, 1, 2)
    rng = np.random.default_rng(0)
    for x, y in rng.uniform(0, 100, (500, 2)):
        d = cv2.pointPolygonTest(cnt, (float(x), float(y)), True)
        if abs(d) > 1e-6:
            assert bool(poly.contains(x, y)) == (d > 0)


def test_polygon_validation():
    with pytest.raises(ValueError, match="3 đỉnh"):
        PolygonROI([(0, 0), (1, 1)])
    with pytest.raises(ValueError, match="diện tích"):
        PolygonROI([(0, 0), (1, 1), (2, 2)])


# --- Transform2D ---------------------------------------------------------------------------------

def test_inverse_and_compose():
    A, B = Transform2D(5, -3, 40, 1.5), Transform2D(-2, 7, -15)
    x, y = np.array([1.0, 30.0, -4.0]), np.array([2.0, -8.0, 11.0])
    assert np.allclose((A @ A.inverse()).matrix, Transform2D().matrix)
    assert np.allclose(A.inverse().apply(*A.apply(x, y)), (x, y))
    assert np.allclose((A @ B).apply(x, y), A.apply(*B.apply(x, y)))      # B trước rồi A
    assert not np.allclose((A @ B).apply(x, y), (B @ A).apply(x, y))      # thứ tự quan trọng


def test_inverse_is_not_just_negating():
    t = Transform2D(10, 0, 90)
    naive = Transform2D(-10, 0, -90)
    assert np.allclose(t.inverse().apply(*t.apply(3, 4)), (3, 4))
    assert not np.allclose(naive.apply(*t.apply(3, 4)), (3, 4))


def test_rotation_about_keeps_center_and_matches_synthetic_helper():
    T = Transform2D.rotation_about(100, 80, 30)
    assert np.allclose(T.apply(100, 80), (100, 80))
    shifted = Transform2D(4.5, -2.25) @ T
    a = np.deg2rad(30)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.array([100.0, 80.0])
    assert np.allclose(shifted.matrix, np.hstack([R, (c + [4.5, -2.25] - R @ c)[:, None]]))   # = rotate_about


def test_scale_must_be_positive():
    with pytest.raises(ValueError):
        Transform2D(scale=-1)


# --- ROI đi theo vật: nền móng của Fixture --------------------------------------------------------

def test_measurement_follows_object_when_roi_is_transformed():
    """Vật dời + xoay ⇒ biến đổi ROI bằng ĐÚNG phép đó ⇒ đo được cùng một chỗ trên vật."""
    img = make_blobs([{"kind": "disc", "cx": 120.3, "cy": 110.6, "r": 40}], width=320, height=240,
                     noise=0).astype(np.float64)
    roi = AnnulusROI(120, 110, 30, 50)
    T = Transform2D(25.0, -12.0) @ Transform2D.rotation_about(160, 120, 35)
    moved = to_uint8(rotate_about(img, 35, (160, 120), (25.0, -12.0)), noise=2, seed=3)
    before = CircleFinderTool().run(to_uint8(img, noise=2, seed=3), roi)
    after = CircleFinderTool().run(moved, roi.transformed(T))
    assert before.success and after.success
    ex, ey = T.apply(before["cx"], before["cy"])
    assert (after["cx"], after["cy"]) == pytest.approx((float(ex), float(ey)), abs=0.05)
    assert after["r"] == pytest.approx(before["r"], abs=0.05)


def test_caliper_width_invariant_under_transform():
    from tests.synthetic import make_slanted_bars
    img = make_slanted_bars([(-10, 30)], angle_deg=0, noise=0).astype(np.float64)
    roi = RotatedRectROI(170, 120, 90, 30, 0)
    T = Transform2D(-8.0, 6.0) @ Transform2D.rotation_about(160, 120, -50)
    moved = to_uint8(rotate_about(img, -50, (160, 120), (-8.0, 6.0)))
    w0 = CaliperTool(mode="pair").run(to_uint8(img), roi)["width"]
    w1 = CaliperTool(mode="pair").run(moved, roi.transformed(T))["width"]
    assert w0 == pytest.approx(40, abs=0.05) and w1 == pytest.approx(w0, abs=0.05)
