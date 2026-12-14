"""Test hình học sửa ROI của viewer (thuần Python, không cần Qt)."""
import math

import pytest

from vision_toolkit.core import RectROI, RotatedRectROI
from vision_toolkit.gui import roi_edit as re_
from vision_toolkit.gui.roi_edit import RECT, ROTATED, RoiShape


def test_rect_drag_snaps_to_pixel_boundaries():
    s = re_.from_drag(RECT, (10.2, 20.9), (39.7, 5.1))       # kéo ngược chiều cũng được
    # Biên nằm ở x.5; lấy trọn pixel chứa mỗi góc: cột 10..40 (10.2 thuộc pixel 10), hàng 5..21
    assert (s.cx - s.width / 2, s.cx + s.width / 2) == (9.5, 40.5)
    assert (s.cy - s.height / 2, s.cy + s.height / 2) == (4.5, 21.5)
    assert s.to_roi() == RectROI(10, 5, 31, 17)


@pytest.mark.parametrize("roi", [RectROI(80, 20, 160, 200), RectROI(0, 0, 1, 1)])
def test_rect_round_trip(roi):
    assert RoiShape.from_roi(roi).to_roi() == roi


def test_rotated_drag_defines_scan_axis():
    s = re_.from_drag(ROTATED, (100, 100), (100, 160), rotated_height=20)   # kéo thẳng xuống
    assert s.angle == pytest.approx(90)
    assert (s.cx, s.cy, s.width, s.height) == pytest.approx((100, 130, 60, 20))
    roi = s.to_roi()
    assert isinstance(roi, RotatedRectROI)
    assert roi.to_image(-30, 0) == pytest.approx((100, 100))  # đầu trục u = điểm bấm chuột
    assert RoiShape.from_roi(roi) == s


def test_hit_test_handles_and_body():
    s = RoiShape(ROTATED, 100, 100, 60, 20, 0)
    assert re_.hit_test(s, 130, 100, 3, 10) == (1, 0)          # giữa cạnh +u
    assert re_.hit_test(s, 70, 90, 3, 10) == (-1, -1)          # góc trên-trái
    assert re_.hit_test(s, 140, 100, 3, 10) == re_.ROTATE      # cách cạnh +u 10 px
    assert re_.hit_test(s, 110, 105, 3, 10) == re_.MOVE
    assert re_.hit_test(s, 200, 200, 3, 10) is None
    assert re_.ROTATE not in re_.handle_positions(RoiShape(RECT, 100, 100, 60, 20), 10)


@pytest.mark.parametrize("angle", [0, 30, 90, -135])
def test_resize_keeps_opposite_edge_fixed_at_any_angle(angle):
    s = RoiShape(ROTATED, 100, 80, 60, 20, angle)
    fixed_before = s.to_image(-30, 0)                           # giữa cạnh −u
    grab = s.to_image(30, 0)                                    # giữa cạnh +u
    target = s.to_image(45, 7)                                  # kéo ra thêm 15 px theo u, lệch 7 px theo v
    new = re_.drag(s, (1, 0), grab, target)
    assert new.width == pytest.approx(75)
    assert new.height == pytest.approx(20) and new.angle == angle
    assert new.to_image(-new.width / 2, 0) == pytest.approx(fixed_before)


def test_resize_has_minimum_size():
    s = RoiShape(ROTATED, 100, 80, 60, 20, 0)
    new = re_.drag(s, (1, 0), (130, 80), (0, 80))              # kéo cạnh phải vượt qua cạnh trái
    assert new.width == pytest.approx(3)
    assert new.cx - new.width / 2 == pytest.approx(70)          # cạnh trái vẫn đứng yên


def test_rotate_and_move():
    s = RoiShape(ROTATED, 100, 100, 60, 20, 0)
    assert re_.drag(s, re_.ROTATE, (140, 100), (100, 140)).angle == pytest.approx(90)
    moved = re_.drag(s, re_.MOVE, (100, 100), (112.25, 95.5))
    assert (moved.cx, moved.cy) == pytest.approx((112.25, 95.5)) and moved.angle == 0
    r = RoiShape(RECT, 49.5, 49.5, 20, 10)                      # biên x: 39.5..59.5
    rm = re_.drag(r, re_.MOVE, (50, 50), (53.4, 50))            # Rect: dịch theo bước nguyên pixel
    assert rm.cx - rm.width / 2 == 42.5


def test_kind_conversion():
    s = RoiShape(ROTATED, 100.3, 80.6, 40.2, 10.7, 25)
    r = s.as_kind(RECT)
    assert r.angle == 0 and isinstance(r.to_roi(), RectROI)
    assert (r.cx - r.width / 2) % 1 == 0.5
    assert r.as_kind(ROTATED).kind == ROTATED


# --- vành khuyên (buổi 6) ---

from vision_toolkit.core import AnnulusROI                      # noqa: E402
from vision_toolkit.gui.roi_edit import ANNULUS, AnnulusShape   # noqa: E402


def test_annulus_from_drag_center_to_edge():
    s = re_.from_drag(ANNULUS, (160, 120), (160 + 70, 120), rotated_height=30)
    assert s == AnnulusShape(160, 120, 55, 85)
    assert s.to_roi() == AnnulusROI(160, 120, 55, 85)
    assert RoiShape.from_roi(s.to_roi()) == s


def test_annulus_radius_handles():
    s = AnnulusShape(100, 100, 30, 50)
    h = re_.handle_positions(s, 10)
    assert h[re_.R_OUTER] == pytest.approx((50, 100))          # tia giữa cung (180°) của vòng đủ
    assert re_.hit_test(s, 50, 100, 3, 10) == re_.R_OUTER
    assert re_.drag(s, re_.R_OUTER, (50, 100), (40, 100)).r_outer == pytest.approx(60)
    assert re_.drag(s, re_.R_INNER, (70, 100), (90, 100)).r_inner == pytest.approx(10)
    # không cho vòng trong vượt vòng ngoài
    assert re_.drag(s, re_.R_INNER, (70, 100), (10, 100), min_size=3).r_inner == pytest.approx(47)


def test_annulus_end_handle_shrinks_full_ring_without_jump():
    s = AnnulusShape(0, 0, 30, 50)                              # đủ vòng, start = 0
    p0 = re_.handle_positions(s, 10)[re_.ARC_END]
    assert re_.hit_test(s, *p0, 2, 10) == re_.ARC_END
    a = math.radians(-20)                                       # lùi 20° ngược chiều kim đồng hồ
    out = re_.drag(s, re_.ARC_END, p0, (40 * math.cos(a), 40 * math.sin(a)))
    assert out.span == pytest.approx(340)
    a = math.radians(5)                                         # vượt quá 360: giữ 360, không nhảy về 5°
    assert re_.drag(s, re_.ARC_END, p0, (40 * math.cos(a), 40 * math.sin(a))).span == 360


def test_annulus_start_handle_keeps_end_fixed():
    s = AnnulusShape(0, 0, 30, 50, start=0, span=90)            # cung 0° → 90°
    a = math.radians(-30)
    out = re_.drag(s, re_.ARC_START, (40, 0), (40 * math.cos(a), 40 * math.sin(a)))
    assert out.start == pytest.approx(-30) and out.span == pytest.approx(120)
    assert out.start + out.span == pytest.approx(90)


def test_annulus_move_and_contains():
    s = AnnulusShape(100, 100, 30, 50, start=0, span=90)
    assert s.contains(140, 101) and not s.contains(100, 100) and not s.contains(60, 100)
    assert re_.hit_test(s, 135, 125, 2, 10) == re_.MOVE
    m = re_.drag(s, re_.MOVE, (135, 125), (145, 120))
    assert (m.cx, m.cy, m.r_inner, m.span) == (110, 95, 30, 90)


def test_annulus_kind_conversion():
    s = RoiShape(ROTATED, 100, 80, 60, 40, 20)
    a = s.as_kind(ANNULUS)
    assert a == AnnulusShape(100, 80, 10, 20)
    assert a.as_kind(RECT).kind == RECT and a.as_kind(RECT).width == 40
