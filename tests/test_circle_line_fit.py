"""Buổi 5: hàm fit (TLS, Kåsa, Gauss-Newton, RANSAC), AnnulusROI, LineFinderTool, CircleFinderTool."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.synthetic import make_edge, make_slanted_edge
from vision_toolkit.core import AnnulusROI, RectROI, RotatedRectROI
from vision_toolkit.tools import CircleFinderTool, LineFinderTool
from vision_toolkit.tools.circle_line_fit import (
    circle_residuals, fit_circle, fit_circle_geometric, fit_circle_kasa, fit_line_tls, line_angle_diff,
    line_residuals, normalize_line_angle, ransac,
)

SAMPLES = Path(__file__).resolve().parents[1] / "samples" / "images"
GT = json.loads((SAMPLES / "ground_truth.json").read_text(encoding="utf-8"))


def load(name):
    return cv2.imread(str(SAMPLES / f"{name}.png"), cv2.IMREAD_GRAYSCALE)


def line_points(angle_deg, n=20, point=(100.0, 80.0), length=150.0, noise=0.0, seed=0):
    t = np.linspace(-length / 2, length / 2, n)
    a = np.deg2rad(angle_deg)
    p = np.array(point) + t[:, None] * np.array([np.cos(a), np.sin(a)])
    n_ = np.array([-np.sin(a), np.cos(a)])
    return p + np.random.default_rng(seed).normal(0, noise, n)[:, None] * n_ if noise else p


def circle_points(cx, cy, r, n=24, start=0.0, span=360.0, noise=0.0, seed=0):
    t = np.deg2rad(start + span * (np.arange(n) + 0.5) / n)
    rr = r + (np.random.default_rng(seed).normal(0, noise, n) if noise else 0)
    return np.column_stack([cx + rr * np.cos(t), cy + rr * np.sin(t)])


def x_at_y(r, y):
    """Tọa độ x của đường fit tại hàng y (đường gần thẳng đứng)."""
    (px, py), (dx, dy) = r["point"], r["direction"]
    return px + (y - py) * dx / dy


# --- góc đường thẳng ---

@pytest.mark.parametrize("a, want", [(0, 0), (90, 90), (-90, 90), (95, -85), (-95, 85), (180, 0), (270, 90),
                                     (45.5, 45.5), (-179, 1)])
def test_normalize_line_angle(a, want):
    assert normalize_line_angle(a) == pytest.approx(want)


def test_line_angle_diff_wraps_at_180():
    assert line_angle_diff(89.99, -89.99) == pytest.approx(0.02)
    assert line_angle_diff(10, 190) == pytest.approx(0)
    assert line_angle_diff(0, 90) == pytest.approx(90)


# --- TLS ---

@pytest.mark.parametrize("angle", [0, 5, 45, 85, 90, -30])
def test_tls_exact_at_any_angle(angle):
    m = fit_line_tls(line_points(angle))
    assert line_angle_diff(m.angle_deg, angle) < 1e-9
    assert np.allclose(m.point, (100, 80))
    assert m.rms < 1e-9
    assert -90 < m.angle_deg <= 90


def test_tls_beats_ols_on_vertical_line():
    """Vì sao không dùng np.polyfit (y = ax + b): với đường đứng, nhiễu theo x đi thẳng vào hệ số góc."""
    p = line_points(90, n=16, noise=0.3, seed=3)
    tls_err = line_angle_diff(fit_line_tls(p).angle_deg, 90)
    a, _ = np.polyfit(p[:, 0], p[:, 1], 1)
    ols_err = line_angle_diff(np.degrees(np.arctan(a)), 90)
    assert tls_err < 0.2 and ols_err > 5 * tls_err


def test_tls_residuals_are_signed_perpendicular_distance():
    m = fit_line_tls([(0, 0), (10, 0)])
    assert line_residuals(m, [(5, 2), (5, -3)]) == pytest.approx([2, -3])


def test_tls_degenerate_raises():
    with pytest.raises(ValueError):
        fit_line_tls([(1, 1), (1, 1), (1, 1)])
    with pytest.raises(ValueError):
        fit_line_tls([(1, 1)])


# --- tròn ---

def test_kasa_and_geometric_exact_without_noise():
    p = circle_points(160.25, 120.75, 70.5)
    for m in (fit_circle_kasa(p), fit_circle(p)):
        assert (m.cx, m.cy, m.r) == pytest.approx((160.25, 120.75, 70.5), abs=1e-9)


def test_geometric_converges_from_5px_off():
    p = circle_points(160.25, 120.75, 70.5, noise=0.1, seed=1)
    init = fit_circle_kasa(p)
    init.cx += 5
    init.cy -= 5
    init.r += 5
    m = fit_circle_geometric(p, init)
    assert (m.cx, m.cy, m.r) == pytest.approx((160.25, 120.75, 70.5), abs=0.05)


def test_geometric_less_biased_than_kasa_on_short_arc():
    """Cung 90°, nhiễu lớn: Kåsa kéo r nhỏ đi (sai số đại số ≈ 2r·(d − r)), hình học thì không. Trung bình 200 lần."""
    dk, dg = [], []
    for s in range(200):
        p = circle_points(0, 0, 70.5, n=15, span=90, noise=0.5, seed=s)
        dk.append(fit_circle_kasa(p).r - 70.5)
        dg.append(fit_circle(p).r - 70.5)
    assert np.mean(dk) < -0.1 and abs(np.mean(dg)) < abs(np.mean(dk)) / 2


def test_circle_degenerate_raises():
    with pytest.raises(ValueError):
        fit_circle_kasa([(0, 0), (1, 1), (2, 2), (3, 3)])     # thẳng hàng
    with pytest.raises(ValueError):
        fit_circle_kasa([(0, 0), (1, 1)])


# --- RANSAC ---

def _with_outliers(p, idx, shift):
    p = p.copy()
    p[idx] += shift
    return p


def test_ransac_circle_finds_inliers_with_20pct_outliers():
    p = circle_points(160.25, 120.75, 70.5, n=25, noise=0.05, seed=2)
    bad = [1, 6, 11, 16, 21]                                   # 20 %
    q = _with_outliers(p, bad, np.array([4.0, -3.0]))
    m, mask = ransac(q, fit_circle_kasa, 3, circle_residuals, 0.5, refit_fn=fit_circle)
    assert set(np.flatnonzero(~mask)) == set(bad)
    assert (m.cx, m.cy, m.r) == pytest.approx((160.25, 120.75, 70.5), abs=0.05)
    lsq = fit_circle(q)
    assert np.hypot(lsq.cx - 160.25, lsq.cy - 120.75) > 0.3   # LSQ thường bị kéo lệch


def test_ransac_line_and_repeatable():
    p = line_points(5, n=20, noise=0.05, seed=4)
    q = _with_outliers(p, [3, 9, 15], np.array([0.0, 6.0]))
    r1 = ransac(q, fit_line_tls, 2, line_residuals, 0.5, seed=0)
    r2 = ransac(q, fit_line_tls, 2, line_residuals, 0.5, seed=0)
    assert set(np.flatnonzero(~r1[1])) == {3, 9, 15}
    assert r1[0].angle_deg == r2[0].angle_deg and np.array_equal(r1[0].point, r2[0].point)  # tới từng bit


def test_ransac_without_outliers_equals_lsq():
    p = circle_points(50, 60, 30, noise=0.05, seed=5)
    m, mask = ransac(p, fit_circle_kasa, 3, circle_residuals, 0.5, refit_fn=fit_circle)
    ref = fit_circle(p)
    assert mask.all() and (m.cx, m.cy, m.r) == pytest.approx((ref.cx, ref.cy, ref.r), abs=1e-12)


# --- AnnulusROI ---

def test_annulus_roi_mask_and_validation():
    roi = AnnulusROI(50, 50, 10, 20, start_deg=0, span_deg=90)
    m = roi.mask((100, 100))
    assert m[50, 65] and m[65, 50]              # hướng 3 giờ và 6 giờ (y hướng xuống)
    assert not m[50, 35] and not m[35, 50]      # 9 giờ, 12 giờ: ngoài cung
    assert not m[50, 55] and not m[50, 75]      # trong r_inner, ngoài r_outer
    assert AnnulusROI(50, 50, 10, 20).mask((100, 100))[35, 50]
    with pytest.raises(ValueError):
        AnnulusROI(0, 0, 20, 10)
    with pytest.raises(ValueError):
        AnnulusROI(0, 0, 10, 20, span_deg=0)


# --- LineFinder trên ảnh ---

def test_linefinder_edge_vertical():
    gt = GT["edge_vertical"]
    r = LineFinderTool().run(load("edge_vertical"), RotatedRectROI(150, 120, 60, 200, 0))
    assert r.success and r["n_used"] == 10
    assert x_at_y(r, 120) == pytest.approx(gt["edge_x"], abs=0.05)
    assert line_angle_diff(r["angle_deg"], 90) < 0.05       # đường đứng: 90°, có thể báo −89.99°


def test_linefinder_edge_slanted():
    gt = GT["edge_slanted"]
    r = LineFinderTool().run(load("edge_slanted"), RotatedRectROI(160, 120, 60, 200, gt["roi_angle_deg"]))
    assert r.success
    assert x_at_y(r, gt["center_row"]) == pytest.approx(gt["edge_x_at_center_row"], abs=0.05)
    # Cạnh nghiêng 5° so với phương đứng, đi xuống lệch phải → hướng (sin 5°, cos 5°) → 85° so với trục +x
    assert r["angle_deg"] == pytest.approx(90 - gt["angle_deg"], abs=0.05)


def test_linefinder_roi_reversed_gives_same_line():
    """Vẽ ROI ngược chiều (xoay 180°) phải ra đúng cùng đường, cùng góc."""
    img = load("edge_slanted")
    a = LineFinderTool().run(img, RotatedRectROI(160, 120, 60, 200, -5))
    b = LineFinderTool().run(img, RotatedRectROI(160, 120, 60, 200, 175))
    assert b["angle_deg"] == pytest.approx(a["angle_deg"], abs=1e-9)
    assert x_at_y(b, 120) == pytest.approx(x_at_y(a, 120), abs=1e-9)


def test_linefinder_rect_roi_matches_rotated():
    img = load("edge_vertical")
    r = LineFinderTool().run(img, RectROI(120, 20, 60, 200))
    assert r.success and x_at_y(r, 120) == pytest.approx(150.3, abs=0.05)


@pytest.mark.parametrize("angle", [0, 5, 30, -60])
def test_linefinder_synthetic_any_angle(angle):
    img = make_slanted_edge(angle, offset=0.3, center=(160, 120))
    r = LineFinderTool(n_calipers=12).run(img, RotatedRectROI(160, 120, 40, 160, angle))
    want = normalize_line_angle(angle + 90)
    assert line_angle_diff(r["angle_deg"], want) < 0.05
    # khoảng cách có dấu từ (160, 120) tới đường = −0.3 theo pháp tuyến quét
    n = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    assert np.dot(np.array(r["point"]) - (160, 120), n) == pytest.approx(0.3, abs=0.05)


def test_linefinder_rejects_bad_caliper():
    """Một vết bụi tối cắt ngang 1 caliper: RANSAC loại đúng điểm đó, kết quả vẫn đúng."""
    img = make_edge(150.3).copy()
    img[116:125, 140:156] = 40         # vết tối đè lên cạnh ở caliper giữa (hàng 118–122) → cạnh lùi sang ~155.5
    r = LineFinderTool(n_calipers=11).run(img, RotatedRectROI(150, 120, 60, 210, 0))
    out = [k for k, p in enumerate(r["points"]) if p and not p["inlier"]]
    assert out == [5]
    assert x_at_y(r, 120) == pytest.approx(150.3, abs=0.05)
    r0 = LineFinderTool(n_calipers=11, outliers="none").run(img, RotatedRectROI(150, 120, 60, 210, 0))
    assert abs(x_at_y(r0, 120) - 150.3) > 0.3          # 1 điểm lệch 5 px trên 11 kéo LSQ lệch ~0.5 px


def test_linefinder_too_few_points_fails_cleanly():
    img = np.full((240, 320), 100, np.uint8)       # ảnh phẳng, không có cạnh nào
    r = LineFinderTool().run(img, RotatedRectROI(150, 120, 60, 200, 0))
    assert r.success is False and "điểm" in r.message
    assert r["points"] == [None] * 10


def test_linefinder_bad_params_raise():
    with pytest.raises(ValueError):
        LineFinderTool(n_calipers=1)
    with pytest.raises(ValueError):
        LineFinderTool(edge_pick="last")
    with pytest.raises(ValueError):
        LineFinderTool(filter_sigma=-1)


# --- CircleFinder trên ảnh ---

ANNULUS = AnnulusROI(160, 120, 55, 90)


def test_circlefinder_clean_circle():
    gt = GT["circle"]
    r = CircleFinderTool().run(load("circle"), ANNULUS)
    assert r.success and r["n_used"] == 24
    assert (r["cx"], r["cy"], r["r"]) == pytest.approx((gt["cx"], gt["cy"], gt["r"]), abs=0.05)
    assert r["arc_deg"] == pytest.approx(345, abs=1)


def test_circlefinder_defect_ransac_vs_lsq():
    gt = GT["circle_defect"]
    img = load("circle_defect")
    r = CircleFinderTool().run(img, ANNULUS)
    assert (r["cx"], r["cy"], r["r"]) == pytest.approx((gt["cx"], gt["cy"], gt["r"]), abs=0.05)
    out = [k for k, p in enumerate(r["points"]) if p and not p["inlier"]]
    assert out == [int(d["angle_deg"] // 15) for d in gt["defects"]]      # đúng 3 caliper nằm trên lỗi
    lsq = CircleFinderTool(outliers="none").run(img, ANNULUS)
    assert np.hypot(lsq["cx"] - gt["cx"], lsq["cy"] - gt["cy"]) > 0.3


def test_circlefinder_inward_and_first_edge():
    """Hai vòng đồng tâm (vòng đệm): quét vào + 'first' bắt vòng ngoài, quét ra + 'first' bắt vòng trong."""
    yy, xx = np.mgrid[:240, :320]
    d = np.hypot(xx - 160.0, yy - 120.0)
    img = np.where((d > 40) & (d < 80), 200, 40).astype(np.float64)
    img = cv2.GaussianBlur(img, (0, 0), 1.0).astype(np.uint8)
    roi = AnnulusROI(160, 120, 30, 95)
    r_in = CircleFinderTool(scan="inward", edge_pick="first").run(img, roi)
    r_out = CircleFinderTool(scan="outward", edge_pick="first").run(img, roi)
    assert r_in["r"] == pytest.approx(80, abs=0.6) and r_out["r"] == pytest.approx(40, abs=0.6)


def test_circlefinder_arc_only():
    r = CircleFinderTool(n_calipers=12).run(load("circle"), AnnulusROI(160, 120, 55, 90, start_deg=-45,
                                                                        span_deg=90))
    assert r.success and r["arc_deg"] < 90
    assert r["r"] == pytest.approx(70.5, abs=0.3)          # cung ngắn: r kém tin cậy hơn


def test_circlefinder_needs_annulus():
    r = CircleFinderTool().run(load("circle"), RectROI(0, 0, 100, 100))
    assert r.success is False and "AnnulusROI" in r.message


def test_finder_graphics_mark_outliers():
    r = CircleFinderTool().run(load("circle_defect"), ANNULUS)
    kinds = [g.kind for g in r.graphics]
    assert "xmark" in kinds and "cross" in kinds and r.overlay.shape == (240, 320, 3)
