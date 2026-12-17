"""Test buổi 8: PatternMatch chịu xoay (mẫu xoay có mặt nạ) + kim tự tháp ảnh (pyramid) thô → tinh."""
import cv2
import numpy as np
import pytest

from tests.synthetic import rotate_about, to_uint8
from vision_toolkit.core import RectROI
from vision_toolkit.io.image_source import load_gray
from vision_toolkit.tools import PatternMatchTool
from vision_toolkit.tools.pattern_match import (angle_step_for, auto_levels, build_pyramid, canvas_for, ncc_at,
                                                ncc_map, pyr_down, rotate_template, sweep_angles,
                                                train_template)

CAM = load_gray("samples/public/camera.png")
TPL_ROI = RectROI(240, 100, 80, 64)
C0 = (240 + 39.5, 100 + 31.5)          # tâm mẫu lúc train, tọa độ ảnh


@pytest.fixture(scope="module")
def tpl():
    return train_template(CAM, TPL_ROI)


# --- pyramid ---

def test_pyr_down_equals_opencv_and_halves_size():
    img = CAM[:101, :77].astype(np.float64)                   # cỡ lẻ: (H + 1) // 2
    ours = pyr_down(img)
    ref = cv2.pyrDown(img)
    assert ours.shape == ref.shape == (51, 39)
    assert np.abs(ours - ref).max() < 1e-9
    pyr = build_pyramid(CAM, 4)
    assert [p.shape for p in pyr] == [(512, 512), (256, 256), (128, 128), (64, 64)]


def test_pyramid_coordinates_halve():
    """Quy ước x_cũ = 2·x_mới: một chấm Gauss ở (41, 30) xuống cấp 1 phải nằm ở (20.5, 15)."""
    yy, xx = np.mgrid[0:64, 0:96].astype(np.float64)
    blob = 200 * np.exp(-((xx - 41) ** 2 + (yy - 30) ** 2) / (2 * 4.0 ** 2))
    small = pyr_down(blob)
    ys, xs = np.mgrid[0:small.shape[0], 0:small.shape[1]]
    w = small / small.sum()
    assert (float((w * xs).sum()), float((w * ys).sum())) == pytest.approx((20.5, 15.0), abs=0.01)


def test_auto_levels_and_angle_step():
    assert auto_levels((64, 80)) == 3                         # 64 → 32 → 16 (≥ 12), 8 thì quá nhỏ
    assert auto_levels((20, 20)) == 1                         # mẫu nhỏ: không dùng pyramid
    assert auto_levels((64, 80), region_shape=(70, 90)) == 1  # vùng tìm chỉ nhỉnh hơn mẫu
    s0, s1 = angle_step_for((64, 80), 0), angle_step_for((64, 80), 1)
    assert s1 == pytest.approx(2 * s0)                        # mẫu nhỏ đi 2 lần ⇒ bước góc lớn gấp 2
    r = 0.5 * np.hypot(79, 63)
    assert np.deg2rad(s0) * r == pytest.approx(1.0)           # góc xa nhất dịch đúng 1 px mỗi bước


def test_sweep_angles():
    a = sweep_angles(-180, 180, 7.0)
    assert len(a) == 52 and a[0] == -180 and a[-1] < 180      # đủ vòng: không lặp −180 và 180
    assert np.diff(a).max() <= 7.0
    b = sweep_angles(-20, 20, 7.0)
    assert b[0] == -20 and b[-1] == 20 and np.diff(b).max() <= 7.0
    assert list(sweep_angles(5, 5, 1.0)) == [5.0]


# --- mẫu xoay + mặt nạ ---

def test_rotate_template_zero_and_ninety(tpl):
    t, m = rotate_template(tpl, 0.0)
    assert t.shape == tpl.shape and m.all() and np.array_equal(t, tpl.astype(np.float64))
    sq = tpl[:, 8:72]                                         # 64×64: xoay 90° đúng là quay mảng
    t90, m90 = rotate_template(sq, 90.0)
    assert t90.shape == (64, 64) and m90.all()
    # 90° thuận kim đồng hồ trên màn hình = np.rot90 với k = −1
    assert np.abs(t90 - np.rot90(sq, k=-1)).max() < 1e-6


def test_rotate_template_mask_area_and_canvas(tpl):
    h, w = tpl.shape
    c = ((w - 1) / 2, (h - 1) / 2)
    assert canvas_for(tpl.shape, c, [0.0]) == (w, h, c[0], c[1])
    W, H, cx, cy = canvas_for(tpl.shape, c, sweep_angles(-180, 180, 5))
    assert W >= np.hypot(w - 1, h - 1) and H >= np.hypot(w - 1, h - 1)
    assert (cx - c[0]) == int(cx - c[0])                      # chỉ dời nguyên pixel: giữ lưới mẫu
    t, m = rotate_template(tpl, 30.0)
    # mặt nạ phủ ≈ diện tích vùng tâm-pixel (w−1)(h−1) của mẫu; không có pixel ngoài mặt nạ
    assert m.sum() == pytest.approx((w - 1) * (h - 1), rel=0.03)
    assert np.all(t[~m] == 0)


def test_masked_ncc_matches_definition(tpl):
    t, m = rotate_template(tpl, 25.0)
    S = ncc_map(CAM, t, m)
    rng = np.random.default_rng(0)
    for v, u in zip(rng.integers(0, S.shape[0], 10), rng.integers(0, S.shape[1], 10)):
        a = CAM[v:v + t.shape[0], u:u + t.shape[1]].astype(np.float64)[m]
        b = t[m]
        a, b = a - a.mean(), b - b.mean()
        assert S[v, u] == pytest.approx((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()), abs=1e-9)
    # mặt nạ toàn True ⇒ giống hệt NCC thường
    S0 = ncc_map(CAM, tpl, np.ones(tpl.shape, bool))
    assert np.abs(S0 - ncc_map(CAM, tpl)).max() == 0.0
    assert S0[100, 240] == pytest.approx(ncc_at(CAM, tpl, 240, 100))


# --- Tool ---

@pytest.mark.parametrize("angle, shift", [(0.0, (0.3, -0.4)), (7.3, (12.6, 7.2)), (-33.8, (-5.5, 3.25)),
                                          (90.0, (2.0, 1.0)), (151.6, (-8.2, -6.7)), (-171.1, (0.5, 0.5))])
def test_finds_rotation_and_position(tpl, angle, shift):
    """Ảnh thật xoay + dịch biết trước, nhiễu σ 2: góc sai < 0.1°, vị trí sai < 0.1 px (đo được ≤ 0.04° / 0.03 px)."""
    img = to_uint8(rotate_about(CAM, angle, C0, shift), noise=2.0, seed=1)
    r = PatternMatchTool(tpl, angle_min=-180, angle_max=180).run(img)
    assert r.success and r.passed and r["count"] == 1
    m = r["matches"][0]
    assert (m["angle"] - angle + 180) % 360 - 180 == pytest.approx(0, abs=0.1)
    assert m["x"] == pytest.approx(C0[0] + shift[0], abs=0.1)
    assert m["y"] == pytest.approx(C0[1] + shift[1], abs=0.1)
    assert m["score"] > 0.99 and r["levels"] == 3


def test_pyramid_same_answer_fewer_angles(tpl):
    img = to_uint8(rotate_about(CAM, 21.4, C0, (3.3, -2.6)), noise=2.0, seed=2)
    roi = RectROI(150, 20, 260, 230)
    fast = PatternMatchTool(tpl, angle_min=-45, angle_max=45).run(img, roi)
    slow = PatternMatchTool(tpl, angle_min=-45, angle_max=45, levels=1).run(img, roi)
    a, b = fast["matches"][0], slow["matches"][0]
    assert (a["x"], a["y"], a["angle"]) == pytest.approx((b["x"], b["y"], b["angle"]), abs=0.02)
    assert fast["n_angles_top"] * 3 < slow["n_angles_top"]   # cấp đỉnh: ít góc hơn (và ít pixel hơn 16×)


def test_multiple_rotated_instances():
    rng = np.random.default_rng(5)
    img = rng.normal(110, 5, (360, 480))
    patch = CAM[90:150, 230:290].astype(np.float64)           # 60×60
    t = patch.copy()
    truth = [((100.0, 90.0), 0.0), ((330.0, 110.0), 63.0), ((220.0, 260.0), -120.0)]
    for (cx, cy), ang in truth:
        p, m = rotate_template(patch, ang, canvas=(480, 360, cx, cy))
        img = np.where(m, p, img)
    img = to_uint8(img, noise=2.0, seed=1)
    # min_score 0.9: với 0.7 có thêm 2 kết quả giả điểm ~0.83 ở góc của miếng dán (cạnh sáng/tối mạnh
    # trên nền nhiễu giống một phần mẫu). Bài học: ngưỡng phải chọn theo ảnh thật, không phải số "hay dùng".
    r = PatternMatchTool(to_uint8(t), angle_min=-180, angle_max=180, max_results=5, min_score=0.9,
                         expected_count=3).run(img)
    assert r.passed and r["count"] == 3
    got = sorted((round(m["x"]), round(m["y"]), round(m["angle"])) for m in r["matches"])
    assert got == sorted((round(x), round(y), round(a)) for (x, y), a in truth)


def test_angle_range_is_respected(tpl):
    img = to_uint8(rotate_about(CAM, 37.3, C0, (5.4, -3.2)), noise=2.0, seed=1)
    r = PatternMatchTool(tpl, angle_min=-20, angle_max=20).run(img)
    assert all(-20 <= m["angle"] <= 20 for m in r["matches"])   # không "trôi" ra ngoài khoảng đã đặt
    r = PatternMatchTool(tpl, angle_min=30, angle_max=40).run(img)
    assert r["matches"][0]["angle"] == pytest.approx(37.3, abs=0.1)
    r = PatternMatchTool(tpl, angle_min=170, angle_max=200).run(img)      # khoảng sai hoàn toàn
    assert r.success and r["count"] == 0 and "Không thấy mẫu" in r.message


def test_corners_and_graphics_follow_angle(tpl):
    img = to_uint8(rotate_about(CAM, 30.0, C0), noise=1.0, seed=0)
    m = PatternMatchTool(tpl, angle_min=-180, angle_max=180).run(img)["matches"][0]
    c = np.array(m["corners"])
    assert np.hypot(*(c[1] - c[0])) == pytest.approx(80, abs=1e-9)        # cạnh trên dài = width
    edge_angle = np.degrees(np.arctan2(*(c[1] - c[0])[::-1]))
    assert edge_angle == pytest.approx(m["angle"], abs=1e-9)
    assert c.mean(axis=0) == pytest.approx((m["x"], m["y"]))


def test_rotated_template_larger_than_roi_and_bad_params(tpl):
    r = PatternMatchTool(tpl, angle_min=-180, angle_max=180).run(CAM, RectROI(220, 90, 90, 80))
    assert not r.success and "vẽ ROI tìm rộng hơn" in r.message           # mẫu xoay cần khung ~102 px
    with pytest.raises(ValueError, match="angle_max"):
        PatternMatchTool(tpl, angle_min=10, angle_max=-10)
    with pytest.raises(ValueError, match="levels"):
        PatternMatchTool(tpl, levels=0)
    with pytest.raises(ValueError, match="smooth_sigma"):
        PatternMatchTool(tpl, smooth_sigma=-1)
