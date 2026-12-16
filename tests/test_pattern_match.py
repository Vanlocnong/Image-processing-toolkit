"""Test PatternMatchTool (buổi 7): NCC đúng định nghĩa, bất biến độ sáng, đỉnh subpixel, nhiều kết quả."""
import cv2
import numpy as np
import pytest

from tests.synthetic import fourier_shift, to_uint8
from vision_toolkit.core import RectROI
from vision_toolkit.io.image_source import load_gray
from vision_toolkit.tools import PatternMatchTool
from vision_toolkit.tools.pattern_match import (box_sums, find_peaks, ncc_at, ncc_map, subpixel_peak,
                                                train_template)

CAM = load_gray("samples/public/camera.png")
TPL_ROI = RectROI(240, 100, 80, 64)
SEARCH = RectROI(180, 50, 200, 170)


@pytest.fixture(scope="module")
def tpl():
    return train_template(CAM, TPL_ROI)


# --- NCC ---

def test_box_sums_equals_brute_force():
    a = np.random.default_rng(0).integers(0, 256, (15, 20)).astype(np.float64)
    s = box_sums(a, 4, 6)
    assert s.shape == (12, 15)
    for v, u in [(0, 0), (11, 14), (5, 7)]:
        assert s[v, u] == pytest.approx(a[v:v + 4, u:u + 6].sum())


def test_ncc_map_equals_definition_and_opencv(tpl):
    S = ncc_map(CAM, tpl)
    assert S.shape == (512 - 64 + 1, 512 - 80 + 1)
    rng = np.random.default_rng(1)
    for v, u in zip(rng.integers(0, S.shape[0], 20), rng.integers(0, S.shape[1], 20)):
        assert S[v, u] == pytest.approx(ncc_at(CAM, tpl, u, v), abs=1e-9)
    ref = cv2.matchTemplate(CAM.astype(np.float32), tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    assert np.abs(S - ref).max() < 1e-3          # OpenCV tính float32 nên chỉ khớp ~1e-4
    assert S[100, 240] == pytest.approx(1.0, abs=1e-12)


def test_ncc_invariant_to_gain_and_offset(tpl):
    """I' = a·I + b (a > 0) ⇒ NCC không đổi. Đây là lý do chọn NCC thay vì SAD/SSD."""
    S = ncc_map(CAM, tpl)
    S2 = ncc_map(0.45 * CAM.astype(np.float64) + 37, tpl)
    assert np.abs(S - S2).max() < 1e-9
    assert np.abs(ncc_map(255.0 - CAM, tpl) + S).max() < 1e-9           # âm bản: điểm đổi dấu


def test_flat_window_scores_zero_and_flat_template_rejected():
    img = np.full((40, 40), 90, np.uint8)
    img[20:, 20:] = np.random.default_rng(0).integers(0, 256, (20, 20))
    t = img[22:30, 22:30].copy()
    S = ncc_map(img, t)
    assert np.all(S[:10, :10] == 0)                                     # vùng phẳng: không chia cho 0
    with pytest.raises(ValueError, match="phẳng"):
        ncc_map(img, np.full((5, 5), 7, np.uint8))
    with pytest.raises(ValueError, match="phẳng"):
        train_template(img, RectROI(0, 0, 10, 10))


# --- đỉnh ---

def test_find_peaks_suppresses_neighbours_and_sorts():
    S = np.zeros((50, 50))
    S[10, 10], S[10, 12], S[40, 30], S[25, 25] = 0.9, 0.85, 0.95, 0.5
    peaks = find_peaks(S, min_score=0.6, max_results=10, min_distance=5)
    assert [(v, u) for v, u, _ in peaks] == [(40, 30), (10, 10)]       # (10, 12) là sườn của (10, 10)
    assert find_peaks(S, 0.6, 1, 5) == [(40, 30, 0.95)]


@pytest.mark.parametrize("du, dv", [(0.3, -0.2), (-0.45, 0.1), (0.0, 0.0)])
def test_subpixel_quad2d_exact_on_quadratic_surface(du, dv):
    """Mặt bậc hai xiên (có số hạng xy): quad2d tìm đúng đỉnh, parabol tách x/y thì lệch."""
    ys, xs = np.mgrid[0:7, 0:7].astype(np.float64)
    x, y = xs - 3 - du, ys - 3 - dv
    S = 1 - (0.08 * x * x + 0.06 * x * y + 0.05 * y * y)
    got = subpixel_peak(S, 3, 3, "quad2d")
    assert got == pytest.approx((du, dv), abs=1e-9)
    if du or dv:
        para = subpixel_peak(S, 3, 3, "parabola")
        assert max(abs(para[0] - du), abs(para[1] - dv)) > 0.02
    assert subpixel_peak(S, 0, 3) == (0.0, 0.0)                         # sát biên: không đủ hàng xóm


# --- Tool ---

def test_finds_exact_training_position(tpl):
    r = PatternMatchTool(tpl).run(CAM, SEARCH)
    assert r.success and r.passed and r["count"] == 1
    m = r["matches"][0]
    assert m["score"] == pytest.approx(1.0, abs=1e-9)
    assert (m["x"], m["y"]) == pytest.approx((240 + 39.5, 100 + 31.5), abs=0.05)
    assert len(r.graphics) == 2 and r.overlay.shape == (512, 512, 3)


@pytest.mark.parametrize("dx, dy", [(0.25, 0.0), (0.5, 0.5), (-0.7, 0.35), (1.3, -1.1)])
def test_subpixel_shift_on_real_photo(tpl, dx, dy):
    """Ảnh thật dịch lẻ biết trước (pha Fourier) + nhiễu σ 2: sai số < 0.08 px (đo được: rms ~0.03)."""
    base = PatternMatchTool(tpl).run(CAM, SEARCH)["matches"][0]
    moved = to_uint8(fourier_shift(CAM, dx, dy), noise=2.0, seed=3)
    m = PatternMatchTool(tpl).run(moved, SEARCH)["matches"][0]
    assert m["x"] - base["x"] == pytest.approx(dx, abs=0.08)
    assert m["y"] - base["y"] == pytest.approx(dy, abs=0.08)
    assert m["score"] > 0.97


def test_darker_image_still_found(tpl):
    dark = (CAM * 0.5).astype(np.uint8)
    m = PatternMatchTool(tpl).run(dark, SEARCH)["matches"][0]
    assert m["score"] > 0.99 and m["x"] == pytest.approx(279.5, abs=0.06)


def test_multiple_instances_and_expected_count():
    rng = np.random.default_rng(5)
    img = rng.normal(100, 4, (200, 300))
    patch = CAM[100:132, 240:272].astype(np.float64)
    spots = [(20, 30), (150, 40), (220, 120)]               # (u, v) góc trên-trái
    for u, v in spots:
        img[v:v + 32, u:u + 32] = patch
    img = to_uint8(img)
    t = img[30:62, 20:52].copy()
    r = PatternMatchTool(t, max_results=10, expected_count=3).run(img)
    assert r.passed and r["count"] == 3
    found = sorted((round(m["u"]), round(m["v"])) for m in r["matches"])
    assert found == sorted(spots)
    assert [m["id"] for m in r["matches"]] == [0, 1, 2]
    r2 = PatternMatchTool(t, max_results=10, expected_count=2).run(img)
    assert r2.passed is False and "Cần 2" in r2.message


def test_roi_offset_and_not_found(tpl):
    r = PatternMatchTool(tpl).run(CAM, RectROI(230, 90, 100, 80))
    assert r["matches"][0]["u"] == pytest.approx(240, abs=0.05)       # tọa độ ảnh, không phải tọa độ ROI
    r = PatternMatchTool(tpl, min_score=0.9).run(CAM, RectROI(0, 380, 200, 120))   # vùng cỏ: không có mẫu
    assert r.success and r.passed is False and r["count"] == 0
    assert "Không thấy mẫu" in r.message


def test_template_larger_than_roi_and_bad_params(tpl):
    r = PatternMatchTool(tpl).run(CAM, RectROI(0, 0, 50, 50))
    assert not r.success and "lớn hơn vùng tìm" in r.message
    with pytest.raises(ValueError, match="Chưa có mẫu"):
        PatternMatchTool()
    with pytest.raises(ValueError):
        PatternMatchTool(tpl, subpixel="gauss")
    with pytest.raises(ValueError):
        PatternMatchTool(tpl, max_results=0)
