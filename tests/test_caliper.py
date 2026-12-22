"""Test Caliper: từng hàm nhỏ trên mảng viết tay, rồi cả tool trên ảnh tự sinh."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.synthetic import make_bars, make_edge, make_plate
from vision_toolkit.core import CircleROI, RectROI
from vision_toolkit.tools import CaliperTool
from vision_toolkit.core.tool import Tool
from vision_toolkit.tools import CircleFinderTool, LineFinderTool
from vision_toolkit.tools.caliper import (edge_contrast, gradient, project_profile, subpixel_gauss,
                                          subpixel_parabola)

IMG_DIR = Path(__file__).resolve().parents[1] / "samples" / "images"
TOL = 0.05                # px, sai số một cạnh
TOL_WIDTH = 0.07          # px, bề rộng gộp sai số hai cạnh: √2 × 0.05


@pytest.fixture(scope="module")
def edge_vertical():
    img = cv2.imread(str(IMG_DIR / "edge_vertical.png"), cv2.IMREAD_GRAYSCALE)
    gt = json.loads((IMG_DIR / "ground_truth.json").read_text(encoding="utf-8"))
    return img, gt["edge_vertical"]["edge_x"]


# --- hàm nhỏ ---

def test_building_blocks_on_handwritten_arrays():
    patch = np.array([[0, 10, 20], [10, 20, 30]], np.uint8)
    assert project_profile(patch, "x").tolist() == [5, 15, 25]
    assert project_profile(patch, "y").tolist() == [10, 20]
    assert gradient(np.array([0, 0, 10, 40, 40])).tolist() == [0, 5, 20, 15, 0]


def test_subpixel_parabola_example_from_slide():
    assert subpixel_parabola(40, 80, 60) == pytest.approx(1 / 6)
    assert subpixel_parabola(-40, -80, -60) == pytest.approx(1 / 6)  # đỉnh âm
    assert subpixel_parabola(40, 80, 40) == 0


def test_noise_bump_does_not_borrow_contrast_of_real_edge():
    g = np.array([0, 0, 2, 1, 20, 80, 20, 0, 0], float)  # gợn nhiễu (2) sát chân cạnh thật (80)
    assert edge_contrast(g, 2) == 3
    assert edge_contrast(g, 5) == 120


# --- 1. độ chính xác trên ảnh mẫu ---

def test_sample_image_matches_its_ground_truth(edge_vertical):
    """Kiểm tra chính ảnh mẫu, không qua Caliper: bảo toàn tổng độ sáng cho ra vị trí cạnh."""
    img, truth = edge_vertical
    p = img.mean(axis=0)
    lo, hi = p[:130].mean(), p[170:].mean()
    bright = ((p[130:170] - lo) / (hi - lo)).sum()
    assert 169.5 - bright == pytest.approx(truth, abs=0.01)


@pytest.mark.parametrize("direction", ["x", "y"])
def test_accuracy_on_sample_image(edge_vertical, direction):
    img, truth = edge_vertical
    roi = RectROI(100, 70, 100, 100)
    if direction == "y":
        img, roi = img.T.copy(), RectROI(70, 100, 100, 100)
    r = CaliperTool(direction=direction).run(img, roi)
    assert r.success, r.message
    assert len(r["edges"]) == 1
    assert r["edges"][0]["polarity"] == "dark_to_light"
    assert r["edges"][0]["pos"] == pytest.approx(truth, abs=TOL)
    assert r["edges"][0]["contrast"] == pytest.approx(160, rel=0.05)
    expected_point = (truth, 119.5) if direction == "x" else (119.5, truth)
    assert r.points[0] == pytest.approx(expected_point, abs=TOL)


# --- 2. polarity ---

def test_wrong_polarity_finds_nothing(edge_vertical):
    flipped = edge_vertical[0][:, ::-1].copy()
    assert CaliperTool(polarity="dark_to_light").run(flipped)["edges"] == []
    assert len(CaliperTool(polarity="light_to_dark").run(flipped)["edges"]) == 1


# --- 3-5. nhiều cạnh, cặp cạnh ---

def test_two_edges_in_scan_order():
    edges = CaliperTool().run(make_bars([(120.4, 200.7)]), RectROI(80, 20, 160, 200))["edges"]
    assert [e["polarity"] for e in edges] == ["dark_to_light", "light_to_dark"]
    assert [e["pos"] for e in edges] == pytest.approx([120.4, 200.7], abs=TOL)


def test_pair_width():
    r = CaliperTool(mode="pair").run(make_bars([(120.4, 200.7)]), RectROI(80, 20, 160, 200))
    assert r["width"] == pytest.approx(80.3, abs=TOL_WIDTH)
    assert len(r["edges"]) == len(r.points) == 2


def test_expected_width_selects_bar():
    img = make_bars([(40.2, 80.2), (140.6, 220.6)])  # rộng 40 và 80, khe tối giữa 60.4
    for expected, left in [(40, 40.2), (80, 140.6)]:
        r = CaliperTool(mode="pair", polarity="dark_to_light", expected_width=expected).run(img)
        assert r["width"] == pytest.approx(expected, abs=TOL_WIDTH)
        assert r["edges"][0]["pos"] == pytest.approx(left, abs=TOL)
    gap = CaliperTool(mode="pair", polarity="light_to_dark").run(img)  # đo khe tối
    assert gap["width"] == pytest.approx(60.4, abs=TOL_WIDTH)


def test_max_edges_keeps_strongest():
    img = make_bars([(40.2, 80.2), (140.6, 220.6)]).astype(np.float64)
    img[:, :110] = 40 + (img[:, :110] - 40) * 0.5  # thanh trái chỉ còn nửa tương phản
    img = np.clip(img, 0, 255).astype(np.uint8)
    assert len(CaliperTool().run(img)["edges"]) == 4
    edges = CaliperTool(max_edges=2).run(img)["edges"]
    assert [e["pos"] for e in edges] == pytest.approx([140.6, 220.6], abs=TOL)


# --- 6. projection ---

def test_projection_reduces_noise_by_sqrt_n():
    def spread(rows):
        pos = [CaliperTool(max_edges=1).run(make_edge(150.3, noise=10, seed=s), RectROI(100, 70, 100, rows))
               ["edges"][0]["pos"] for s in range(30)]
        return np.std(pos)
    assert 6 < spread(1) / spread(100) < 15  # lý thuyết: √100 = 10


# --- 7. không có cạnh khác với tool lỗi ---

def test_flat_image_is_success_with_no_edges():
    flat = np.full((100, 100), 128, np.uint8)
    for mode in ("edges", "pair"):
        r = CaliperTool(mode=mode).run(flat)
        assert r.success and r["edges"] == [] and r["width"] is None and r.message


def test_bad_roi_fails_without_crashing():
    flat = np.full((100, 100), 128, np.uint8)
    for roi in (RectROI(500, 500, 10, 10), RectROI(0, 0, 3, 50), CircleROI(50, 50, 20)):
        r = CaliperTool().run(flat, roi)
        assert not r.success and r.message


def test_bad_parameters_rejected():
    for kw in ({"direction": "z"}, {"polarity": "up"}, {"mode": "x"}, {"max_edges": 0}, {"filter_sigma": -1}):
        with pytest.raises(ValueError):
            CaliperTool(**kw)


def test_uint16_image():
    img = make_edge(150.3, dtype=np.uint16)
    r = CaliperTool(contrast_threshold=10 * 256).run(img)
    assert r["edges"][0]["pos"] == pytest.approx(150.3, abs=TOL)
    assert r.overlay.dtype == np.uint8


# --- 8. sai số hệ thống theo vị trí lẻ ---

@pytest.mark.parametrize("edge_x", np.round(np.arange(150.0, 151.01, 0.1), 1))
def test_subpixel_sweep(edge_x):
    r = CaliperTool().run(make_edge(edge_x), RectROI(100, 70, 100, 100))
    assert r["edges"][0]["pos"] == pytest.approx(edge_x, abs=TOL)


# --- 9. fit đỉnh "gauss" (buổi 14) ---

@pytest.mark.parametrize("c", [-0.5, -0.3, 0.0, 0.17, 0.5])
@pytest.mark.parametrize("sign", [1, -1])
def test_gauss_fit_is_exact_on_gaussian_peak(c, sign):
    """Đỉnh hình chuông: ln là parabol nên đúng tuyệt đối. Parabol thẳng lên gradient thì lệch khi c lẻ."""
    g = [sign * 80 * np.exp(-(x - c) ** 2 / (2 * 1.3 ** 2)) for x in (-1, 0, 1)]
    assert subpixel_gauss(*g) == pytest.approx(c, abs=1e-9)
    if c in (-0.3, 0.17):
        assert abs(subpixel_parabola(*g) - c) > 0.01


@pytest.mark.parametrize("g", [(0, 80, 60), (-5, 80, 60), (0, -80, -60), (0, 80, 0)])
def test_gauss_fit_falls_back_when_log_is_undefined(g):
    assert subpixel_gauss(*g) == subpixel_parabola(*g)


def test_gauss_fit_stays_within_half_pixel_of_any_peak():
    rng = np.random.default_rng(0)
    for a, c in rng.uniform(1e-9, 80, (500, 2)):
        assert abs(subpixel_gauss(a, 80, c)) <= 0.5


@pytest.mark.parametrize("sigma,worst", [(1.0, 0.002), (0.0, 0.005)])
def test_gauss_fit_removes_bias_on_blurred_edge(sigma, worst):
    """Quét phần lẻ, ảnh 16 bit không nhiễu: sai số gauss gần 0, parabol thì tới khoảng 0.02 (0.03 khi tắt lọc)."""
    def err(fit):
        t = CaliperTool(subpixel=fit, filter_sigma=sigma, contrast_threshold=2560)
        return max(abs(t.run(make_edge(150 + d, height=20, noise=0, dtype=np.uint16))["edges"][0]["pos"] - 150 - d)
                   for d in np.arange(0, 1, 0.1))
    assert err("gauss") < worst
    assert err("parabola") > 0.015


def test_razor_sharp_edge_is_where_parabola_wins():
    """Giới hạn đã biết của gauss: cạnh không mờ. Vẫn dưới mục tiêu 0.05 px khi có lọc σ = 1."""
    def err(fit):
        return max(abs(CaliperTool(subpixel=fit).run(make_edge(150 + d, height=20, blur=0, noise=0))["edges"][0]["pos"]
                       - 150 - d) for d in np.arange(0, 1, 0.1))
    assert err("parabola") < 0.005 < err("gauss") < 0.04


@pytest.mark.parametrize("cls", [CaliperTool, LineFinderTool, CircleFinderTool])
def test_old_file_without_subpixel_keeps_old_numbers(cls):
    """File lưu trước buổi 14 không có "subpixel": phải mở ra với parabola, không theo mặc định mới."""
    d = cls().to_dict()
    assert d["params"].pop("subpixel") == "gauss"
    assert Tool.from_dict(d).subpixel == "parabola"
    d["params"]["subpixel"] = "gauss"
    assert Tool.from_dict(d).subpixel == "gauss"


@pytest.mark.parametrize("cls", [LineFinderTool, CircleFinderTool])
def test_finders_pass_subpixel_to_their_caliper(cls):
    t = cls(subpixel="parabola")
    assert t._caliper.subpixel == "parabola"
    t.set_params(subpixel="gauss")
    assert t._caliper.subpixel == "gauss"


@pytest.mark.parametrize("width", [23.6, 24.4])
def test_slot_width_has_no_bias_when_roi_is_centred(width):
    """Phát hiện của buổi 12: Fixture đặt ROI giữa rãnh nên sai số parabol của hai cạnh cộng lại (~0.035 px)."""
    def bias(fit):
        t = CaliperTool(mode="pair", polarity="light_to_dark", subpixel=fit)
        # Tấm đặt sao cho tâm rãnh (u = 40, v = −55) nằm đúng (60, 60), tức giữa hai cạnh là một tâm pixel.
        return np.mean([t.run(make_plate((20, 115, 0), width=120, height=120, slot_width=width, seed=s),
                              RectROI(30, 45, 61, 30))["width"] for s in range(8)]) - width
    assert abs(bias("gauss")) < 0.012
    assert abs(bias("parabola")) > 0.02
