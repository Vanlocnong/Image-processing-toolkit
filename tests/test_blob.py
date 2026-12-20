"""BlobTool (buổi 6): ngưỡng Otsu, gán nhãn 4/8 lân cận, đo diện tích/trọng tâm cứng và mềm, lọc, ROI."""
import functools
import math

import cv2
import numpy as np
import pytest

from tests.synthetic import make_blobs, shape_area
from vision_toolkit.core import AnnulusROI, CircleROI, RectROI, RotatedRectROI
from vision_toolkit.tools import BlobTool
from vision_toolkit.tools.blob import (binarize, label_components, otsu_threshold, soft_weights,
                                       weighted_moments)


# --- ngưỡng -----------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(6))
def test_otsu_matches_opencv(seed):
    img = np.random.default_rng(seed).integers(0, 256, (60, 60)).astype(np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 2)
    assert otsu_threshold(img) == cv2.threshold(img, 0, 255, cv2.THRESH_OTSU)[0]


def test_otsu_bimodal_lands_between_peaks():
    img = make_blobs([{"kind": "disc", "cx": 160, "cy": 120, "r": 50}])
    t = otsu_threshold(img)
    assert 60 < t < 180


def test_otsu_flat_image():
    assert otsu_threshold(np.full((10, 10), 77, np.uint8)) == 77


def test_binarize_polarities_are_complementary():
    img = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert np.array_equal(binarize(img, 100, "light"), ~binarize(img, 100, "dark"))


def test_soft_weights_are_coverage():
    """Dải mềm phủ đúng [nền, vật] ⇒ trọng số = tỉ lệ diện tích pixel bị vật che."""
    img = np.array([[40, 80, 120, 160, 200]], np.float64)
    assert np.allclose(soft_weights(img, 120, 160, "light"), [0, .25, .5, .75, 1])
    assert soft_weights(np.array([0.0, 255.0]), 120, 160, "light").tolist() == [-0.1, 1.1]   # chặn ±SOFT_MARGIN
    assert np.allclose(soft_weights(img, 120, 160, "dark"), [1, .75, .5, .25, 0])
    assert np.array_equal(soft_weights(img, 120, 0, "light"), [[0, 0, 0, 1, 1]])


# --- gán nhãn ---------------------------------------------------------------------------------

def test_connectivity_diagonal_touch():
    """Hai ô chạm nhau đúng một góc: 8 lân cận gộp làm 1, 4 lân cận tách làm 2."""
    b = np.zeros((6, 6), bool)
    b[1:3, 1:3] = True
    b[3:5, 3:5] = True
    assert label_components(b, 8)[0] == 1
    assert label_components(b, 4)[0] == 2


def test_label_bbox():
    b = np.zeros((10, 12), bool)
    b[2:5, 3:9] = True
    n, labels, boxes = label_components(b)
    assert n == 1 and tuple(boxes[1]) == (3, 2, 6, 3)


# --- mômen ------------------------------------------------------------------------------------

def test_moments_of_axis_aligned_rectangle():
    ys, xs = np.mgrid[10:20, 30:70]                 # 40 × 10 pixel
    m = weighted_moments(xs.ravel().astype(float), ys.ravel().astype(float), np.ones(400))
    assert m["area"] == 400 and m["cx"] == pytest.approx(49.5) and m["cy"] == pytest.approx(14.5)
    assert m["angle_deg"] == pytest.approx(0, abs=1e-9)
    # rời rạc: phương sai của 40 số nguyên liên tiếp = (40² − 1)/12
    assert m["major"] == pytest.approx(4 * math.sqrt((40 ** 2 - 1) / 12))


@pytest.mark.parametrize("angle", [-60, -30, 0, 30, 75, 90])
def test_ellipse_orientation(angle):
    s = {"kind": "ellipse", "cx": 160.3, "cy": 120.6, "a": 40, "b": 15, "angle": angle}
    r = BlobTool(softness=160, threshold_mode="fixed", threshold=120).run(make_blobs([s]))
    b = r["blobs"][0]
    diff = (b["angle_deg"] - angle + 90) % 180 - 90       # góc trục là mod 180°
    assert abs(diff) < 0.2
    assert -90 < b["angle_deg"] <= 90
    # Làm mờ σ cộng σ² vào phương sai mỗi trục: trục elip tương đương = 4·√(a²/4 + σ²)
    assert b["major"] == pytest.approx(4 * math.sqrt(40 ** 2 / 4 + 1), abs=0.3)
    assert b["minor"] == pytest.approx(4 * math.sqrt(15 ** 2 / 4 + 1), abs=0.3)


# --- độ chính xác: cứng vs mềm ---------------------------------------------------------------

def _disc_errors(softness):
    rng = np.random.default_rng(1)
    ea, ec = [], []
    for i in range(12):
        s = {"kind": "disc", "cx": 100 + rng.random(), "cy": 100 + rng.random(), "r": 15 + rng.random()}
        b = BlobTool(threshold_mode="fixed", threshold=120, softness=softness).run(
            make_blobs([s], width=200, height=200, seed=i))["blobs"][0]
        ea.append(b["area"] - shape_area(s))
        ec.append(math.hypot(b["cx"] - s["cx"], b["cy"] - s["cy"]))
    return np.array(ea), np.array(ec)


def test_soft_area_is_subpixel_and_beats_hard():
    ea_h, ec_h = _disc_errors(0)
    ea_s, ec_s = _disc_errors(160)
    assert np.abs(ea_s).max() < 2.0 and abs(ea_s.mean()) < 0.6       # πr² ≈ 700–900 px²: sai < 0.3 %
    assert np.abs(ec_s).max() < 0.03                                    # trọng tâm sai < 0.03 px
    assert np.abs(ea_s).std() < np.abs(ea_h).std()
    assert ec_s.mean() < ec_h.mean()


def test_ring_has_one_hole_and_exact_area():
    s = {"kind": "ring", "cx": 160.4, "cy": 120.2, "r_in": 12, "r_out": 28}
    b = BlobTool(softness=160, threshold_mode="fixed", threshold=120).run(make_blobs([s]))["blobs"][0]
    assert b["holes"] == 1
    assert b["area"] == pytest.approx(shape_area(s), abs=2)
    assert (b["cx"], b["cy"]) == pytest.approx((160.4, 120.2), abs=0.02)


def test_dark_polarity_same_result():
    shapes = [{"kind": "disc", "cx": 100.3, "cy": 80.7, "r": 20}, {"kind": "disc", "cx": 220, "cy": 150, "r": 25}]
    light = BlobTool(softness=160, threshold_mode="fixed", threshold=120, sort_by="x").run(make_blobs(shapes))
    dark = BlobTool(polarity="dark", softness=160, threshold_mode="fixed", threshold=120, sort_by="x").run(
        make_blobs(shapes, dark_on_light=True))
    for a, b in zip(light["blobs"], dark["blobs"]):
        assert a["area"] == pytest.approx(b["area"], abs=1.5)
        assert (a["cx"], a["cy"]) == pytest.approx((b["cx"], b["cy"]), abs=0.03)


def test_uint16():
    s = {"kind": "disc", "cx": 160.3, "cy": 120.6, "r": 30}
    b = BlobTool(softness=160 * 256, threshold_mode="fixed", threshold=120 * 256).run(
        make_blobs([s], dtype=np.uint16))["blobs"][0]
    assert b["area"] == pytest.approx(shape_area(s), abs=2)


# --- lọc, sắp xếp, ROI ------------------------------------------------------------------------

SCENE = [
    {"kind": "disc", "cx": 60, "cy": 60, "r": 20},
    {"kind": "disc", "cx": 250, "cy": 70, "r": 12},
    {"kind": "disc", "cx": 200, "cy": 200, "r": 2},       # bụi nhỏ
    {"kind": "disc", "cx": 70, "cy": 180, "r": 30},
]


@functools.lru_cache(maxsize=1)
def scene():
    img = make_blobs(SCENE)
    img.flags.writeable = False           # ảnh dùng chung giữa các test: cấm sửa
    return img


def test_min_area_filter_and_rejected_list():
    r = BlobTool(min_area=50).run(scene())
    assert r["count"] == 3 and r["n_rejected"] == 1 and r["rejected"][0]["reject"] == "nhỏ"


def test_sort_and_max_blobs():
    img = scene()
    assert [round(b["cx"]) for b in BlobTool(sort_by="x", min_area=1).run(img)["blobs"]] == [60, 70, 200, 250]
    assert [round(b["cy"]) for b in BlobTool(sort_by="y", min_area=1).run(img)["blobs"]] == [60, 70, 180, 200]
    r = BlobTool(max_blobs=2).run(img)
    assert [round(b["cx"]) for b in r["blobs"]] == [70, 60] and [b["id"] for b in r["blobs"]] == [0, 1]


def test_expected_count_sets_passed():
    img = scene()
    assert BlobTool(min_area=50, expected_count=3).run(img).passed is True
    r = BlobTool(min_area=50, expected_count=4).run(img)
    assert r.passed is False and "4" in r.message


def test_roi_restricts_and_border_flag():
    img = scene()
    roi = RectROI(0, 0, 120, 165)                     # chứa trọn đĩa (60, 60), cắt ngang đĩa (70, 180)
    r = BlobTool(min_area=50).run(img, roi)
    assert r["count"] == 2
    full, cut = sorted(r["blobs"], key=lambda b: b["cy"])
    assert not full["touches_border"] and cut["touches_border"]
    assert BlobTool(min_area=50, exclude_border=True).run(img, roi)["count"] == 1


@pytest.mark.parametrize("roi", [CircleROI(60, 60, 35), RotatedRectROI(60, 60, 70, 60, 20),
                                 AnnulusROI(160, 120, 10, 150)])
def test_any_roi_with_mask(roi):
    r = BlobTool(min_area=50).run(scene(), roi)
    assert r.success and r["count"] >= 1


def test_bad_params():
    for kw in ({"polarity": "x"}, {"connectivity": 6}, {"sort_by": "z"}, {"softness": -1},
               {"min_area": 10, "max_area": 5}, {"threshold_mode": "auto"}):
        with pytest.raises(ValueError):
            BlobTool(**kw)


def test_sample_blobs_png():
    """blobs.png (ngày 1): 4 vật. Lưu ý ground_truth.json ghi area_approx = πr² nhưng cv2.circle bán kính r
    tô cả pixel có khoảng cách ≤ r + ~0.5, nên diện tích thật lớn hơn ~πr·1 px²: chỉ dùng được để đếm, không để đo."""
    img = cv2.imread("samples/images/blobs.png", cv2.IMREAD_GRAYSCALE)
    r = BlobTool().run(img)
    assert r["count"] == 4
    rect = next(b for b in r["blobs"] if b["elongation"] > 1.3)
    assert rect["area_px"] == 2400 and (rect["cx"], rect["cy"]) == (149.5, 159.5)


def test_sample_parts_png_ground_truth():
    """parts.png (buổi 6): vật tối trên nền sáng, ground truth chính xác. Đo mềm: diện tích sai < 0.1 %,
    trọng tâm < 0.01 px; bụi bị min_area loại, vật chạm mép ảnh bị exclude_border loại."""
    import json
    gt = json.loads(open("samples/images/ground_truth.json", encoding="utf-8").read())["parts"]["items"]
    img = cv2.imread("samples/images/parts.png", cv2.IMREAD_GRAYSCALE)
    r = BlobTool(polarity="dark", threshold_mode="fixed", threshold=120, softness=160, min_area=20,
                 exclude_border=True).run(img)
    assert r["count"] == 5
    assert sorted(b["reject"] for b in r["rejected"]) == ["chạm biên", "nhỏ"]
    for b in r["blobs"]:
        g = min(gt, key=lambda g: (g["cx"] - b["cx"]) ** 2 + (g["cy"] - b["cy"]) ** 2)
        assert abs(b["area"] - g["area"]) / g["area"] < 1e-3, g["name"]
        assert math.hypot(b["cx"] - g["cx"], b["cy"] - g["cy"]) < 0.01, g["name"]
        assert b["holes"] == g["holes"]
        if g["kind"] == "ellipse":
            assert b["angle_deg"] == pytest.approx(g["angle"], abs=0.1)
