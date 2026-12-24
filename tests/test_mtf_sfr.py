"""Buổi 17: MtfSfrTool đối chiếu với MTF thật tính bằng công thức."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.synthetic import DARK, LIGHT, SS, make_edge, make_slanted_edge, slanted_edge_mtf
from vision_toolkit.core import CircleROI, RectROI, RotatedRectROI
from vision_toolkit.io.image_source import load_gray
from vision_toolkit.io.pipeline_file import load_pipeline
from vision_toolkit.tools import GaugeTool, MtfSfrTool
from vision_toolkit.tools.mtf_sfr import FREQS, crossing, sfr_from_lsf, window

ROOT = Path(__file__).resolve().parents[1]
W, H = 160, 140
ROI = RectROI(40, 30, 80, 80)
BAND = FREQS <= 0.5


def edge(angle=5.0, blur=1.0, noise=0.0, seed=0, dtype=np.uint16):
    return make_slanted_edge(angle, blur=blur, noise=noise, seed=seed, width=W, height=H, dtype=dtype)


def true50(blur, angle=5.0):
    return crossing(FREQS, slanted_edge_mtf(FREQS, blur, angle))


# --- từng phần nhỏ ---------------------------------------------------------------------------------

def test_sfr_of_gaussian_lsf_is_gaussian():
    d = (np.arange(-200, 200) + 0.5) / 4
    s = sfr_from_lsf(d, np.exp(-d ** 2 / 2 / 1.5 ** 2), 0.25) * np.sinc(FREQS * 0.25) ** 2     # bỏ phần bù ô
    assert np.allclose(s, np.exp(-2 * (np.pi * 1.5 * FREQS) ** 2), atol=1e-9)


def test_crossing_interpolates_first_drop_and_handles_none():
    f = np.array([0, 0.1, 0.2, 0.3, 0.4])
    assert crossing(f, np.array([1, 0.8, 0.4, 0.6, 0.1])) == pytest.approx(0.175)      # lần tụt ĐẦU TIÊN
    assert crossing(f, np.ones(5)) is None


def test_windows_are_one_at_center_and_tukey_is_flat():
    d = np.linspace(-10, 10, 201)
    for k in ("tukey", "hamming", "none"):
        assert window(d, 10, k)[100] == pytest.approx(1)
    assert (window(d, 10, "tukey")[np.abs(d) <= 3.9] == 1).all()
    assert window(d, 10, "tukey")[0] == pytest.approx(0)
    assert window(d, 10, "hamming")[0] == pytest.approx(0.08)


# --- đúng so với công thức -------------------------------------------------------------------------

@pytest.mark.parametrize("angle", [1, 2, 5, 10, 30, 95, 185, 275, -5, -85])
def test_matches_truth_in_every_orientation(angle):
    r = MtfSfrTool().run(edge(angle), ROI)
    assert r.success, r.message
    assert np.abs(r["sfr"] - slanted_edge_mtf(FREQS, 1.0, angle))[BAND].max() < 0.001
    assert r["mtf50"] == pytest.approx(true50(1.0, angle), abs=0.0002)
    a = abs(angle) % 90
    assert abs(r["tilt_deg"]) == pytest.approx(min(a, 90 - a), abs=0.01)
    assert r["contrast"] == pytest.approx((LIGHT - DARK) * 256, rel=0.01)


@pytest.mark.parametrize("blur", [0.4, 0.7, 1.5, 3.0])
def test_matches_truth_from_sharp_to_blurred(blur):
    r = MtfSfrTool(freq=0.1).run(edge(blur=blur), ROI)
    assert r["mtf50"] == pytest.approx(true50(blur), abs=0.0005)
    assert r["mtf_f"] == pytest.approx(float(slanted_edge_mtf(0.1, blur, 5)), abs=0.001)
    assert r["mtf_nyquist"] == pytest.approx(float(slanted_edge_mtf(0.5, blur, 5)), abs=0.001)


def test_hamming_reads_high_on_blurred_edge_tukey_does_not():
    img, t = edge(blur=4.0), true50(4.0)
    assert MtfSfrTool(window="hamming").run(img, ROI)["mtf50"] / t - 1 > 0.015
    assert abs(MtfSfrTool(window="tukey").run(img, ROI)["mtf50"] / t - 1) < 0.001


def test_noise_repeatability_and_no_bias():
    m = [MtfSfrTool().run(edge(noise=3, seed=s, dtype=np.uint8), ROI)["mtf50"] for s in range(20)]
    assert np.mean(m) == pytest.approx(true50(1.0), abs=0.003)
    assert np.std(m) < 0.006


def test_rotated_roi_uses_original_pixels():
    """Nội suy ở nửa pixel làm MTF50 tụt ~10 %. ROI xoay chỉ chọn pixel nên phải đúng như ROI thẳng."""
    r = MtfSfrTool().run(edge(), RotatedRectROI(80.5, 70.5, 60, 60, 5))
    assert r["mtf50"] == pytest.approx(true50(1.0), abs=0.0005)


def test_curved_edge_needs_higher_order():
    yy, xx = np.mgrid[0:H * SS, 0:W * SS].astype(np.float64)
    x, y = (xx + .5) / SS - .5 - (W - 1) / 2, (yy + .5) / SS - .5 - (H - 1) / 2
    t = np.deg2rad(5)
    c = np.clip((x * np.cos(t) + y * np.sin(t) - (y / 40) ** 2) * SS + .5, 0, 1)
    c = cv2.GaussianBlur(c, (0, 0), SS, borderType=cv2.BORDER_REPLICATE).reshape(H, SS, W, SS).mean(axis=(1, 3))
    img = np.rint((DARK + (LIGHT - DARK) * c) * 256).astype(np.uint16)
    assert MtfSfrTool(edge_order=1).run(img, ROI)["mtf50"] < 0.98 * true50(1.0)
    assert MtfSfrTool(edge_order=2).run(img, ROI)["mtf50"] == pytest.approx(true50(1.0), abs=0.0005)


def test_sharpening_shows_as_sfr_above_one():
    img = edge().astype(np.float64)
    sharp = img + 1.0 * (img - cv2.GaussianBlur(img, (0, 0), 1.5))
    r = MtfSfrTool().run(np.clip(np.rint(sharp), 0, 65535).astype(np.uint16), ROI)
    assert r["sfr_max"] > 1.05 and r["mtf50"] > 1.2 * true50(1.0)


def test_dust_on_edge_does_not_tilt_the_fit():
    img = edge()
    img[60:64, 70:95] = DARK * 256
    assert abs(MtfSfrTool().run(img, ROI)["tilt_deg"]) == pytest.approx(5, abs=0.1)


def test_pixel_size_gives_lp_per_mm():
    r = MtfSfrTool(pixel_um=2.0).run(edge(), ROI)
    assert r["mtf50_lpmm"] == pytest.approx(r["mtf50"] * 500)
    assert MtfSfrTool().run(edge(), ROI)["mtf50_lpmm"] is None


# --- từ chối đo thay vì trả số sai -----------------------------------------------------------------

@pytest.mark.parametrize("noise", [0, 3])
@pytest.mark.parametrize("seed", range(5))
def test_vertical_edge_is_refused(noise, seed):
    r = MtfSfrTool().run(make_edge(80.3, width=W, height=H, noise=noise, seed=seed), ROI)
    assert not r.success and "nghiêng" in r.message


@pytest.mark.parametrize("seed", range(5))
def test_noise_without_edge_is_refused(seed):
    img = np.random.default_rng(seed).normal(120, 5, (H, W)).astype(np.uint8)
    assert not MtfSfrTool().run(img, ROI).success


def test_bad_rois_are_refused():
    img = edge()
    assert not MtfSfrTool().run(img).success                                        # thiếu ROI
    assert not MtfSfrTool().run(img, CircleROI(80, 70, 30)).success
    assert not MtfSfrTool().run(img, RectROI(70, 60, 8, 8)).success                 # quá nhỏ
    assert "mép ROI" in MtfSfrTool().run(img, RectROI(77, 50, 60, 40)).message
    assert "ngoài ảnh" in MtfSfrTool().run(img, RotatedRectROI(80, 70, 60, 150, 5)).message


def test_warns_on_clipping_and_narrow_roi():
    img = edge(dtype=np.uint8).astype(int)
    r = MtfSfrTool().run(np.clip(img + 80, 0, 255).astype(np.uint8), ROI)
    assert "bão hòa" in r.message
    assert "hẹp" in MtfSfrTool().run(edge(blur=3.0), RectROI(68, 40, 24, 60)).message
    assert MtfSfrTool().run(edge(), ROI).message == ""


# --- nối vào Pipeline, Gauge, JSON ------------------------------------------------------------------

def test_result_is_json_safe_and_gauge_knows_the_unit():
    d = MtfSfrTool().run(edge(), ROI).to_dict()
    json.dumps(d)
    assert "sfr" not in d["values"] and d["values"]["mtf50"] > 0
    assert GaugeTool().unit_for("mtf50") == "cy/px" and GaugeTool().unit_for("mtf50_lpmm") == "lp/mm"


@pytest.mark.parametrize("name, bad", [("tot", set()), ("loi_lech_ong_kinh", {"g_tren_phai", "g_duoi_phai"}),
                                       ("loi_mat_net", {"g_giua", "g_giua_canh_tren", "g_tren_trai", "g_tren_phai",
                                                        "g_duoi_trai", "g_duoi_phai"})])
def test_sample_job_finds_the_blurred_zones(name, bad):
    pipe, info = load_pipeline(ROOT / "vision_toolkit" / "jobs" / "buoi17_mtf_5_vung.json")
    assert info["image"] == "samples/sfr/tot.png"
    res = pipe.run(load_gray(ROOT / "samples" / "sfr" / f"{name}.png"))
    assert res.success
    assert {n for n in res.steps if res[n].passed is False} == bad
    truth = json.loads((ROOT / "samples" / "sfr" / "ground_truth.json").read_text("utf-8"))["images"][name]
    for zone, t in truth.items():
        assert res[f"mtf_{zone}"]["mtf50"] == pytest.approx(t["mtf50"], rel=0.05)
