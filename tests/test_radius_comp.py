"""Bù bán kính của CircleFinder (buổi 16): cung cong + độ mờ tự đo."""
import json
import math

import numpy as np
import pytest

from tests.synthetic import make_blobs
from vision_toolkit.core.roi import AnnulusROI
from vision_toolkit.io.tool_file import load_tool, save_tool
from vision_toolkit.tools.caliper import edge_sigma
from vision_toolkit.tools.circle_line_fit import CircleFinderTool, arc_shift, blur_variance, compensate_radius


def disc(r=22.0, blur=1.0, dark=True, cx=60.13, cy=59.79):
    return make_blobs([{"kind": "disc", "cx": cx, "cy": cy, "r": r}], width=120, height=120, noise=0, blur=blur,
                      dark_on_light=dark, dtype=np.uint16)


def find(img, r=22.0, roi=None, **kw):
    t = CircleFinderTool(**{"n_calipers": 72, "inlier_tol": 1.0, "contrast_threshold": 2000, **kw})
    res = t.run(img, roi or AnnulusROI(60, 60, r - 10, r + 12))
    assert res.success, res.message
    return res


# --- công thức ---

@pytest.mark.parametrize("s", [0.6, 1.0, 2.5])
@pytest.mark.parametrize("c", [-0.4, 0.0, 0.3])
def test_edge_sigma_is_exact_for_gaussian(s, c):
    g = [-7 * math.exp(-(x - c) ** 2 / (2 * s * s)) for x in (-1, 0, 1)]
    assert edge_sigma(*g) == pytest.approx(s, rel=1e-9)


def test_edge_sigma_undefined():
    assert edge_sigma(0.0, 5.0, 1.0) is None          # hàng xóm bằng 0: không lấy ln được
    assert edge_sigma(-1.0, 5.0, 1.0) is None         # trái dấu
    assert edge_sigma(5.0, 5.0, 5.0) is None          # phẳng: không có độ rộng


def test_arc_shift_matches_geometry():
    assert arc_shift(22, 1) == 0
    assert arc_shift(22, 5) == pytest.approx(2 / 44, rel=0.01)        # mean(t²)/2r với t = −2..2
    assert arc_shift(22, 5) > arc_shift(40, 5) > 0


def test_blur_variance_never_negative():
    assert blur_variance(1.0, 1.0, 22, 5) == 0.0
    assert blur_variance(math.sqrt(1 + 1 / 3 + 1.2), 1.0, 1e6, 1) == pytest.approx(1.2)


def test_compensate_radius_inverts_the_model():
    r, var = 22.0, 1.17
    raw = r - arc_shift(r, 5) - var / (2 * r)
    got, arc, blur = compensate_radius(raw, 5, var)
    assert got == pytest.approx(r, abs=1e-9) and got == pytest.approx(raw + arc + blur, abs=1e-12)


# --- đo trên ảnh ---

@pytest.mark.parametrize("r", [10, 22, 40])
def test_radius_error_below_target(r):
    img = disc(r)
    raw, comp = find(img, r, r_comp="none"), find(img, r)
    assert raw["r"] - r < -0.03                       # sai số cũ vẫn còn khi tắt bù: đúng là thứ đang sửa
    assert comp["r"] == pytest.approx(r, abs=0.01)
    assert (comp["cx"], comp["cy"]) == (raw["cx"], raw["cy"]) == pytest.approx((60.13, 59.79), abs=0.01)


@pytest.mark.parametrize("blur", [0.0, 0.7, 2.0])
def test_radius_does_not_follow_focus(blur):
    res = find(disc(blur=blur))
    assert res["r"] == pytest.approx(22, abs=0.01)
    assert res["blur_sigma"] == pytest.approx(math.sqrt(blur ** 2 + 1 / 6), abs=0.15)       # + pixel + nội suy


def test_bright_disc_partial_arc_inward():
    img = disc(dark=False)
    assert find(img)["r"] == pytest.approx(22, abs=0.01)
    assert find(img, scan="inward")["r"] == pytest.approx(22, abs=0.01)
    assert find(img, roi=AnnulusROI(60, 60, 12, 34, 20, 120))["r"] == pytest.approx(22, abs=0.02)


def test_result_does_not_depend_on_caliper_width():
    img = disc()
    raw = [find(img, caliper_width=w, r_comp="none")["r"] for w in (1, 9)]
    comp = [find(img, caliper_width=w)["r"] for w in (1, 9)]
    assert abs(raw[0] - raw[1]) > 0.1 and abs(comp[0] - comp[1]) < 0.01


def test_modes_and_reported_parts():
    img = disc()
    none, arc, full = (find(img, r_comp=m) for m in ("none", "arc", "arc_blur"))
    assert none["r"] == none["r_raw"] == arc["r_raw"] == full["r_raw"]
    assert arc["comp_blur"] == 0 and arc["r"] == pytest.approx(arc["r_raw"] + arc["comp_arc"])
    assert full["r"] == pytest.approx(full["r_raw"] + full["comp_arc"] + full["comp_blur"])
    assert none["r"] < arc["r"] < full["r"]
    assert "đã bù" in "".join(g.label for g in full.graphics) and "đã bù" not in "".join(g.label for g in none.graphics)


# --- file cũ giữ nguyên số ---

def test_old_file_keeps_old_radius(tmp_path):
    path = save_tool(tmp_path / "t.json", CircleFinderTool(), AnnulusROI(60, 60, 12, 34))
    d = json.loads(path.read_text(encoding="utf-8"))
    assert d["tool"]["params"].pop("r_comp") == "arc_blur"
    path.write_text(json.dumps(d), encoding="utf-8")
    assert load_tool(path)[0].r_comp == "none"
