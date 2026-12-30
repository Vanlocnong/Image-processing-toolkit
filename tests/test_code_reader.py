"""CodeReader (buổi 24): đọc đúng, không đọc bừa, kiểm nội dung, báo đúng vị trí."""
import cv2
import numpy as np
import pytest

from tests.synthetic import LABEL_SERIAL, code_modules, make_label
from vision_toolkit.core.roi import RectROI, RotatedRectROI
from vision_toolkit.core.text_rule import compile_rule
from vision_toolkit.core.tool import Tool
from vision_toolkit.tools.code_reader import CodeReaderTool, bar_angles


def scene(kind, px, angle=0.0, size=480, blur=0.7, noise=3.0, seed=0, text=LABEL_SERIAL, invert=False):
    """Một mã nằm giữa ảnh, cạnh ô `px`, xoay `angle`."""
    m = code_modules(text, kind)
    m = np.repeat(m[:1], 30, 0) if kind in ("Code128", "ITF", "EAN13") else m
    m = np.pad(m, 8)
    k, c, s = 3, np.cos(np.radians(angle)), np.sin(np.radians(angle))
    y, x = (np.mgrid[0:size * k, 0:size * k] + 0.5) / k - 0.5 - (size - 1) / 2
    u, v = np.floor((x * c + y * s) / px + m.shape[1] / 2).astype(int), np.floor((-x * s + y * c) / px + m.shape[0] / 2).astype(int)
    ok = (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0])
    ink = np.zeros(u.shape)
    ink[ok] = m[v[ok], u[ok]]
    ink = cv2.GaussianBlur(ink.reshape(size, k, size, k).mean((1, 3)), (0, 0), blur)
    gray = 205 - 160 * (1 - ink if invert else ink) + np.random.default_rng(seed).normal(0, noise, ink.shape)
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("kind", ["DataMatrix", "QRCode", "Code128", "PDF417", "Aztec"])
@pytest.mark.parametrize("angle", [0, 33, 118])
def test_reads_every_common_kind_at_any_angle(kind, angle):
    r = CodeReaderTool().run(scene(kind, 2.4, angle))
    assert r.success and r.passed and r["text"] == LABEL_SERIAL, r.message


def test_position_angle_and_module_size():
    r = CodeReaderTool(formats="DataMatrix").run(scene("DataMatrix", 6.0, 20))
    assert (r.pose.tx, r.pose.ty) == pytest.approx((239.5, 239.5), abs=1.5)
    assert r.pose.angle_deg == pytest.approx(20, abs=1.5)
    assert r["module_px"] == pytest.approx(6.0, abs=0.2) and r["uec"] == 1.0


def test_module_size_of_1d():
    assert CodeReaderTool().run(scene("Code128", 3.0))["module_px"] == pytest.approx(3.0, abs=0.1)


@pytest.mark.parametrize("kind,px,angle", [("Code128", 1.3, 0), ("Code128", 1.6, 25), ("DataMatrix", 1.6, 10), ("QRCode", 1.6, 45)])
def test_robust_reads_what_plain_decoding_misses(kind, px, angle):
    img = scene(kind, px, angle)
    assert not CodeReaderTool(robust=False).run(img).passed
    r = CodeReaderTool().run(img)
    assert r["text"] == LABEL_SERIAL and r["how"] != "thẳng"


@pytest.mark.parametrize("angle", [-60, -20, 7, 45, 80])
def test_bar_angle(angle):
    got = bar_angles(scene("Code128", 2.0, angle))
    assert got and got[0] == pytest.approx(angle, abs=0.7)


def test_corners_map_back_through_a_rotated_roi():
    img = make_label((300, 250, 30))
    plain = CodeReaderTool(formats="DataMatrix").run(img)
    r = CodeReaderTool(formats="DataMatrix").run(img, RotatedRectROI(plain.pose.tx + 6, plain.pose.ty - 4, 110, 100, 30))
    assert (r.pose.tx, r.pose.ty) == pytest.approx((plain.pose.tx, plain.pose.ty), abs=1.5)
    assert r.pose.angle_deg == pytest.approx(30, abs=1.5)


def test_no_code_is_not_a_pass():
    noise = np.random.default_rng(1).integers(0, 255, (200, 300), dtype=np.uint8)
    for img in (noise, np.full((200, 300), 128, np.uint8)):
        r = CodeReaderTool().run(img)
        assert r.success and r.passed is False and r["text"] == "" and r.pose is None and "Không đọc được" in r.message


def test_public_images_do_not_read_as_codes():
    for name in ("camera", "coins"):
        assert CodeReaderTool().run(cv2.imread(f"samples/public/{name}.png", 0))["text"] == ""


def test_pattern_picks_the_right_code_and_reports_the_others():
    img = np.hstack([scene("DataMatrix", 4, text="LOT-7731", size=240), scene("DataMatrix", 4, text="VT24A00187", size=240)])
    r = CodeReaderTool(pattern="VT##@#####").run(img)
    assert r.passed and r["text"] == "VT24A00187" and r["count"] == 1 and len(r["codes"]) == 2
    wrong = CodeReaderTool(pattern="SN*").run(img)
    assert wrong.passed is False and wrong["text"] == "" and "không khớp" in wrong.message
    assert CodeReaderTool(expected_count=2).run(img).passed
    assert CodeReaderTool(expected_count=2, pattern="VT*").run(img).passed is False


def test_itf_only_when_asked():
    img = scene("ITF", 3, text="1234567890")
    assert CodeReaderTool().run(img)["text"] == ""
    assert CodeReaderTool(formats="ITF").run(img)["text"] == "1234567890"


def test_control_characters_are_visible():
    r = CodeReaderTool().run(scene("DataMatrix", 5, text="A\x1dB"))
    assert r["text"] == "A<GS>B"


def test_inverted_and_uint16():
    assert CodeReaderTool().run(scene("QRCode", 5, invert=True))["text"] == LABEL_SERIAL
    assert CodeReaderTool().run(scene("QRCode", 5).astype(np.uint16) * 16)["text"] == LABEL_SERIAL


def test_scratch_uses_up_error_correction():
    roi = RectROI(130, 225, 100, 100)
    clean, scratched, dead = (CodeReaderTool(formats="DataMatrix").run(make_label(scratch=s), roi) for s in (0, 4, 17))
    assert clean["uec"] == 1.0 and 0 <= scratched["uec"] < 0.6 and scratched["text"] == LABEL_SERIAL and dead["text"] == ""


def test_missing_library_only_breaks_this_tool(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "zxingcpp", None)
    r = CodeReaderTool().run(np.zeros((50, 50), np.uint8))
    assert not r.success and "pip install zxing-cpp" in r.message


def test_json_round_trip():
    t = CodeReaderTool(formats="QR", pattern="AB#", expected_count=2, robust=False)
    assert Tool.from_dict(t.to_dict()).get_params() == t.get_params()


# --- mẫu chuỗi ---
@pytest.mark.parametrize("pattern,good,bad", [
    ("SN-##@#####", ["SN-24A01234"], ["SN-2401234", "SN-24A0123", "SN-24a01234", "xSN-24A01234"]),
    ("A*", ["A", "A\n9"], ["BA"]), ("a.c", ["a.c"], ["abc"]), (r"\##", ["#5"], ["55"]), ("??", ["x9"], ["x"]), ("#", ["7"], ["٣"])])
def test_text_rule(pattern, good, bad):
    rule = compile_rule(pattern)
    assert all(rule.matches(t) for t in good) and not any(rule.matches(t) for t in bad)


def test_bad_pattern_is_refused_when_set():
    with pytest.raises(ValueError, match="kết thúc"):
        CodeReaderTool(pattern="AB\\")
    with pytest.raises(ValueError, match="chuỗi"):
        CodeReaderTool(pattern=5)
