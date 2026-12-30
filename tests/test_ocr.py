"""Ocr (buổi 24): tách ký tự, dạy font, đọc, và nhất là KHÔNG đọc bừa."""
import cv2
import numpy as np
import pytest

from tests.synthetic import FONT_LINES, font_rois, make_font_sheet, make_label, taught_font
from vision_toolkit.core.roi import RectROI, RotatedRectROI
from vision_toolkit.core.tool import Tool
from vision_toolkit.tools.ocr import OcrTool, classify, conflicts, ink_image, segment

SHEET = make_font_sheet()
FONT = taught_font([make_font_sheet(k) for k in range(3)])
ROI = RectROI(223, 189, 294, 52)          # dòng số sê-ri trên nhãn ở tư thế train


def read(img, roi=ROI, font=FONT, **params):
    return OcrTool(font, **params).run(img, roi)


@pytest.mark.parametrize("text", ["VT24A00187", "BO80S5Z2QG", "HNM1IL7TJW", "CDEFKPRUXY"])
def test_reads_every_character(text):
    r = read(make_label(code=text, seed=7))
    assert r.passed and r["text"] == text, r.message
    assert r["worst_score"] > 0.95


@pytest.mark.parametrize("angle", [-35, 12, 180])
def test_rotated_line(angle):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    r = read(make_label((320, 240, angle)), RotatedRectROI(320 + 50 * c + 25 * s, 240 + 50 * s - 25 * c, 294, 52, angle))
    assert r["text"] == "VT24A00187" and r.pose.angle_deg == pytest.approx(angle)
    first, last = r["chars"][0], r["chars"][-1]
    assert np.degrees(np.arctan2(last["y"] - first["y"], last["x"] - first["x"])) % 360 == pytest.approx(angle % 360, abs=1)


@pytest.mark.parametrize("kw", [{"grad": 1.0}, {"noise": 8.0}, {"blur": 1.2}, {"dark": 100.0, "light": 150.0}])
def test_poor_images(kw):
    r = read(make_label(**kw))
    assert r["text"] == "VT24A00187", r.message


def test_light_on_dark_and_uint16():
    assert read(255 - make_label(), polarity="light")["text"] == "VT24A00187"
    assert read(make_label().astype(np.uint16) * 16)["text"] == "VT24A00187"


def test_unsure_is_never_guessed():
    """Chữ nhòe, chữ chưa dạy, chữ nằm giữa 8 và B: ghi ?, không đạt."""
    smudged = read(make_label(smudge=6))
    assert smudged.passed is False and smudged["text"][6] == "?" and smudged["n_unread"] == 1
    no_w = tuple(g for g in FONT if g.char != "W")
    assert read(make_label(code="WWT4A00187"), font=no_w)["text"][:2] == "??"
    eight, b = (next(g.image for g in FONT if g.char == c).astype(int) for c in "8B")
    half, sure = classify([((eight + b) // 2).astype(np.uint8), eight.astype(np.uint8)], FONT)
    assert {half["best"], half["second"]} == {"8", "B"} and half["margin"] < 0.15 and sure["margin"] > 0.95


def test_pattern_limits_choices_but_does_not_hide_a_wrong_print():
    img = make_label(code="VT24A00B87")
    assert read(img)["text"] == "VT24A00B87"
    r = read(img, pattern="VT##@#####")
    assert r.passed is False and r["text"][7] == "?" and "giống B" in r["chars"][7]["why"]
    ok = read(make_label(), pattern="VT##@#####")
    assert ok.passed and all(c["second"] in "0123456789" for c in ok["chars"][5:])


def test_missing_character_needs_the_pattern():
    img = make_label(skip=(9,))
    assert read(img).passed                                        # không có mẫu chuỗi thì không biết là thiếu
    r = read(img, pattern="VT##@#####")
    assert r.passed is False and "không khớp" in r.message


def test_blank_and_untaught():
    blank = np.clip(np.random.default_rng(0).normal(200, 3, (100, 400)), 0, 255).astype(np.uint8)
    r = read(blank, RectROI(5, 5, 390, 90))
    assert r.passed is False and r["count"] == 0 and "Không thấy chữ" in r.message
    r = read(make_label(), font=())
    assert r.passed is False and r["count"] == 10 and r["text"] == "?" * 10 and "Chưa dạy" in r.message


def test_untaught_lookalike_needs_the_pattern():
    """Giới hạn đã biết: không đặt mẫu chuỗi thì ký tự chưa dạy có thể đọc thành chữ gần giống. Đặt mẫu thì bị chặn."""
    tool = lambda p: OcrTool(tuple(g for g in FONT if g.char != "8"), pattern=p)          # noqa: E731
    roi = RectROI(223, 189, 294, 52)
    assert tool("").run(make_label(), roi)["text"] == "VT24A001B7"
    r = tool("VT##@#####").run(make_label(), roi)
    assert r["text"] == "VT24A001?7" and not r.passed


def cut_roi():
    """ROI cắt ngang ký tự cuối."""
    return RectROI(223, 189, int(read(make_label())["chars"][-1]["x"]) + 3 - 223, 52)


def test_character_cut_by_the_roi_is_not_trusted():
    r = read(make_label(), cut_roi())
    assert r.passed is False and r["chars"][-1]["why"] == "chạm mép ROI"


def test_teach_refuses_a_wrong_count_and_keeps_the_old_font():
    t = OcrTool(FONT[:3])
    with pytest.raises(ValueError, match="Tách được 10 ký tự nhưng bạn gõ 9"):
        t.teach(SHEET, font_rois()[0], "012345678")
    with pytest.raises(ValueError, match="Gõ đúng"):
        t.teach(SHEET, font_rois()[0], "  ")
    with pytest.raises(ValueError, match="chạm mép"):
        t.teach(make_label(), cut_roi(), "VT24A00187")
    assert len(t.font) == 3


def test_teaching_twice_adds_nothing_and_new_look_adds():
    t = OcrTool(FONT)
    assert len(t.teach(SHEET, font_rois()[0], FONT_LINES[0])) == len(FONT)
    blurred = cv2.GaussianBlur(SHEET, (0, 0), 2.0)
    assert len(t.teach(blurred, font_rois()[0], FONT_LINES[0])) > len(FONT)


def test_conflicts_name_the_hard_pairs():
    pairs = {frozenset(p[:2]) for p in conflicts(FONT)}
    assert frozenset("8B") in pairs and frozenset("A7") not in pairs


def test_font_survives_json():
    t = OcrTool(FONT, pattern="VT*", max_width=40)
    back = Tool.from_dict(t.to_dict())
    assert back.get_params() == t.get_params() and [g.char for g in back.font] == [g.char for g in FONT]
    assert all((a.image == b.image).all() for a, b in zip(back.font, FONT))
    assert back.run(make_label(), ROI)["text"] == "VT24A00187"
    broken = t.to_dict()
    broken["state"]["chars"] = broken["state"]["chars"][1:]
    with pytest.raises(ValueError, match="hỏng"):
        Tool.from_dict(broken)


def bars(spans, h=40, w=120, y=(10, 30)):
    ink = np.zeros((h, w), np.float32)
    for x0, x1 in spans:
        ink[y[0]:y[1], x0:x1] = 100
    return ink


def test_segment_merges_dots_splits_touching_and_marks_cut():
    ink = bars([(20, 24)], y=(16, 30))
    ink[10:13, 20:24] = 100                                       # chữ i: thân và dấu chấm
    assert [(s.x0, s.y0, s.y1) for s in segment(ink, 50)] == [(20, 10, 30)]
    joined = bars([(20, 34), (34, 36), (36, 50)])
    joined[10:30, 34:36] = 60                                      # hai chữ dính bằng một dải nhạt
    assert len(segment(joined, 50)) == 1
    assert [(s.x0, s.x1) for s in segment(joined, 50, max_width=20)] == [(20, 34), (34, 50)]
    assert [s.cut for s in segment(bars([(0, 8), (20, 28)]), 50)] == [True, False]


def dots(text_mask, pitch=5):
    """Chữ chấm: mỗi điểm của ma trận 7×n thành một chấm tròn rời nhau."""
    h, w = text_mask.shape
    img = np.full((h * pitch + 30, w * pitch + 30), 200, np.uint8)
    for y, x in zip(*np.nonzero(text_mask)):
        cv2.circle(img, (15 + x * pitch, 15 + y * pitch), 1, 40, -1)
    return img


def test_dot_print_needs_join():
    one = np.array([[0, 1, 0], [1, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [1, 1, 1]])
    zero = np.array([[1, 1, 1], [1, 0, 1], [1, 0, 1], [1, 0, 1], [1, 0, 1], [1, 0, 1], [1, 1, 1]])
    gap = np.zeros((7, 2), int)
    img = dots(np.hstack([one, gap, zero, gap, one, gap, zero]))
    roi = RectROI(2, 2, img.shape[1] - 4, img.shape[0] - 4)
    assert OcrTool(join=0).run(img, roi)["count"] != 4
    t = OcrTool(join=2)
    font = t.teach(img, roi, "1010")
    assert OcrTool(font, join=2).run(img, roi)["text"] == "1010"


def test_flatten_removes_a_light_gradient():
    line = np.full((50, 300), 200.0) * np.linspace(0.4, 1.0, 300)
    line[18:32, 40:44] *= 0.4
    line[18:32, 250:254] *= 0.4
    ink = ink_image(line.astype(np.uint8), "dark")
    assert abs(float(np.median(ink[:, :30]))) < 3 and abs(float(np.median(ink[:, -30:]))) < 3
    assert len(OcrTool().run(line.astype(np.uint8), RectROI(1, 1, 298, 48))["chars"]) == 2
