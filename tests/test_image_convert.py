"""Buổi 26: ImageConvert (Bayer ↔ xám), file RAW + cấu hình .json, bước đổi ảnh trong job."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.synthetic import BAYER_GAINS, bayer_pipeline, make_bayer, make_plate, make_slanted_edge, plate_gauge_pipeline, slanted_edge_mtf
from vision_toolkit.core import RectROI, RotatedRectROI, job_edit, run_batch
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI, Pipeline, ToolStep
from vision_toolkit.core.terminals import IMAGE_NODE, job_graph
from vision_toolkit.io.image_source import FolderSource, load_gray
from vision_toolkit.io.job_config import load_job
from vision_toolkit.io.raw_file import (RawConfig, config_places, load_raw, load_raw_gray, pack, save_gray_as_raw, save_raw, unpack)
from vision_toolkit.io.raw_names import parse
from vision_toolkit.tools import HistogramTool, ImageConvertTool, MtfSfrTool
from vision_toolkit.tools.image_convert import METHODS, PATTERNS, TO_BAYER, bayer_to_gray, demosaic, gray_to_bayer

ROOT = Path(__file__).resolve().parents[1]
BAYER, JOBS = ROOT / "samples" / "bayer", ROOT / "vision_toolkit" / "jobs"
GAINS = dict(gain_r=BAYER_GAINS[0], gain_b=BAYER_GAINS[1])


def mosaic_of(rgb: dict, pattern: str) -> np.ndarray:
    out = np.zeros(next(iter(rgb.values())).shape)
    for i, c in enumerate(pattern):
        out[i // 2::2, i % 2::2] = rgb[c][i // 2::2, i % 2::2]
    return out


# --- thuật toán ----------------------------------------------------------------------------------

@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("method", ["edge_aware", "bilinear"])
def test_flat_color_is_exact_everywhere_even_at_the_border(pattern, method):
    rgb = {"R": np.full((12, 16), 200.0), "G": np.full((12, 16), 90.0), "B": np.full((12, 16), 30.0)}
    got = demosaic(mosaic_of(rgb, pattern), pattern, method)
    for c in "RGB":
        assert np.allclose(got[c], rgb[c][0, 0], atol=1e-3)
    gray, info = bayer_to_gray(mosaic_of(rgb, pattern).astype(np.uint8), pattern, method=method)
    assert np.all(gray == round(0.299 * 200 + 0.587 * 90 + 0.114 * 30))
    assert (info["mean_r"], info["mean_g"], info["mean_b"]) == pytest.approx((200, 90, 30)) and info["green_mismatch"] == 0


@pytest.mark.parametrize("pattern", PATTERNS)
def test_same_layout_as_opencv(pattern):
    """OpenCV đặt tên kiểu Bayer theo ô 2×2 lệch một pixel: RGGB ở đây là BayerBG bên đó. So vùng phẳng có màu để chắc chắn không lộn R với B."""
    code = {"RGGB": cv2.COLOR_BayerRGGB2BGR, "BGGR": cv2.COLOR_BayerBGGR2BGR, "GBRG": cv2.COLOR_BayerGBRG2BGR, "GRBG": cv2.COLOR_BayerGRBG2BGR}[pattern]
    yy, xx = np.mgrid[0:40, 0:60]
    rgb = {"R": 200 - xx, "G": 60 + yy, "B": 20 + xx}
    m = mosaic_of(rgb, pattern).astype(np.uint8)
    theirs, ours = cv2.cvtColor(m, code), demosaic(m, pattern, "bilinear")
    for i, c in enumerate("BGR"):
        assert np.abs(theirs[4:-4, 4:-4, i] - ours[c][4:-4, 4:-4]).max() <= 1.01


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("bits", [None, 10, 12])
def test_gray_to_bayer_and_back(pattern, bits):
    gray = np.random.default_rng(1).integers(0, 256, (20, 30)).astype(np.uint8)
    bayer, _ = gray_to_bayer(gray, pattern, bits=bits, black_level=5, **GAINS)
    assert bayer.dtype == (np.uint8 if bits is None else np.uint16) and bayer.max() < 1 << (bits or 8)
    back, _ = bayer_to_gray(bayer, pattern, method="neutral", bits=bits, black_level=5, **GAINS)
    assert np.abs(back.astype(int) - gray).max() <= (1 if bits is None else 0)        # 8 bit: chia hệ số rồi làm tròn mất tới 1 mức


def test_gray_to_bayer_does_not_invent_color():
    bayer, _ = gray_to_bayer(np.full((8, 8), 100, np.uint8), "RGGB")
    assert np.all(bayer == 100)


def test_edge_aware_keeps_sharpness_and_bilinear_does_not():
    f = np.linspace(0.01, 1, 4000)
    true = f[np.argmax(slanted_edge_mtf(f, 0.7, 5) < 0.5)]
    shot = make_bayer(make_slanted_edge(5, width=200, height=160, blur=0.7, noise=0), "GRBG", 12, 256, noise=0.5, colored=False)
    got = {}
    for m in METHODS:
        img = ImageConvertTool(pattern="GRBG", method=m, bits=12, black_level=256, gray_bits=16, **GAINS).run(shot).image
        got[m] = MtfSfrTool().run(img, RotatedRectROI(99.5, 79.5, 70, 100, 0))["mtf50"] / true
    assert got["edge_aware"] == pytest.approx(1, abs=0.03) and got["neutral"] == pytest.approx(1, abs=0.03)
    assert got["bilinear"] < 0.85


def test_wrong_pattern_is_flagged_when_greens_move():
    shot = make_bayer(make_plate(noise=0))
    assert not ImageConvertTool(pattern="RGGB").run(shot).message
    assert "kiểu Bayer" in ImageConvertTool(pattern="GRBG").run(shot).message
    assert not ImageConvertTool(pattern="BGGR").run(shot).message                      # lộn R với B: không phát hiện được, đã ghi trong báo cáo


@pytest.mark.parametrize("params, image, why", [
    ({"bits": 10}, np.full((8, 8), 200, np.uint8), "không thể chứa"),
    ({"bits": 10}, np.full((8, 8), 1024, np.uint16), "vượt mức trắng"),
    ({}, np.zeros((2, 2), np.uint8), "4×4"),
])
def test_bad_input_is_an_error(params, image, why):
    r = ImageConvertTool(**params).run(image)
    assert not r.success and r.image is None and why in r.message


def test_bad_params_and_roi():
    with pytest.raises(ValueError, match="Mức đen"):
        ImageConvertTool(bits=10, black_level=1023)
    assert "không nhận ROI" in ImageConvertTool().run(np.zeros((8, 8), np.uint8), RectROI(0, 0, 4, 4)).message


def test_clipped_pixels_are_counted():
    img = np.zeros((10, 10), np.uint8)
    img[0, :5] = 255
    assert ImageConvertTool().run(img)["clipped_pct"] == 5
    r = ImageConvertTool(direction=TO_BAYER, gain_r=0.5).run(np.full((10, 10), 200, np.uint8))
    assert r["clipped_pct"] == 25 and r.image.max() == 255


# --- file RAW ------------------------------------------------------------------------------------

LAYOUTS = [dict(bits=8), dict(bits=8, stride=20, offset=3), *(dict(bits=b, align=a, endian=e, offset=7, stride=40) for b in (10, 12, 14, 16)
           for a in ("low", "high") for e in ("little", "big")), *(dict(bits=b, packing="mipi", stride=s) for b in (10, 12, 14) for s in (0, 50))]


@pytest.mark.parametrize("layout", LAYOUTS, ids=str)
def test_raw_round_trip(layout, tmp_path):
    c = RawConfig(16, 6, pattern="GBRG", **layout)
    img = np.random.default_rng(2).integers(0, 1 << c.bits, (6, 16)).astype(np.uint8 if c.bits == 8 else np.uint16)
    save_raw(tmp_path / "ảnh.raw", img, c)
    got, c2 = load_raw(tmp_path / "ảnh.raw")
    assert np.array_equal(got, img) and got.dtype == img.dtype and c2 == c


def test_known_bytes():
    """So với cách xếp byte ghi trong chuẩn MIPI CSI-2, không chỉ với chính hàm pack của mình."""
    c10 = RawConfig(4, 4, 10, "MONO", "mipi")
    row = bytes([0xFF, 0x00, 0x80, 0x01, 0b11_10_01_00])
    assert unpack(row * 4, c10)[0].tolist() == [0x3FC, 0x001, 0x202, 0x007]
    c12 = RawConfig(4, 4, 12, "MONO", "mipi")
    assert unpack(bytes([0xAB, 0x12, 0x3C] * 2) * 4, c12)[0].tolist() == [0xABC, 0x123] * 2
    c14 = RawConfig(4, 4, 14, "MONO", "mipi")
    # P1 = 0x3FFF, còn lại 0: byte 5 giữ 2 bit thấp của P1 ở bit 7..6, byte 6 giữ 4 bit kế ở bit 3..0
    assert unpack(bytes([0, 0xFF, 0, 0, 0xC0, 0x0F, 0]) * 4, c14)[0].tolist() == [0, 0x3FFF, 0, 0]
    le = RawConfig(4, 4, 10, "MONO")
    assert unpack(bytes([0x01, 0x02] * 4) * 4, le)[0, 0] == 0x201
    assert unpack(bytes([0x02, 0x01] * 4) * 4, RawConfig(4, 4, 10, "MONO", endian="big"))[0, 0] == 0x201


def test_config_accepts_other_names_and_reports_unknown_ones():
    c = RawConfig.from_dict({"ImageWidth": 640, "image-height": "480", "Bit_Depth": 10.0, "BayerPattern": "grbg", "sensor": "x"})
    assert (c.width, c.height, c.bits, c.pattern, c.unused) == (640, 480, 10, "GRBG", ("sensor",))


@pytest.mark.parametrize("change, why", [
    ({"width": None}, "thiếu width"), ({"pattern": None}, "thiếu pattern"), ({"pattern": "RGBG"}, "RGBG"), ({"bits": 7}, "8 tới 16"),
    ({"bits": "mười"}, "số nguyên"), ({"width": 15}, "chẵn"), ({"packing": "mipi", "bits": 16}, "mipi"), ({"packing": "mipi", "width": 18, "bits": 10}, "chia hết"),
    ({"stride": 3}, "stride"), ({"black_level": 5000}, "Mức đen"), ({"gain_r": 0}, "gain_r"), ({"w": 999}, "khác nhau"), ({"method": "đẹp"}, "method"),
])
def test_bad_config_says_what_is_wrong(change, why):
    d = {"width": 16, "height": 8, "bits": 10, "pattern": "RGGB", **change}
    with pytest.raises(ValueError, match=why):
        RawConfig.from_dict({k: v for k, v in d.items() if v is not None})


def test_size_must_match_exactly(tmp_path):
    save_raw(tmp_path / "a.raw", np.zeros((8, 16), np.uint16), RawConfig(16, 8, 10, "RGGB"))
    for data in (b"", bytes(255), bytes(257)):
        (tmp_path / "a.raw").write_bytes(data)
        with pytest.raises(ValueError, match="256 byte"):
            load_gray(tmp_path / "a.raw")


def test_config_lookup_order(tmp_path):
    raw = tmp_path / "a.raw"
    raw.write_bytes(bytes(range(64)))
    with pytest.raises(ValueError, match="raw_config.json"):
        load_gray(raw)
    for i, place in enumerate(reversed(config_places(raw))):           # chung cho cả thư mục ← a.raw.json ← a.json
        place.write_text(json.dumps({"width": 8, "height": 8, "bits": 8, "pattern": PATTERNS[i]}), encoding="utf-8-sig")
        assert load_raw(raw)[1].pattern == PATTERNS[i]
    (tmp_path / "a.json").write_text("{hỏng", encoding="utf-8")
    with pytest.raises(ValueError, match="a.json"):                     # file riêng hỏng thì báo, không âm thầm lấy file chung
        load_gray(raw)


def test_save_raw_never_overwrites_another_json(tmp_path):
    (tmp_path / "job.json").write_text('{"format": "vision_toolkit.pipeline"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Đặt tên khác"):
        save_raw(tmp_path / "job.raw", np.zeros((4, 4), np.uint8), RawConfig(4, 4, 8, "RGGB"))
    assert not (tmp_path / "job.raw").exists() and "pipeline" in (tmp_path / "job.json").read_text(encoding="utf-8")


def test_gray_to_raw_file_and_back(tmp_path):
    gray = make_plate(noise=0)[:64, :64]
    c = RawConfig(64, 64, 10, "BGGR", "mipi", black_level=64, method="neutral", **GAINS)
    save_gray_as_raw(tmp_path / "a.raw", gray, c)
    assert np.array_equal(load_raw_gray(tmp_path / "a.raw"), gray)
    mono = RawConfig(64, 64, 12, "MONO", black_level=100)
    save_gray_as_raw(tmp_path / "m.raw", gray, mono)
    assert np.array_equal(load_raw_gray(tmp_path / "m.raw"), gray)
    with pytest.raises(ValueError, match="khác cỡ"):
        pack(gray[:32], c)


# --- trong job -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sample():
    return load_job(JOBS / "buoi26_anh_bayer.json").pipeline


@pytest.mark.parametrize("name", list(json.loads((BAYER / "ground_truth.json").read_text(encoding="utf-8"))))
def test_sample_job(sample, name):
    truth = json.loads((BAYER / "ground_truth.json").read_text(encoding="utf-8"))[name]
    res = sample.run(load_gray(BAYER / f"{name}.png"))
    assert res.verdict == truth["verdict"]
    if name != "loi_mat_dau_F":
        assert res["g_rong_ranh"]["measured"] == pytest.approx(truth.get("slot_width", 24), abs=0.05)


def test_without_the_step_the_same_image_fails():
    """Lý do tool này tồn tại: job buổi 12 chạy thẳng trên ảnh Bayer thì báo hỏng oan."""
    assert load_job(JOBS / "buoi12_do_luong.json").pipeline.run(load_gray(BAYER / "train.png")).verdict == KHONG_DAT


def test_raw_folder_runs_with_a_plain_gray_job():
    got = {}
    run_batch(load_job(JOBS / "buoi12_do_luong.json").pipeline, FolderSource(BAYER / "raw"), lambda item, image: got.update({item.name: item.verdict}))
    assert got == {"train.raw": DAT, "loi_ranh_27.raw": KHONG_DAT}


def test_raw_is_never_converted_twice(sample):
    got = []
    run_batch(sample, FolderSource(BAYER / "raw"), lambda item, image: got.append((item.verdict, item.reasons)))
    assert [v for v, _ in got] == [LOI, LOI] and len(got[0][1]) == 1 and "đổi hai lần" in got[0][1][0]


def hist_job(*steps) -> Pipeline:
    return Pipeline("t", [ToolStep("tren", HistogramTool()), *steps, ToolStep("duoi", HistogramTool())])


def test_steps_above_see_the_old_image_and_steps_below_the_new_one():
    img = make_bayer(np.full((40, 40), 190.0), noise=0)
    job = hist_job(ToolStep("doi", ImageConvertTool(**GAINS)))
    res = job.run(img)
    assert res["tren"]["std"] > 10 and res["duoi"]["std"] == 0
    assert res.image is res["doi"].image and res.steps["tren"].image is img and res.steps["duoi"].image is res.image
    g = job_graph(job)
    assert g.into("tren", "image").src == g.into("doi", "image").src == IMAGE_NODE and g.into("duoi", "image").src == "doi"
    assert hist_job().run(img).image is img


def test_failed_conversion_skips_what_depends_on_it():
    res = hist_job(ToolStep("doi", ImageConvertTool(bits=10))).run(np.full((8, 8), 2000, np.uint16))
    assert [res.steps[n].status for n in ("tren", "doi", "duoi")] == ["OK", LOI, "BỎ QUA"] and res.image is None and res.verdict == LOI


def test_same_direction_twice_is_refused_but_there_and_back_is_fine():
    a, b = ToolStep("a", ImageConvertTool()), ToolStep("b", ImageConvertTool())
    with pytest.raises(ValueError, match="cùng chiều"):
        Pipeline("t", [a, b])
    back = ToolStep("ve_bayer", ImageConvertTool(direction=TO_BAYER))
    assert Pipeline("t", [back, a]).run(np.full((8, 8), 77, np.uint8)).image[4, 4] == 77


def test_job_file_round_trip_and_version(sample):
    d = json.loads(json.dumps(sample.to_dict()))
    assert d["version"] == 8 and Pipeline.from_dict(d).to_dict() == d
    plain = load_job(JOBS / "buoi12_do_luong.json").pipeline
    assert plain.to_dict()["version"] == 2


def test_fixtures_forget_their_pose_whenever_the_image_changes(sample):
    train = load_gray(BAYER / "train.png")

    def fresh():
        p = Pipeline.from_dict(sample.to_dict())
        assert p.trained
        return p
    fixtures = [s.name for s in sample.steps if hasattr(s, "axis_length")]
    p = fresh()
    assert job_edit.replace_tool(p, "doi_anh", ImageConvertTool(method="green", **GAINS), None) == fixtures
    assert p.train_missing(train) == {} and p.run(train).verdict == DAT
    p = fresh()
    job_edit.remove_step(p, "doi_anh")
    assert p.untrained() == fixtures
    p = fresh()
    job_edit.move_step(p, "doi_anh", len(p.steps) - 1)                  # tụt xuống cuối: mọi tool lại nhìn ảnh Bayer
    assert p.untrained() == fixtures
    p = fresh()
    job_edit.rename_step(p, "doi_anh", "bayer")
    assert p.trained
    p = plate_gauge_pipeline(make_plate())
    job_edit.insert_step(p, ToolStep("doi", ImageConvertTool()), 0)
    assert p.untrained() == fixtures


def test_wire_and_code_rules(sample):
    p = Pipeline.from_dict(sample.to_dict())
    assert "ImageConvert gần nhất" in job_edit.connect_error(p, "doi_anh", "image", "lo_trai", "image")
    with pytest.raises(ValueError, match="không có chỗ viết code"):
        job_edit.set_code(p, "doi_anh", None)


def test_overlay_is_drawn_on_the_converted_image(sample, tmp_path):
    from vision_toolkit.core.batch import BatchItem
    from vision_toolkit.io.result_logger import ResultLogger
    img = load_gray(BAYER / "train.png")
    with ResultLogger(tmp_path, sample, overlays="tat_ca") as log:
        log.add(BatchItem(1, "train.png", result=sample.run(img)), img)
    got = cv2.imread(str(next((tmp_path / "overlay").glob("*.png"))))
    flat = got[5:25, 300:340, 0].astype(float)                          # nền, xa mọi nét vẽ
    assert flat.std() < 3 < img[5:25, 300:340].astype(float).std()


def _rounded(x):
    """Số thực làm tròn 9 chữ số: tư thế train tính trên Windows và Linux lệch nhau cỡ 1e-14."""
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rounded(v) for v in x]
    return round(x, 9) if isinstance(x, float) else x


def test_bayer_pipeline_builder_matches_the_sample(sample):
    assert _rounded(bayer_pipeline(load_gray(BAYER / "train.png")).to_dict()["steps"]) == _rounded(sample.to_dict()["steps"])


# --- bảng tên trường riêng (tên và số dưới đây là bịa) ---------------------------------------------

MY_NAMES = {"nhom": "khung_anh",
            "ten": {"kieu": "pattern", "so_cot": "width", "so_hang": "height", "bit_chua": "bits", "kieu_so": "container", "thu_tu": "endian",
                    "bo_dau": "offset", "bo_cuoi": "tail", "dich_bit": "shift", "den": "black_level", "la_raw": {"phai_la": 1},
                    "vung": {"bo_qua": [1, 1, "$width", "$height"]}, "ten_cu": {"bo_qua": ""}, "buoc": {"bo_qua": "$width"}},
            "gia_tri": {"endian": {"nho-truoc": "little", "lon-truoc": "big"}}}


@pytest.fixture
def my_names(tmp_path, monkeypatch):
    f = tmp_path / "ten.json"
    f.write_text(json.dumps(MY_NAMES), encoding="utf-8")
    monkeypatch.setenv("VISION_RAW_NAMES", str(f))
    return f


@pytest.mark.parametrize("c", [
    RawConfig(16, 8, 12, "BGGR", align="high", black_level=30, offset=5, tail=9), RawConfig(16, 8, 10, "GRBG", endian="big", tail=1, gain_r=1.5),
    RawConfig(16, 8, 8, "MONO"), RawConfig(16, 8, 16, "RGGB", stride=40), RawConfig(16, 8, 10, "GBRG", "mipi", black_level=7)], ids=lambda c: f"{c.bits}-{c.packing}")
def test_user_names_round_trip(my_names, tmp_path, c):
    img = np.random.default_rng(1).integers(0, 1 << c.bits, (8, 16)).astype(np.uint8 if c.bits == 8 else np.uint16)
    _, side = save_raw(tmp_path / "a.raw", img, c)
    d = json.loads(side.read_text(encoding="utf-8"))["khung_anh"]
    assert list(d)[:len(MY_NAMES["ten"])] == list(MY_NAMES["ten"]) and d["vung"] == [1, 1, 16, 8] and d["la_raw"] == 1 and d["buoc"] == 16
    got, c2 = load_raw(tmp_path / "a.raw")
    assert np.array_equal(got, img) and c2 == c


def test_shift_by_hand(my_names, tmp_path):
    """16 bit chứa, dịch 6: số trong file là giá trị 10 bit × 64."""
    (tmp_path / "a.raw").write_bytes(np.full((4, 4), 0x123 << 6, "<u2").tobytes() + bytes(3))
    # chép tay: thiếu ngoặc kép, thiếu dấu phẩy
    (tmp_path / "a.json").write_text('khung_anh:\n{\n\tkieu: BGGR,\n\tso_cot: 4,\n\tso_hang: 4,\n\tbit_chua: 16,\n\tkieu_so: uint16,\n\tthu_tu: nho-truoc\n\tbo_cuoi: 3,\n'
                                     '\tdich_bit: 6\n\tden: 20,\n\tla_raw: 1,\n\tvung: [1,1,4,4],\n\tten_cu: ""\n}\n', encoding="utf-8")
    img, c = load_raw(tmp_path / "a.raw")
    assert (img == 0x123).all() and (c.bits, c.align, c.black_level, c.unused, c.note) == (10, "high", 20, (), "")
    (tmp_path / "a.raw").write_bytes(np.full((4, 4), 0x0123, "<u2").tobytes() + bytes(3))
    assert "bit thấp có dữ liệu" in load_raw(tmp_path / "a.raw")[1].note


def test_user_names_refuse_what_is_not_supported(my_names):
    d = {"kieu": "RGGB", "so_cot": 8, "so_hang": 8, "bit_chua": 16}
    assert RawConfig.from_dict({"gi_cung_duoc": d}).bits == 16
    for change, why in (({"la_raw": 0}, "la_raw"), ({"dich_bit": 9}, "8 tới 16"), ({"bit_chua": 10, "dich_bit": 4}, "không khớp"), ({"kieu_so": "uint8"}, "uint16")):
        with pytest.raises(ValueError, match=why):
            RawConfig.from_dict({**d, **change})
    my_names.write_text('{"ten": {"a": "khong_co"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="khong_co"):
        RawConfig.from_dict(d)
    my_names.write_text("{hỏng", encoding="utf-8")
    with pytest.raises(ValueError, match="hỏng"):
        RawConfig.from_dict(d)


def test_hand_written_config_still_rejects_nonsense():
    assert parse("{\n width: 8,\n}") == {"width": 8}
    for bad in ("{hỏng", "", "{\n width 8\n}", "{\n width: 8\n width: 9\n}", "{\n roi: [1, 2\n}"):
        with pytest.raises(ValueError):
            parse(bad)
