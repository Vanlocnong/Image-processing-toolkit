"""Buổi 10: chuẩn hóa Tool (Param, set/get, to_dict/from_dict) + lưu/nạp file Tool + ROI."""
import json

import numpy as np
import pytest

from tests.synthetic import make_bars, make_blobs
from vision_toolkit.core import (AnnulusROI, CircleROI, Param, PolygonROI, RectROI, RotatedRectROI, Tool,
                                 jsonable)
from vision_toolkit.io.tool_file import load_tool, save_tool, tool_from_dict, tool_to_dict
from vision_toolkit.tools import (BlobTool, CaliperTool, CircleFinderTool, HistogramTool, LineFinderTool,
                                  MtfSfrTool, PatternMatchTool)

TPL = (np.arange(20 * 16).reshape(16, 20) % 251).astype(np.uint8)


def make(cls, **kw):
    return cls(template=TPL, **kw) if cls is PatternMatchTool else cls(**kw)


ALL = [CaliperTool, BlobTool, HistogramTool, LineFinderTool, CircleFinderTool, PatternMatchTool, MtfSfrTool]


# --- Param ---------------------------------------------------------------------------------------

def test_param_coerces_values_from_gui_and_json():
    conn = Param("c", "choice", 8, choices=(8, 4))
    assert conn.validate("4") == 4 and isinstance(conn.validate("4"), int)    # ô chọn GUI trả chữ
    n = Param("n", "int", 3, minimum=1, maximum=10)
    assert n.validate(5.0) == 5 and isinstance(n.validate(5.0), int)          # JSON có thể trả 5.0
    assert Param("f", "float", 1.0).validate(2) == 2.0
    assert Param("b", "bool", False).validate(1) is True


@pytest.mark.parametrize("value", [5.5, True, "abc", float("nan"), 0, 11, None])
def test_param_rejects_bad_numbers(value):
    with pytest.raises(ValueError, match="n "):
        Param("n", "int", 3, minimum=1, maximum=10).validate(value)


def test_optional_param_minimum_means_none():
    p = Param("max_edges", "int", None, minimum=0, maximum=100, optional=True)
    assert p.validate(None) is None and p.validate(1) == 1
    with pytest.raises(ValueError, match="> 0"):
        p.validate(0)                     # 0 là "chỗ của None" trên GUI, không phải giá trị thật


def test_bad_declaration_fails_at_import_time():
    with pytest.raises(ValueError):
        Param("x", "float", -1.0, minimum=0)          # mặc định nằm ngoài khoảng
    with pytest.raises(ValueError):
        Param("x", "date", "a")
    with pytest.raises(ValueError):
        Param("x", "text", 5)


# --- Tool chuẩn hóa ------------------------------------------------------------------------------

def test_every_tool_is_registered_and_defaults_are_valid():
    for cls in ALL:
        assert Tool._registry[cls.name] is cls
        t = make(cls)
        assert t.get_params() == cls.defaults()
    assert "_FinderBase" not in Tool._registry and "Tool" not in Tool._registry


@pytest.mark.parametrize("cls", ALL)
def test_to_dict_from_dict_round_trip_through_json(cls):
    t = make(cls)
    t2 = Tool.from_dict(json.loads(json.dumps(t.to_dict())))
    assert type(t2) is cls and t2.get_params() == t.get_params()
    if cls is PatternMatchTool:
        assert np.array_equal(t2.template, TPL)


def test_unknown_or_positional_params_are_rejected():
    with pytest.raises(TypeError, match="filter_sigmaa"):
        CaliperTool(filter_sigmaa=2)
    with pytest.raises(TypeError):
        BlobTool("dark")                  # buổi 10: chỉ nhận theo tên


def test_set_params_is_all_or_nothing():
    t = PatternMatchTool(TPL, angle_min=-10, angle_max=10)
    with pytest.raises(ValueError, match="angle_max"):
        t.set_params(angle_min=20)        # 20 > angle_max: kiểm tra chéo trong _configure
    assert t.angle_min == -10 and t.angle_max == 10 and t.rotates
    with pytest.raises(ValueError):
        t.set_params(min_score=0.5, max_results=0)    # một giá trị sai ⇒ không giá trị nào được áp dụng
    assert t.min_score == 0.7


def test_set_params_rebuilds_derived_state():
    f = LineFinderTool()
    f.set_params(filter_sigma=2.5, polarity="light_to_dark")
    assert f._caliper.filter_sigma == 2.5 and f._caliper.polarity == "light_to_dark"
    p = PatternMatchTool(TPL)
    assert p.min_distance is None and p._min_distance == 8            # tự động = nửa cạnh ngắn (16/2)
    p.set_params(min_distance=30)
    assert p._min_distance == 30


def test_two_tools_do_not_share_params():
    a, b = BlobTool(min_area=5), BlobTool(min_area=500)
    assert (a.min_area, b.min_area) == (5, 500)
    b.set_params(min_area=50)
    assert a.min_area == 5


def test_roi_type_checked_in_one_place():
    img = make_bars([(100, 140)])
    r = CaliperTool().run(img, AnnulusROI(160, 120, 10, 30))
    assert not r.success and "RectROI hoặc RotatedRectROI" in r.message
    r = CircleFinderTool().run(img, None)
    assert not r.success and "AnnulusROI" in r.message
    assert BlobTool.accepts(PolygonROI) and HistogramTool.accepts(CircleROI)
    assert not LineFinderTool.accepts(PolygonROI)


def test_blob_and_histogram_work_with_polygon_roi():
    img = make_blobs([{"kind": "disc", "cx": 60, "cy": 60, "r": 15},
                      {"kind": "disc", "cx": 200, "cy": 60, "r": 15}], noise=0)
    tri = PolygonROI([(20, 20), (150, 20), (20, 150)])                # chỉ bao trọn blob bên trái
    r = BlobTool().run(img, tri)
    assert r.success and r["count"] == 1 and r["blobs"][0]["cx"] == pytest.approx(60, abs=0.5)
    h = HistogramTool().run(img, tri)
    assert h["count"] == int(tri.mask(img.shape).sum())


@pytest.mark.parametrize("cls,roi", [(CaliperTool, RectROI(80, 100, 100, 20)),
                                     (BlobTool, None), (HistogramTool, None)])
def test_result_to_dict_is_json_ready(cls, roi):
    img = make_bars([(100, 140)])
    d = cls().run(img, roi).to_dict()
    text = json.dumps(d)                   # không lỗi "np.float64 is not JSON serializable"
    assert d["success"] and "profile" not in d["values"] and len(text) < 20000


def test_jsonable_converts_numpy_and_roi():
    out = jsonable({"a": np.float64(1.5), "b": np.arange(3), "roi": CircleROI(1, 2, 3), "t": (np.int64(4),)})
    assert out == {"a": 1.5, "b": [0, 1, 2], "roi": {"type": "CircleROI", "cx": 1.0, "cy": 2.0, "radius": 3.0},
                   "t": [4]}


# --- viewer đọc tham số từ Tool, không lệch nhau được --------------------------------------------

def test_viewer_specs_use_tool_params():
    pytest.importorskip("PySide6")
    from vision_toolkit.gui import roi_edit as re_
    from vision_toolkit.gui.tool_registry import TOOLS
    kind_cls = {re_.RECT: RectROI, re_.ROTATED: RotatedRectROI, re_.ANNULUS: AnnulusROI}
    for name, spec in TOOLS.items():
        assert spec.tool_cls.name == name
        assert all(spec.tool_cls.accepts(kind_cls[k]) for k in spec.roi_kinds)
        for p in spec.params:
            spec.tool_cls.param(p.name).validate(p.default)      # mặc định riêng của viewer cũng hợp lệ
    assert TOOLS["PatternMatch"].defaults()["angle_min"] == -180
    assert PatternMatchTool.defaults()["angle_min"] == 0                 # Tool vẫn giữ mặc định của nó
    assert "seed" not in TOOLS["LineFinder"].defaults()                  # hidden


# --- file Tool + ROI -----------------------------------------------------------------------------

def test_save_and_load_tool_file(tmp_path):
    t = CaliperTool(mode="pair", expected_width=40, filter_sigma=1.5)
    roi = RotatedRectROI(120.25, 80.5, 60, 20, 30)
    path = save_tool(tmp_path / "caliper.json", t, roi, "anh.png")
    text = path.read_text(encoding="utf-8")
    assert '"mode": "pair"' in text and '"RotatedRectROI"' in text       # đọc được bằng mắt
    t2, roi2, info = load_tool(path)
    assert t2.get_params() == t.get_params() and roi2 == roi and info == {"image": "anh.png"}


def test_load_rejects_bad_files(tmp_path):
    d = tool_to_dict(CircleFinderTool(), AnnulusROI(10, 10, 2, 5))
    d["roi"] = RectROI(0, 0, 5, 5).to_dict()
    with pytest.raises(TypeError, match="AnnulusROI"):
        tool_from_dict(d)                                  # sửa tay sai loại ROI: báo ngay khi mở
    d = tool_to_dict(CaliperTool())
    d["tool"]["params"]["filter_sigma"] = -1
    with pytest.raises(ValueError, match="filter_sigma"):
        tool_from_dict(d)
    with pytest.raises(ValueError, match="format"):
        tool_from_dict({"tool": {}})
    bad = tmp_path / "hong.json"
    bad.write_text('{"format": "vision_toolkit.tool",\n "version": 1,,}', encoding="utf-8")
    with pytest.raises(ValueError, match="dòng 2"):
        load_tool(bad)


def test_sample_job_files_still_measure_correctly():
    """Các file mẫu trong vision_toolkit/jobs/ (mở bằng viewer) vẫn mở được và đo đúng ground truth."""
    from vision_toolkit.io.image_source import load_gray
    J = "vision_toolkit/jobs/"
    t, roi, info = load_tool(J + "vidu_caliper_bar_slanted.json")
    assert t.run(load_gray(info["image"]), roi)["width"] == pytest.approx(80.3, abs=0.1)
    t, roi, info = load_tool(J + "vidu_circlefinder_circle_defect.json")
    r = t.run(load_gray(info["image"]), roi)
    assert (r["cx"], r["cy"], r["r"]) == pytest.approx((160.25, 120.75, 70.5), abs=0.05)
    t, roi, info = load_tool(J + "vidu_blob_parts.json")
    assert t.run(load_gray(info["image"]), roi)["count"] == 5
