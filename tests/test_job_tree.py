"""Buổi 20: đầu nối có kiểu (core/terminals.py) và cây tool trong viewer (gui/job_tree.py)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import itertools
from pathlib import Path

import numpy as np
import pytest

from vision_toolkit.core import RectROI
from vision_toolkit.core.pipeline import GeometryStep, Pipeline, ScriptStep
from vision_toolkit.core.terminals import (ACCEPTS, CALIB_NODE, IMAGE_NODE, LINE, POINT, TYPE_LABELS, can_connect, job_graph,
                                           read_output)
from vision_toolkit.core.tool import ResultTool, Tool
from vision_toolkit.io.image_source import load_gray
from vision_toolkit.io.job_config import load_job
from vision_toolkit.tools import BlobTool, CaliperTool, GaugeTool, HistogramTool

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "vision_toolkit" / "jobs"
PIPELINE_JOBS = sorted(JOBS.glob("buoi*.json"))
GAUGE_JOB = JOBS / "buoi12_do_luong.json"


def graph_of(path):
    return job_graph(load_job(path).pipeline)


def run_job(path):
    job = load_job(path)
    job.pipeline.code_allowed = True                                      # job mẫu của dự án, code tự viết
    return job.pipeline, job.pipeline.run(load_gray(ROOT / job.image))


# --- core: đồ thị ---

def test_every_type_has_rule_and_label():
    assert set(ACCEPTS) == set(TYPE_LABELS)
    assert can_connect(LINE, POINT) and not can_connect(POINT, LINE)      # điểm không cho góc


@pytest.mark.parametrize("path", PIPELINE_JOBS, ids=lambda p: p.stem)
def test_sample_jobs_have_only_good_wires(path):
    """Mọi job mẫu: không dây nào sai kiểu, hai đầu mỗi dây là đầu nối có thật, dây đi từ trên xuống."""
    g = graph_of(path)
    order = [n.key for n in g.nodes]
    assert g.links
    for k in g.links:
        out, into = g.node(k.src).output(k.src_out), next(t for t in g.node(k.dst).inputs if t.name == k.dst_in)
        assert k.ok and can_connect(out.type, into.type), k
        assert order.index(k.src) < order.index(k.dst)


@pytest.mark.parametrize("path", PIPELINE_JOBS, ids=lambda p: p.stem)
def test_wires_match_what_the_pipeline_uses(path):
    """Số dây và nguồn của từng bước phải đúng bằng tham chiếu trong Pipeline, không thừa không thiếu."""
    p = load_job(path).pipeline
    g = job_graph(p)
    image = IMAGE_NODE                                            # buổi 26: bước đổi ảnh gần nhất phía trên
    for s in p.steps:
        got = [k.src for k in g.links if k.dst == s.name]
        if isinstance(s, ScriptStep):
            want = [i.source for i in s.inputs]
        elif hasattr(s, "sources"):
            want = list(s.sources) + ([CALIB_NODE] if getattr(getattr(s, "tool", None), "needs_calibration", False) else [])
            if isinstance(s, GeometryStep):                       # bước dựng hình còn nhận Fixture và số đo cho tham số
                want += ([s.fixture] if s.fixture else []) + [k.source for k in s.links]
        else:
            want = [image] + ([s.fixture] if s.fixture else []) + [k.source for k in s.links]
            image = s.name if s.tool.changes_image else image
        assert sorted(got) == sorted(want), s.name


def test_declared_outputs_exist_in_real_results():
    """Khai báo một đằng, tool trả về một nẻo thì cây hiện toàn "—". Mỗi đầu ra khai báo phải đọc được ở ít nhất một job mẫu."""
    seen, missing = set(), set()
    for path in PIPELINE_JOBS:
        p, res = run_job(path)
        for node in job_graph(p).nodes[1:-1]:                             # bỏ Ảnh vào và [Outputs]
            for t in node.outputs if node.key != CALIB_NODE else ():
                ok = read_output(res.steps[node.key], t) is not None
                (seen if ok else missing).add((node.tool_name, t.name))
    assert missing - seen <= {("Blob", "pose"), ("Blob", "blobs.0.area")}     # job mẫu đúng là không có vết bẩn: 0 blob
    assert {t for t, _ in seen} >= {"PatternMatch", "Fixture", "CircleFinder", "Caliper", "LineFinder", "Blob", "MtfSfr", "Gauge"}


def test_outputs_of_tools_not_in_sample_jobs():
    img = np.full((60, 80), 40, np.uint8)
    img[20:40, 30:50] = 200
    p = Pipeline("t")
    p.add_tool("h", HistogramTool()).add_tool("b", BlobTool(polarity="light", expected_count=1), RectROI(5, 5, 70, 50))
    p.add_tool("c", CaliperTool(mode="edges"), RectROI(10, 25, 60, 10))
    res = p.run(img)
    for node in job_graph(p).nodes[1:-1]:                             # bỏ Ảnh vào và [Outputs]
        assert node.outputs
        for t in node.outputs:
            assert read_output(res.steps[node.key], t) is not None, (node.key, t.name)


def test_every_registered_tool_declares_terminals():
    for name, cls in Tool._registry.items():
        if cls.__module__.startswith("vision_toolkit.tools") and not issubclass(cls, ResultTool):
            assert cls.OUTPUTS, name


@pytest.mark.parametrize("mode", ["distance", "point_line", "angle"])
def test_wire_type_predicts_whether_gauge_can_measure(mode):
    """Dây báo hợp kiểu khi và chỉ khi Gauge thật sự đo được: thử mọi cặp nguồn trong job mẫu."""
    p, _ = run_job(GAUGE_JOB)
    img = load_gray(ROOT / "samples" / "plate" / "loi_vet_ban.png")          # có vết bẩn nên Blob cũng có vị trí
    sources = ["dinh_vi", "fx_2lo", "lo_trai", "be_rong_ranh", "canh_tren", "vet_ban"]
    pairs = list(itertools.permutations(sources, 2))
    p.steps = [s for s in p.steps if not hasattr(s, "field")]
    for i, (a, b) in enumerate(pairs):
        p.add_gauge(f"g{i}", GaugeTool(mode=mode, tol_minus=None, tol_plus=1e6), a, b)
    g, res = job_graph(p), p.run(img)
    for i, pair in enumerate(pairs):
        wires_ok = all(k.ok for k in g.links if k.dst == f"g{i}")
        assert wires_ok == res.steps[f"g{i}"].success, (mode, pair, res.steps[f"g{i}"].result.message)


def test_field_outside_declared_list_gets_its_own_terminal():
    p = Pipeline("t").add_tool("b", BlobTool(), RectROI(0, 0, 50, 50))
    p.add_gauge("g", GaugeTool(nominal=5), "b", field="blobs.2.perimeter")
    g = job_graph(p)
    assert [t.name for t in g.node("b").outputs].count("blobs.2.perimeter") == 1
    assert g.into("g", "src0").src_out == "blobs.2.perimeter"


def test_missing_calibration_is_an_unwired_required_input():
    p = load_job(JOBS / "buoi18_do_mm.json").pipeline
    p.calibration = None
    g = job_graph(p)
    node = g.node("g_rong_ranh")
    calib = next(t for t in node.inputs if t.name == "calib")
    assert not calib.optional and g.into(node.key, "calib") is None and CALIB_NODE not in [n.key for n in g.nodes]


def test_failed_step_has_no_values():
    p, _ = run_job(GAUGE_JOB)
    res = p.run(load_gray(ROOT / "samples" / "plate" / "loi_mat_dau_F.png"))
    g = job_graph(p)
    assert all(read_output(res.steps["fx_mau"], t) is None for t in g.node("fx_mau").outputs)


def test_reserved_step_name_is_refused():
    p = Pipeline("t").add_tool(IMAGE_NODE, HistogramTool())
    with pytest.raises(ValueError, match="dành riêng"):
        job_graph(p)


# --- viewer ---

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt                                          # noqa: E402
from PySide6.QtTest import QTest                                               # noqa: E402
from PySide6.QtWidgets import QApplication                                     # noqa: E402

from vision_toolkit.gui.job_tree import IS_INPUT, NODE, TERM, assign_lanes      # noqa: E402
from vision_toolkit.gui.viewer import MainWindow                                # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app):
    w = MainWindow()
    w.resize(1500, 950)
    w.show()
    w.load_pipeline_file(GAUGE_JOB)
    app.processEvents()
    yield w
    w.close()


def find(tree, key, name=None, is_input=False):
    for it in tree._all_items():
        t = it.data(0, TERM)
        if it.data(0, NODE).key == key and (t.name if t else None) == name and it.data(0, IS_INPUT) == is_input:
            return it
    raise AssertionError((key, name))


def text_of(tree, it):
    return " ".join(p[0] for p in tree.row_parts(it))


def test_lanes_never_share_when_rows_touch():
    rng = np.random.default_rng(1)
    for _ in range(50):
        spans = [(int(a), int(a + h), bool(rng.random() < 0.2)) for a, h in zip(rng.integers(0, 40, 15), rng.integers(1, 30, 15))]
        lanes = assign_lanes(spans)
        for (s, i), (t, j) in itertools.combinations(zip(spans, lanes), 2):
            assert i != j or s[1] < t[0] or t[1] < s[0]


@pytest.mark.parametrize("wired_only", [False, True])
def test_vertical_wires_stay_right_of_text(win, wired_only):
    """Đường dọc không được chạm chữ của bất kỳ dòng nào nó đi qua, kể cả khi gập vài nút."""
    t = win.pipe_tree
    win.tree_wired.setChecked(wired_only)
    t.collapseItem(find(t, "lo_trai"))
    t.collapseItem(find(t, "fx_2lo"))
    right = max(t.visualItemRect(it).x() + t._row_width(it) for it in t._rows)
    paths = t.paths()
    assert len(paths) == len(t.graph.links)
    for _, line in paths:
        assert line[1].x() > right and line[1].x() < t.columnWidth(0) + t.visualItemRect(t.topLevelItem(0)).x()


def test_tree_shows_values_and_status(win):
    t = win.pipe_tree
    assert text_of(t, find(t, "be_rong_ranh", "width")).startswith("-> width 24.0")
    win.open_image(ROOT / "samples" / "plate" / "loi_ranh_27.png")
    assert "27.00" in text_of(t, find(t, "be_rong_ranh", "width"))
    assert text_of(t, find(t, "g_rong_ranh")).endswith("KHÔNG ĐẠT")
    win.open_image(ROOT / "samples" / "plate" / "loi_mat_dau_F.png")
    assert text_of(t, find(t, "lo_trai")).endswith("BỎ QUA") and text_of(t, find(t, "lo_trai", "r")).endswith("—")


def test_running_again_keeps_view_state(win):
    t = win.pipe_tree
    t.collapseItem(find(t, "dinh_vi"))
    t.setCurrentItem(find(t, "lo_phai", "r"))
    item = find(t, "lo_phai", "r")
    win.step_image(+1)
    assert find(t, "lo_phai", "r") is item and t.currentItem() is item and not find(t, "dinh_vi").isExpanded()
    win.tree_wired.setChecked(True)                      # dựng lại cây: dòng khác, nhưng vẫn đúng chỗ đang chọn
    assert t.currentItem() is find(t, "lo_phai", "r") and not find(t, "dinh_vi").isExpanded()


def test_selection_goes_both_ways(win):
    t, names = win.pipe_tree, win.pipeline.names()
    t.setCurrentItem(find(t, "lo_phai", "r"))
    assert {i.row() for i in win.pipe_table.selectedItems()} == {names.index("lo_phai")}
    assert "[lo_phai]" in win.summary.text()
    assert {k.dst for k in t.highlighted()} == {"g_r_phai"}              # chọn một đầu nối: chỉ dây của nó
    win.pipe_table.selectRow(names.index("canh_tren"))
    assert t.currentItem() is find(t, "canh_tren")
    assert {k.dst for k in t.highlighted()} == {"canh_tren", "g_lo_trai_canh", "g_lo_phai_canh", "g_song_song"}
    t.setCurrentItem(find(t, IMAGE_NODE))
    assert not win.pipe_table.selectedItems() and win.view.focus_step == ""


def test_opening_another_job_drops_old_focus(win):
    win.pipe_table.selectRow(0)
    assert win.view.focus_step == "dinh_vi"
    win.load_pipeline_file(JOBS / "buoi18_do_mm.json")                   # job này cũng có bước tên dinh_vi
    assert win.view.focus_step == ""


def test_double_click_on_gauge_opens_tolerance(win, monkeypatch):
    called = []
    monkeypatch.setattr(win, "edit_gauge_dialog", lambda: called.append(win._selected_gauge().name))
    t = win.pipe_tree
    it = find(t, "g_r_trai", "measured")
    t.scrollToItem(it)
    QApplication.processEvents()
    pos = QPoint(60, t.visualItemRect(it).center().y())
    QTest.mouseClick(t.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    QTest.mouseDClick(t.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    assert called == ["g_r_trai"]


def test_wrong_type_is_shown_and_mm_adds_calibration_node(win):
    t = win.pipe_tree
    win.pipeline.add_gauge("sai", GaugeTool(mode="angle"), "lo_trai", "canh_tren")
    win.run_pipeline()
    assert "sai kiểu" in text_of(t, find(t, "sai", "src0", True)) and "lo_trai" in find(t, "sai", "src0", True).toolTip(0)
    win.load_pipeline_file(JOBS / "buoi18_do_mm.json")
    assert t.graph.node(CALIB_NODE) and t.topLevelItem(1).text(0) == "Hiệu chuẩn"
    win.close_pipeline()
    assert t.topLevelItemCount() == 0 and not t.nets


def test_tree_fits_panel_without_growing_it(win):
    """Khung Pipeline không rộng thêm vì cây (buổi 19: rộng thêm là ảnh hẹp lại), kéo ngang được khi dây dài hơn khung."""
    assert win.pipe_dock.widget().minimumSizeHint().width() <= win.pipe_dock.minimumWidth()
    assert win.pipe_tabs.tabText(0) == "Cây tool" and win.pipe_tabs.currentIndex() == 0


def test_paints_every_job(win, app):
    for path in PIPELINE_JOBS:
        win.load_pipeline_file(path)
        app.processEvents()
        assert not win.pipe_tree.grab().isNull()
