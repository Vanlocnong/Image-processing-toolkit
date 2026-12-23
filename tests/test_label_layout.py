"""Nhãn chữ trên ảnh: không nhãn nào đè nhãn nào, ở mọi mức zoom (lỗi người dùng báo sau buổi 15)."""
from pathlib import Path

import numpy as np
import pytest

from vision_toolkit.core.pipeline import DAT, Pipeline
from vision_toolkit.core.tool import Graphic
from vision_toolkit.gui import label_layout as ll
from vision_toolkit.io.image_source import load_gray
from vision_toolkit.io.pipeline_file import load_pipeline

VIEW = (800, 600)
ROOT = Path(__file__).resolve().parents[1]
PLATE = ROOT / "samples" / "plate"
JOBS_DIR = ROOT / "vision_toolkit" / "jobs"


def overlap(a, b):
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def assert_clean(rects, view=VIEW):
    for i, a in enumerate(rects):
        assert a[0] >= 0 and a[1] >= 0 and a[0] + a[2] <= view[0] and a[1] + a[3] <= view[1]
        assert not any(overlap(a, b) for b in rects[i + 1:])


# ---------------------------------------------------------------- thuật toán đặt nhãn (không cần Qt)

def test_labels_on_same_point_do_not_overlap():
    items = [ll.Item(i, (120, 34), np.array([[400.0, 300.0]])) for i in range(8)]
    placed = ll.place(items, VIEW, [])
    assert len(placed) == 8
    assert_clean([p.rect for p in placed.values()])


@pytest.mark.parametrize("seed", range(5))
def test_random_crowd_never_overlaps(seed):
    rng = np.random.default_rng(seed)
    items = [ll.Item(i, tuple(rng.uniform((30, 18), (260, 70))), rng.uniform((-50, -50), (850, 650), (4, 2)))
             for i in range(60)]
    placed = ll.place(items, VIEW, [i.points for i in items])
    assert 5 < len(placed) < 60                    # chật quá thì ẩn bớt chứ không chồng
    assert_clean([p.rect for p in placed.values()])


def test_offscreen_target_gets_no_label_and_taken_area_is_respected():
    items = [ll.Item(0, (100, 20), np.array([[-40.0, 50.0]])), ll.Item(1, (100, 20), np.array([[20.0, 20.0]]))]
    taken = (0, 0, 300, 60)
    placed = ll.place(items, VIEW, [], taken=[taken])
    assert list(placed) == [1] and not overlap(placed[1].rect, taken)


def test_label_avoids_drawing_when_there_is_room():
    # Nét vẽ dày bên phải điểm: nhãn phải sang chỗ khác.
    wall = np.stack(np.meshgrid(np.arange(405, 560, 4.0), np.arange(200, 400, 4.0)), -1).reshape(-1, 2)
    rect = ll.place([ll.Item(0, (100, 30), np.array([[400.0, 300.0]]))], VIEW, [wall])[0].rect
    inside = ((wall[:, 0] > rect[0]) & (wall[:, 0] < rect[0] + rect[2])
              & (wall[:, 1] > rect[1]) & (wall[:, 1] < rect[1] + rect[3]))
    assert not inside.any()


def test_memory_keeps_position_while_panning():
    pts = np.array([[400.0, 300.0]])
    first = ll.place([ll.Item(0, (100, 30), pts)], VIEW, [])[0]
    wall = np.full((3, 2), 0.0) + (first.rect[0] + 5, first.rect[1] + 5)      # một nét nhỏ chen vào chỗ cũ
    again = ll.place([ll.Item(0, (100, 30), pts)], VIEW, [wall], {0: first.slot})[0]
    assert again.slot == first.slot


def test_densify_clips_long_segments():
    p = ll.densify(np.array([[-1e6, 10.0], [1e6, 10.0]]), bounds=VIEW)
    assert len(p) < 200 and p[:, 0].min() >= -1 and p[:, 0].max() <= VIEW[0] + 1
    assert np.hypot(*np.diff(p, axis=0).T).max() <= ll.CELL + 1e-6


# ---------------------------------------------------------------- nội dung nhãn của Pipeline

@pytest.fixture(scope="module")
def pipe() -> Pipeline:
    return load_pipeline(JOBS_DIR / "buoi12_do_luong.json")[0]


def labels(res):
    return {g.step: g for g in res.graphics() if g.label and not g.detail}


def test_each_step_has_one_main_label_and_value_gauge_is_merged(pipe):
    res = pipe.run(load_gray(PLATE / "lech_4_xoay_lon.png"))
    assert res.verdict == DAT
    main = [g.step for g in res.graphics() if g.label and not g.detail]
    assert len(main) == len(set(main))
    assert "g_r_phai" not in main and "g_kc_2lo" in main
    g = labels(res)["lo_phai"]
    assert g.ok is True and g.label.startswith("r = ") and "g_r_phai: ĐẠT" in g.label and g.note == ""
    assert labels(res)["vet_ban"].label == "0 kết quả"


def test_failed_gauge_marks_source_label_with_limits(pipe):
    res = pipe.run(load_gray(PLATE / "loi_ranh_27.png"))
    g = labels(res)["be_rong_ranh"]
    assert g.ok is False and g.note == "KHÔNG ĐẠT · giới hạn 23.900 … 24.100"
    assert g.label.split("\n")[0].startswith("W = 27.0")
    assert res.unseen_failures() == []


def test_failure_without_place_on_image_is_reported(pipe):
    res = pipe.run(load_gray(PLATE / "loi_mat_dau_F.png"))
    assert [t.split(":")[0] for t in res.unseen_failures()] == ["dinh_vi"]      # không kể các bước lỗi dây chuyền


def test_graphic_defaults_unchanged():
    g = Graphic("cross", [(1, 2)])
    assert (g.label, g.detail, g.step, g.note, g.ok) == ("", False, "", "", None)


# ---------------------------------------------------------------- viewer thật

@pytest.fixture
def win(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from vision_toolkit.gui.viewer import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.resize(1500, 900)
    w.show()
    app.processEvents()
    assert w.load_pipeline_file(JOBS_DIR / "buoi12_do_luong.json")
    yield w
    w.close()


def paint(win):
    win.view.viewport().grab()
    vp = win.view.viewport()
    assert_clean([r.getRect() for _, r in win.view.placed_labels], (vp.width(), vp.height()))
    return [t for t, _ in win.view.placed_labels]


@pytest.mark.parametrize("name", ["lech_4_xoay_lon", "loi_ranh_27", "loi_lo_nho", "loi_vet_ban", "loi_mat_dau_F"])
def test_viewer_labels_never_overlap_at_any_zoom(win, name):
    win.open_image(PLATE / f"{name}.png")
    win.run_pipeline()
    for mode in ("gon", "day_du"):
        win.view.set_label_mode(mode)
        win.view.fit()
        paint(win)
        for z in (0.3, 1, 3, 10):
            win.view.set_zoom(z)
            for x, y in ((190, 220), (376, 364), (300, 200)):
                win.view.centerOn(x, y)
                paint(win)


def test_viewer_modes_and_selected_step(win):
    win.open_image(PLATE / "lech_4_xoay_lon.png")
    win.run_pipeline()
    win.view.fit()
    compact = paint(win)
    assert win.view.hidden_labels == 0 and any(t.startswith("lo_phai\nr = ") for t in compact)
    assert not any("tâm" in t for t in compact)
    row = [s.name for s in win.pipeline.steps].index("g_r_phai")       # gauge gộp: nổi nhãn của bước nguồn
    win.pipe_table.selectRow(row)
    assert win.view.focus_step == "lo_phai"
    assert [t.split("\n")[0] for t in paint(win) if "tâm" in t] == ["lo_phai"]
    win.next_label_mode()
    assert win.view.label_mode == "day_du" and sum("tâm" in t for t in paint(win)) == 2
    win.next_label_mode()
    assert win.view.label_mode == "tat" and paint(win) == []
    assert win.label_actions["tat"].isChecked()


def test_viewer_shows_notice_when_mark_is_missing(win):
    win.open_image(PLATE / "loi_mat_dau_F.png")
    win.run_pipeline()
    assert "dinh_vi" in win.view.notice
    win.close_pipeline()
    assert win.view.notice == ""
