"""Buổi 22: số đo chạy vào tham số (core/links.py), mục [Outputs], sửa tool đã nằm trong job."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from vision_toolkit.core import RectROI, job_edit
from vision_toolkit.core.batch import run_batch
from vision_toolkit.core.links import ParamLink, number_at, suggest_link
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI, UNWIRED, Pipeline
from vision_toolkit.core.terminals import OUTPUTS_NODE, job_graph
from vision_toolkit.core.tool import ToolResult
from vision_toolkit.io.image_source import FolderSource, load_gray
from vision_toolkit.io.job_config import changed_parts, load_job
from vision_toolkit.io.result_logger import ResultLogger
from vision_toolkit.tools import BlobTool, CaliperTool, GaugeTool, HistogramTool

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "vision_toolkit" / "jobs"
LIGHT = ROOT / "samples" / "anh_sang"
PLATE = ROOT / "samples" / "plate"
JOB = JOBS / "buoi22_nguong_theo_nen.json"
TRUTH = json.loads((LIGHT / "ground_truth.json").read_text(encoding="utf-8"))


def scene(background: int, spots: int = 1) -> np.ndarray:
    """Nền phẳng, vết vuông 6×6 tối bằng 0.6 lần nền."""
    img = np.full((80, 120), background, np.uint8)
    for k in range(spots):
        img[30:36, 60 + 12 * k:66 + 12 * k] = round(0.6 * background)
    return img


def small_job(**link) -> Pipeline:
    p = Pipeline("t").add_tool("nen", HistogramTool(), RectROI(0, 0, 40, 80))
    p.add_tool("vet", BlobTool(polarity="dark", threshold_mode="fixed", threshold=100, min_area=5, expected_count=0), RectROI(45, 10, 70, 60))
    job_edit.link_param(p, "vet", ParamLink("threshold", "nen", "mean", **{"low": 40, "high": 200, "gain": 0.8, **link}))
    return p


@pytest.fixture
def job():
    return load_job(JOB).pipeline


# --- giá trị chạy qua dây ---

def test_threshold_follows_the_light_where_a_fixed_one_fails(job):
    """Cả hai kiểu sai của ngưỡng cố định đều có trong bộ ảnh: báo hỏng oan khi đèn yếu, bỏ lọt vết bẩn khi đèn mạnh."""
    fixed = load_job(JOBS / "buoi12_do_luong.json").pipeline
    for name, t in TRUTH.items():
        assert job.run(load_gray(LIGHT / f"{name}.png")).verdict == t["verdict"], name
    assert fixed.run(load_gray(LIGHT / "tot_den_080.png")).verdict == KHONG_DAT
    assert fixed.run(load_gray(LIGHT / "vet_den_135.png")).verdict == DAT


def test_param_is_exactly_gain_times_measurement_plus_offset():
    p = small_job(gain=0.5, offset=30)
    r = p.run(scene(150))
    assert r["vet"]["threshold"] == pytest.approx(0.5 * 150 + 30) == r.steps["vet"].received["threshold"].value


def test_nothing_leaks_into_the_next_image_or_the_saved_job():
    p = small_job()
    before = json.dumps(p.to_dict())
    values = [p.run(scene(b))["vet"]["threshold"] for b in (100, 200, 100)]
    assert values[0] == values[2] != values[1]
    assert p.step("vet").tool.threshold == 100 and json.dumps(p.to_dict()) == before


@pytest.mark.parametrize("background, ok", [(50, True), (49, False), (250, True), (251, False)])
def test_limits_include_both_ends(background, ok):
    """0.8 × 50 = 40 và 0.8 × 250 = 200 nằm đúng trên giới hạn."""
    st = small_job().run(scene(background, 0)).steps["vet"]
    assert st.received["threshold"].ok is ok and (st.status == "OK") is ok


def test_out_of_limits_is_an_error_not_a_clamp_or_the_old_value():
    """Đèn tắt: nền 12, vết bẩn 7. Dùng số cũ hay kẹp về giới hạn đều ra một kết luận, mà không kết luận nào đáng tin."""
    st = small_job().run(scene(12)).steps["vet"]
    assert st.status == LOI and "ngoài giới hạn 40 … 200" in st.result.message and st.roi is not None
    assert st.received["threshold"].value == pytest.approx(9.6)


def test_failed_source_skips_the_step_and_names_the_root_cause():
    p = small_job()
    p.step("nen").roi = RectROI(500, 500, 10, 10)                 # ngoài ảnh
    r = p.run(scene(150))
    assert r.steps["vet"].status == "BỎ QUA" and r.verdict == LOI
    items = []
    run_batch(p, _Frames(scene(150)), lambda item, _: items.append(item))
    assert len(items[0].reasons) == 1 and items[0].reasons[0].startswith("nen:")


class _Frames(list):
    """Nguồn ảnh trong bộ nhớ cho run_batch."""
    def __init__(self, *images):
        from vision_toolkit.io.image_source import Frame
        super().__init__(Frame(f"{i}.png", image=im) for i, im in enumerate(images))
        self.total = len(images)


def test_source_that_ran_but_has_no_number_is_an_error():
    """Caliper không thấy cạnh nào vẫn chạy xong, nhưng không có bề rộng để đưa đi."""
    p = Pipeline("t").add_tool("c", CaliperTool(mode="pair"), RectROI(5, 5, 60, 20)).add_tool("b", BlobTool(), RectROI(0, 0, 50, 50))
    job_edit.link_param(p, "b", ParamLink("min_area", "c", "width", 0, 100))
    p.step("c").tool.set_params(mode="edges")
    st = p.run(scene(150, 0)).steps["b"]
    assert st.status == LOI and "không có số 'width'" in st.result.message


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), True, "12"])
def test_only_finite_numbers_travel(bad):
    with pytest.raises(ValueError):
        number_at(ToolResult("x", values={"v": bad}), "v")


def test_integer_param_is_rounded_and_cross_check_still_applies():
    p = Pipeline("t").add_tool("nen", HistogramTool()).add_tool("b", BlobTool(min_area=50, max_blobs=3))
    job_edit.link_param(p, "b", ParamLink("max_blobs", "nen", "mean", 1, 10, gain=0.017))
    assert p.run(scene(150, 0)).steps["b"].received["max_blobs"].value == 3 and isinstance(
        p.run(scene(150, 0)).steps["b"].received["max_blobs"].value, int)
    job_edit.link_param(p, "b", ParamLink("max_area", "nen", "mean", 1, 200, gain=0.1))
    assert "max_area phải ≥ min_area" in p.run(scene(150, 0)).steps["b"].result.message


# --- luật nối ---

@pytest.mark.parametrize("args, why", [
    (("vet_ban", "count", "nen", "bins"), "nằm dưới"),
    (("nen", "mean", "g_kc_2lo", ""), "bản vẽ"),
    (("nen", "mean", "fx_2lo", ""), "Fixture không có tham số"),
    (("nen", "mean", "nen", "bins"), "chính bước"),
    (("lo_trai", "pose", "vet_ban", "threshold"), "Tham số cần một số"),
    (("nen", "mean", "vet_ban", "polarity"), "không phải tham số dạng số"),
    (("nen", "mean", "vet_ban", "khong_co"), "không có tham số"),
    (("nen", "khong_co", "vet_ban", "threshold"), "không có đầu ra"),
])
def test_refusals_say_why(job, args, why):
    before = job.to_dict()
    assert why in job_edit.param_error(job, *args)
    assert job.to_dict() == before


def test_param_without_effect_is_refused_everywhere(job):
    """Ngưỡng cố định khi đang chọn Otsu: dây có mà không ăn thua gì."""
    d = job.to_dict()
    vet = next(s for s in d["steps"] if s["name"] == "vet_ban")
    vet["tool"]["params"]["threshold_mode"] = "otsu"
    with pytest.raises(ValueError, match="không có tác dụng"):
        Pipeline.from_dict(d)
    step = job.step("vet_ban")
    with pytest.raises(ValueError, match="không có tác dụng"):
        job_edit.replace_tool(job, "vet_ban", BlobTool(**{**step.tool.get_params(), "threshold_mode": "otsu"}), step.roi)
    assert job.step("vet_ban") is step


@pytest.mark.parametrize("bad", [dict(low=200, high=100), dict(gain=0), dict(high=float("inf")), dict(low=float("nan")), dict(low=None),
                                 dict(high=1e6)])
def test_limits_are_mandatory_and_sane(bad):
    with pytest.raises((ValueError, TypeError)):
        small_job(**bad)


def test_plain_connect_cannot_skip_the_limits(job):
    with pytest.raises(ValueError, match="giới hạn"):
        job_edit.connect(job, "nen", "mean", "vet_ban", "param:threshold")


def test_links_survive_file_rename_and_block_moves(job):
    back = Pipeline.from_dict(json.loads(json.dumps(job.to_dict())))
    assert back.step("vet_ban").links == job.step("vet_ban").links and back.outputs == job.outputs
    assert job.to_dict()["version"] == 5
    job_edit.rename_step(job, "nen", "do_nen")
    assert job.step("vet_ban").links[0].source == "do_nen" and job.outputs[-1].source == "do_nen"
    assert job.step("vet_ban").fixture == "fx_2lo"
    with pytest.raises(ValueError, match="do_nen"):
        job_edit.move_step(job, "vet_ban", job.names().index("do_nen"))


def test_old_jobs_keep_their_file_format():
    d = load_job(JOBS / "buoi12_do_luong.json").pipeline.to_dict()
    assert d["version"] == 2 and "outputs" not in d and not any("links" in s for s in d["steps"])


def test_removing_the_source_leaves_the_input_unwired(job):
    lost = job_edit.remove_step(job, "nen")
    assert lost == ["vet_ban", "[Outputs] do_sang_nen"]
    assert ("vet_ban", "Ngưỡng cố định") in job.unwired() and ("[Outputs]", "do_sang_nen") in job.unwired()
    with pytest.raises(ValueError, match="chưa nối"):
        job.run(load_gray(PLATE / "train.png"))
    st = job.run(load_gray(PLATE / "train.png"), partial=True).steps["vet_ban"]
    assert st.status == LOI and "Chưa nối 'Ngưỡng cố định'" in st.result.message
    assert Pipeline.from_dict(job.to_dict()).unwired() == job.unwired()


def test_disconnecting_returns_to_the_value_the_user_set(job):
    job_edit.disconnect(job, "vet_ban", "param:threshold")
    assert not job.step("vet_ban").links
    assert job.run(load_gray(PLATE / "train.png"))["vet_ban"]["threshold"] == 160


@pytest.mark.parametrize("now, x", [(160, 188), (160, 0), (-5, 10), (None, 40), (0, 12)])
def test_suggestion_keeps_todays_value(now, x):
    """Vừa nối xong thì trên ảnh đang mở, tham số không được nhảy sang số khác."""
    param = BlobTool.param("threshold") if now != -5 else GaugeTool.param("nominal")
    k = suggest_link(param, now, "nen", "mean", x)
    v = k.apply(x, param)
    assert v == pytest.approx(now if now is not None else x, rel=1e-3) and k.inside(v)


# --- Fixture phải train lại khi thứ nó bám vào đổi cách đo ---

def chain_job() -> Pipeline:
    p = small_job()
    p.add_fixture("fx", "vet").add_tool("sau", HistogramTool(), RectROI(50, 20, 10, 10), "fx")
    p.train(scene(150))
    return p


def test_changes_upstream_forget_the_train_pose():
    for change in (lambda p: job_edit.link_param(p, "vet", ParamLink("threshold", "nen", "mean", 40, 200, gain=0.7)),
                   lambda p: job_edit.disconnect(p, "vet", "param:threshold"),
                   lambda p: job_edit.replace_tool(p, "vet", p.step("vet").tool, RectROI(50, 10, 60, 60)),
                   lambda p: job_edit.replace_tool(p, "nen", HistogramTool(), RectROI(0, 0, 30, 80))):      # qua dây số đo
        p = chain_job()
        change(p)
        assert p.untrained() == ["fx"]


def test_changes_downstream_keep_it():
    p = chain_job()
    assert job_edit.replace_tool(p, "sau", HistogramTool(bins=16), RectROI(50, 20, 12, 12)) == [] and p.trained


# --- [Outputs] ---

def test_outputs_pick_columns_but_never_the_verdict(job, tmp_path):
    source = FolderSource(LIGHT)
    with ResultLogger(tmp_path / "ra", job) as log:
        run_batch(job, source, log.add)
    rows = list(csv.DictReader(open(tmp_path / "ra" / "ket_qua.csv", encoding="utf-8-sig", newline="")))
    assert list(rows[0])[6:] == ["rong_ranh", "kc_hai_lo", "so_vet", "do_sang_nen"]
    got = {Path(r["anh"]).stem: r for r in rows}
    assert {n: r["ket_luan"] for n, r in got.items()} == {n: t["verdict"] for n, t in TRUTH.items()}
    assert got["den_hong_040"]["so_vet"] == "" and got["vet_den_080"]["so_vet"] == "1" and got["tot_den_100"]["so_vet"] == "0"
    total = {r["phep_do"]: r for r in csv.DictReader(open(tmp_path / "ra" / "tong_hop.csv", encoding="utf-8-sig", newline=""))}
    assert total["rong_ranh"]["danh_nghia"] == "24" and total["rong_ranh"]["so_dat"] == "6"
    assert total["so_vet"]["so_dat"] == "" and total["so_vet"]["khong_do_duoc"] == "1"
    detail = list(csv.DictReader(open(tmp_path / "ra" / "chi_tiet.csv", encoding="utf-8-sig", newline="")))
    used = {r["anh"]: float(r["gia_tri"]) for r in detail if r["dai_luong"] == "nhan:threshold"}
    assert len(used) == 6 and used["den_hong_040.png"] < 100
    assert any(r["buoc"] == "g_song_song" for r in detail)                 # số không chọn vẫn còn ở bảng dọc


def test_unselected_failure_still_fails_the_image(job):
    for o in list(job.outputs):
        job_edit.remove_output(job, o.name)
    job_edit.add_output(job, "nen", "mean")
    r = job.run(load_gray(PLATE / "loi_ranh_27.png"))
    assert list(r.outputs) == ["nen.mean"] and r.verdict == KHONG_DAT


def test_bool_output_is_written_as_a_verdict(tmp_path):
    p = small_job()
    p.add_output("sach", "vet", "passed")
    with ResultLogger(tmp_path / "ra", p) as log:
        run_batch(p, _Frames(scene(150, 0), scene(150), scene(12)), log.add)
    rows = list(csv.DictReader(open(tmp_path / "ra" / "ket_qua.csv", encoding="utf-8-sig", newline="")))
    assert [r["sach"] for r in rows] == [DAT, KHONG_DAT, ""]
    total = next(csv.DictReader(open(tmp_path / "ra" / "tong_hop.csv", encoding="utf-8-sig", newline="")))
    assert (total["so_dat"], total["so_khong_dat"], total["khong_do_duoc"], total["trung_binh"]) == ("1", "1", "1", "")


def test_output_names_order_and_refusals(job):
    assert job_edit.add_output(job, "g_r_trai", "measured") == "g_r_trai"
    assert job_edit.add_output(job, "g_r_trai", "passed") == "g_r_trai.passed"
    with pytest.raises(ValueError, match="đã có"):
        job_edit.add_output(job, "g_r_trai", "measured")
    with pytest.raises(ValueError, match="đã có"):
        job_edit.rename_output(job, "g_r_trai", "so_vet")
    assert "điểm" in job_edit.output_error(job, "lo_trai", "pose")
    job_edit.rename_output(job, "g_r_trai", " r trái ")
    job_edit.move_output(job, "r trái", -1)
    assert [o.name for o in job.outputs][-3:] == ["r trái", "do_sang_nen", "g_r_trai.passed"]
    with pytest.raises(ValueError):
        job_edit.move_output(job, "rong_ranh", -1)
    job_edit.connect(job, "g_r_phai", "measured", OUTPUTS_NODE, "out:r trái")
    assert job.outputs[-3].source == "g_r_phai"


def test_outputs_show_up_as_unsaved_changes(job):
    old = job.to_dict()
    job_edit.add_output(job, "g_r_trai", "measured")
    assert changed_parts(old, job.to_dict()) == ["mục [Outputs]"]


def test_graph_draws_links_and_outputs(job):
    g = job_graph(job)
    k = g.into("vet_ban", "param:threshold")
    assert (k.src, k.src_out) == ("nen", "mean") and g.nodes[-1].key == OUTPUTS_NODE
    assert {x.dst_in for x in g.links if x.dst == OUTPUTS_NODE} == {f"out:{o.name}" for o in job.outputs}
    assert next(t for t in g.nodes[-1].inputs if t.label == "rong_ranh").unit == "px"


def test_replace_keeps_name_wires_and_place(job):
    names, step = job.names(), job.step("vet_ban")
    job_edit.replace_tool(job, "vet_ban", BlobTool(**{**step.tool.get_params(), "min_area": 20}), replace(step.roi, width=100))
    now = job.step("vet_ban")
    assert job.names() == names and (now.fixture, now.links) == (step.fixture, step.links) and now.tool.min_area == 20
    with pytest.raises(ValueError, match="cùng loại"):
        job_edit.replace_tool(job, "vet_ban", HistogramTool(), step.roi)
    assert UNWIRED not in job_edit.step_sources(now)


def test_counts_stay_whole_numbers():
    """Số vết bẩn là số đếm: hiện "0", không phải "0.000"."""
    r = ToolResult("Blob", success=True, values={"count": 0, "mean": 1})
    assert repr(number_at(r, "count")) == "0"
