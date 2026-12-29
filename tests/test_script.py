"""Buổi 23: code Python trong job (core/script.py), code sau tool, bước Script."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import csv
import json
import sys
import time

import numpy as np
import pytest

from tests.test_links import JOBS, PLATE, scene
from vision_toolkit.core import RectROI, job_edit
from vision_toolkit.core import script as sc
from vision_toolkit.core.batch import run_batch
from vision_toolkit.core.links import ParamLink, ScriptInput
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI, Pipeline
from vision_toolkit.core.script import AFTER_RUN, RUN, TEMPLATES, Script, ScriptError, is_blank, run_step_script, run_tool_script
from vision_toolkit.core.terminals import job_graph
from vision_toolkit.core.tool import ToolResult
from vision_toolkit.gui.self_test import EXPECTED
from vision_toolkit.io.image_source import FolderSource, load_gray
from vision_toolkit.io.job_config import load_job
from vision_toolkit.io.pipeline_file import load_pipeline, save_pipeline
from vision_toolkit.io.result_logger import ResultLogger
from vision_toolkit.tools import BlobTool, GaugeTool, HistogramTool
from vision_toolkit.tools.gauge import MM_FIELDS

JOB = JOBS / "buoi23_code.json"


def after(body: str, head: str = "") -> Script:
    return Script(f"{head}def after_run(ctx):\n" + "".join(f"    {x}\n" for x in body.split("\n")))


def step(body: str) -> Script:
    return Script("def run(ctx):\n" + "".join(f"    {x}\n" for x in body.split("\n")), RUN)


def result(**values) -> ToolResult:
    return ToolResult("t", values=values)


def small_job(code: Script | None = None) -> Pipeline:
    return Pipeline("t").add_tool("nen", HistogramTool(), RectROI(0, 0, 40, 80), code=code)


@pytest.fixture
def job():
    p = load_job(JOB).pipeline
    p.code_allowed = True
    return p


# --- đọc code trước khi chạy ---

def test_outputs_units_and_verdict_are_known_without_running():
    s = Script('UNITS = {"b": "px"}\ndef run(ctx):\n    if ctx.inp["x"] > 1:\n        ctx.out["b"] = 1\n    else:\n        ctx.out["b"] = 2\n'
               '    ctx.out["a"] = 3\n    ctx.passed = True\n', RUN)
    assert s.outputs == (("b", "px"), ("a", "")) and s.judges
    assert not after('ctx.out["a"] = 1').judges


@pytest.mark.parametrize("text, line, why", [
    ("def after_run(ctx)\n    pass", 1, "cú pháp"),
    ("def khac(ctx):\n    ctx.out['a'] = 1", None, "def after_run(ctx)"),
    ("def after_run():\n    ctx.out['a'] = 1", 1, "một tham số"),
    ("def after_run(ctx):\n    pass", None, "chưa có đầu ra"),
    ("def after_run(ctx):\n    n = 'a'\n    ctx.out[n] = 1", 3, "viết thẳng"),
    ("def after_run(ctx):\n    ctx.out['khe ho'] = 1", 2, "chỉ gồm chữ"),
    ("def after_run(ctx):\n    ctx.out['1a'] = 1", 2, "chỉ gồm chữ"),
    ("def after_run(ctx):\n    ctx.out['width'] = 1", 2, "dành riêng"),
    ("def after_run(ctx):\n    ctx.passed = True", 2, "Script"),
    ("import os\ndef after_run(ctx):\n    ctx.out['a'] = 1", 1, "os"),
    ("from subprocess import run\ndef after_run(ctx):\n    ctx.out['a'] = 1", 1, "subprocess"),
    ("def after_run(ctx):\n    try:\n        ctx.out['a'] = 1\n    except:\n        pass", 4, "except"),
    ("UNITS = {'b': 'px'}\ndef after_run(ctx):\n    ctx.out['a'] = 1", 1, "không phải đầu ra"),
    ("UNITS = 5\ndef after_run(ctx):\n    ctx.out['a'] = 1", 1, "UNITS viết dạng"),
    ("class A: pass\ndef after_run(ctx):\n    ctx.out['a'] = 1", 1, "class"),
])
def test_bad_code_is_refused_with_its_line(text, line, why):
    with pytest.raises(ScriptError, match=why.replace("(", r"\(").replace(")", r"\)")) as e:
        Script(text)
    assert e.value.line == line


def test_vietnamese_output_names_work():
    assert run_tool_script(after('ctx.out["khe_hở"] = 1.5'), result()).values == {"khe_hở": 1.5}


def test_names_that_gauge_converts_to_mm_are_reserved():
    """Gauge đổi width / r / area sang mm theo hình học của tool: số do code tính mà mang tên đó sẽ bị đổi sai."""
    assert set(MM_FIELDS) <= set(sc.RESERVED)


def test_templates_are_blank_until_edited():
    for entry, text in TEMPLATES.items():
        assert is_blank(text, entry) and is_blank("  \n", entry) and not is_blank(text + "    x = 1", entry)


# --- chạy ---

def test_code_reads_everything_the_tool_measured():
    r = result(width=24.0, blobs=[{"area": 3}, {"area": 5}], profile=np.arange(4.0))
    got = run_tool_script(after('ctx.out["a"] = ctx.result["width"] + sum(b["area"] for b in ctx.result["blobs"])\n'
                                'ctx.out["m"] = np.max(ctx.result["profile"])\nprint("rộng", ctx.result["width"])'), r)
    assert got.values == {"a": 32.0, "m": 3.0} and got.printed == ["rộng 24.0"]


@pytest.mark.parametrize("body", [
    'ctx.result["width"] = 1', 'ctx.result.update(width=1)', 'ctx.result.pop("width")', 'del ctx.result["width"]', 'ctx.result.clear()',
    'ctx.result["edges"][0]["x"] = 1', 'ctx.result["edges"].append(1)', 'ctx.result["profile"][0] = 1', 'ctx.result["profile"] += 1',
    'ctx.result["profile"].sort()', 'ctx.result = {}\nctx.out["moi"] = ctx.result["width"]'])
def test_raw_measurements_never_change(body):
    r = result(width=24.0, edges=[{"x": 5.0}], profile=np.array([3.0, 1.0]))
    before = json.dumps([r.values["width"], r.values["edges"], r.values["profile"].tolist()])
    with pytest.raises(ScriptError) as e:
        run_tool_script(after('ctx.out["moi"] = 1\n' + body), r)
    assert e.value.line and json.dumps([r.values["width"], r.values["edges"], r.values["profile"].tolist()]) == before


def test_output_cannot_take_the_name_of_a_measurement():
    with pytest.raises(ScriptError, match="trùng tên"):
        run_tool_script(after('ctx.out["mean"] = 1'), result(mean=2.0))
    with pytest.raises(ValueError, match="trùng tên"):
        small_job(after('ctx.out["mean"] = 1'))


@pytest.mark.parametrize("body, why", [
    ('ctx.out["a"] = 1 / 0', "dòng 2: chia cho 0"),
    ('ctx.out["a"] = ctx.result["widht"]', "dòng 2: .*không có 'widht'. Có: width"),
    ('ctx.out["a"] = khong_co', "dòng 2: tên chưa có"),
    ('ctx.out["a"] = float("nan")', "hữu hạn"),
    ('ctx.out["a"] = np.float64(1) / 0', "hữu hạn"),
    ('ctx.out["a"] = True', "hữu hạn"),
    ('ctx.out["a"] = "24"', "hữu hạn"),
    ('ctx.out["a"] = None', "hữu hạn"),
    ('if ctx.result["width"] > 100:\n    ctx.out["a"] = 1', "chưa được gán trên ảnh này"),
    ('o = ctx.out\no["b"] = 1\nctx.out["a"] = 1', "dòng 3: viết thẳng"),
    ('open("x.txt", "w")\nctx.out["a"] = 1', "tên chưa có"),
])
def test_errors_say_the_line_and_the_reason(body, why):
    with pytest.raises(ScriptError, match=why):
        run_tool_script(after(body), result(width=24.0))


@pytest.mark.parametrize("body", ["while True: pass", "while True:\n    try:\n        x = 1\n    except Exception:\n        pass", "for _ in range(10**12):\n    y = 2"])
def test_endless_loop_is_stopped(monkeypatch, body):
    monkeypatch.setattr(sc, "TIME_LIMIT", 0.1)
    tracer, t0 = sys.gettrace(), time.perf_counter()
    with pytest.raises(ScriptError, match="quá 0.1 giây") as e:
        run_tool_script(after('ctx.out["a"] = 1\n' + body), result())
    assert time.perf_counter() - t0 < 2 and e.value.line >= 3 and sys.gettrace() is tracer


def test_nothing_is_remembered_between_images():
    s = Script("seen = []\ndef after_run(ctx):\n    seen.append(1)\n    ctx.out['n'] = len(seen)\n")
    assert [run_tool_script(s, result()).values["n"] for _ in range(3)] == [1, 1, 1]


def test_step_script_needs_a_real_verdict():
    assert run_step_script(step('ctx.passed = ctx.inp["a"] < 2'), {"a": 1}).passed is True
    assert run_step_script(step('ctx.passed = np.all(np.array([1, 0]))'), {}).passed is False
    with pytest.raises(ScriptError, match="True hoặc False"):
        run_step_script(step('ctx.passed = ctx.inp["a"]'), {"a": 1})
    with pytest.raises(ScriptError, match="không có 'b'. Có: a"):
        run_step_script(step('ctx.out["x"] = ctx.inp["b"]'), {"a": 1})


# --- trong Pipeline ---

def test_sample_job_matches_the_known_answers(job):
    for name, want in EXPECTED.items():
        res = job.run(load_gray(PLATE / f"{name}.png"))
        assert res.verdict == want, name
        if want != LOI:
            assert res["be_rong_ranh"]["khe_ho"] == pytest.approx(res["be_rong_ranh"]["width"] - 23.8, abs=1e-12)
            assert res["hai_lo_deu"]["chenh"] == abs(res["lo_trai"]["r"] - res["lo_phai"]["r"])


def test_code_does_not_change_any_original_measurement(job):
    img, old = load_gray(PLATE / "lech_4_xoay_lon.png"), load_job(JOBS / "buoi12_do_luong.json").pipeline
    a, b = old.run(img), job.run(img)
    for name in old.names():
        x, y = (json.loads(json.dumps(r[name].to_dict()["values"])) for r in (a, b))
        assert x == {k: v for k, v in y.items() if k not in b[name].code_units}, name


def test_broken_code_fails_the_step_and_what_depends_on_it(job):
    job_edit.set_code(job, "be_rong_ranh", after('ctx.out["khe_ho"] = 1 / 0'))
    res = job.run(load_gray(PLATE / "train.png"))
    assert res.verdict == LOI and "chia cho 0" in res["be_rong_ranh"].message
    assert res["be_rong_ranh"]["width"] == pytest.approx(24, abs=0.05)                 # số gốc vẫn còn để xem
    assert res.steps["g_khe_ho"].skipped and res.steps["g_rong_ranh"].skipped and res.outputs["khe_ho"] is None


def test_failed_source_skips_the_script(job):
    res = job.run(load_gray(PLATE / "loi_mat_dau_F.png"))
    assert res.steps["hai_lo_deu"].skipped and "bị bỏ qua" in res["hai_lo_deu"].message


def test_script_verdict_counts_for_the_whole_image():
    p = small_job().add_script("s", step('ctx.passed = ctx.inp["m"] > 100'), (ScriptInput("m", "nen", "mean"),))
    assert p.run(scene(150)).verdict == DAT and p.run(scene(50)).verdict == KHONG_DAT


def test_script_without_code_or_wire_is_an_error_not_a_pass():
    p = small_job()
    job_edit.insert_step(p, job_edit.new_script("s"))
    assert "Chưa có code" in p.run(scene(150))["s"].message
    job_edit.add_script_input(p, "nen", "mean", "s", "m")
    job_edit.set_code(p, "s", step('ctx.out["x"] = ctx.inp["m"]'))
    assert p.run(scene(150)).verdict == DAT
    job_edit.remove_step(p, "nen")
    assert p.unwired() == [("s", "m")] and "Chưa nối 'm'" in p.run(scene(150), partial=True)["s"].message
    with pytest.raises(ValueError, match="chưa nối"):
        p.run(scene(150))


def test_code_output_can_drive_a_parameter():
    p = small_job(after('ctx.out["nguong"] = 0.8 * ctx.result["mean"]'))
    p.add_tool("vet", BlobTool(polarity="dark", threshold_mode="fixed", threshold=100, min_area=5), RectROI(45, 10, 70, 60))
    job_edit.link_param(p, "vet", ParamLink("threshold", "nen", "nguong", 40, 200))
    assert p.run(scene(150))["vet"]["threshold"] == pytest.approx(120)


# --- quyền chạy ---

def test_code_from_a_file_does_not_run_until_allowed(tmp_path):
    mark = tmp_path / "da_chay.npy"
    p = small_job(Script(f"np.save({str(mark)!r}, 1)\ndef after_run(ctx):\n    ctx.out['a'] = 1\n"))
    q, _ = load_pipeline(save_pipeline(tmp_path / "a.json", p))
    res = q.run(scene(150))
    assert res.verdict == LOI and "chưa được phép" in res["nen"].message and not mark.exists()
    job_graph(q)
    assert not mark.exists()                                    # vẽ cây cũng không chạy code
    q.code_allowed = True
    assert q.run(scene(150)).verdict == DAT and mark.exists()


# --- lưu / nạp, cây, CSV ---

def test_round_trip_and_version(job, tmp_path):
    q, _ = load_pipeline(save_pipeline(tmp_path / "a.json", job))
    assert q.to_dict() == job.to_dict() and q.to_dict()["version"] == 6
    assert small_job().to_dict()["version"] == 1                # job không có code vẫn mở được bằng bản cũ


def test_tree_shows_code_outputs_with_units(job):
    g = job_graph(job)
    t = g.node("be_rong_ranh").output("khe_ho")
    assert (t.text, t.unit, t.by_code) == ("khe_ho (từ code)", "px", True) and not g.node("be_rong_ranh").output("width").by_code
    assert [t.name for t in g.node("hai_lo_deu").outputs] == ["chenh", "lon_nhat", "passed"]
    assert [t.name for t in g.node("hai_lo_deu").inputs] == ["in:r_trai", "in:r_phai"] and all(k.ok for k in g.links)
    assert g.node("g_khe_ho").output("measured").unit == "px"


def test_gauge_uses_the_unit_written_in_the_code():
    p = small_job(after('ctx.out["angle"] = 3', 'UNITS = {"angle": "%"}\n'))
    p.add_gauge("g", GaugeTool(nominal=3), "nen", field="angle")
    assert p.run(scene(100))["g"]["unit"] == "%" == job_graph(p).node("g").output("measured").unit


def test_csv_has_code_outputs_and_the_job_copy_keeps_the_code(job, tmp_path):
    with ResultLogger(tmp_path / "kq", job) as log:
        run_batch(job, FolderSource(PLATE), log.add)
    with open(tmp_path / "kq" / "ket_qua.csv", encoding="utf-8-sig", newline="") as f:
        rows = {r["anh"]: r for r in csv.DictReader(f)}
    assert float(rows["loi_ranh_27.png"]["khe_ho"]) == pytest.approx(3.2, abs=0.05)
    assert rows["loi_lo_nho.png"]["hai_lo_deu"] == KHONG_DAT and "hai_lo_deu" in rows["loi_lo_nho.png"]["ly_do"]
    assert rows["loi_mat_dau_F.png"]["khe_ho"] == ""
    with open(tmp_path / "kq" / "chi_tiet.csv", encoding="utf-8-sig", newline="") as f:
        units = {(r["buoc"], r["dai_luong"]): r["don_vi"] for r in csv.DictReader(f)}
    assert units["be_rong_ranh", "khe_ho"] == "px"
    assert load_pipeline(tmp_path / "kq" / "job.json")[0].codes() == job.codes()


# --- sửa job ---

def test_new_code_may_not_drop_an_output_in_use(job):
    before = job.to_dict()
    with pytest.raises(ValueError, match=r"khe_ho \(nối tới g_khe_ho\)"):
        job_edit.set_code(job, "be_rong_ranh", after('ctx.out["ten_moi"] = 1'))
    with pytest.raises(ValueError, match=r"passed \(nối tới \[Outputs\]\)"):
        job_edit.set_code(job, "hai_lo_deu", step('ctx.out["chenh"] = 1\nctx.out["lon_nhat"] = 1'))
    with pytest.raises(ValueError, match="khe_ho"):
        job_edit.set_code(job, "be_rong_ranh", None)
    with pytest.raises(ValueError, match="thêm một bước Script"):
        job_edit.set_code(job, "fx_mau", after('ctx.out["a"] = 1'))
    assert job.to_dict() == before


def test_code_on_a_fixture_source_keeps_the_training(job):
    """Code chỉ thêm số, không dời vị trí tool tìm được: Fixture bám vào tool đó không phải train lại."""
    job_edit.set_code(job, "lo_trai", after('ctx.out["duong_kinh"] = 2 * ctx.result["r"]'))
    assert job.trained


def test_script_wires_follow_rename_move_and_refusals(job):
    job_edit.rename_step(job, "lo_trai", "lo_A")
    assert job.step("hai_lo_deu").inputs[0].source == "lo_A"
    assert "dùng kết quả của lo_A" in job_edit.move_error(job, "lo_A", len(job.steps) - 1)
    assert "nằm dưới" in job_edit.script_input_error(job, "hai_lo_deu", "chenh", "hai_lo_deu") + job_edit.param_error(job, "hai_lo_deu", "chenh", "vet_ban")
    assert "nhận số" in job_edit.script_input_error(job, "lo_A", "pose", "hai_lo_deu")
    with pytest.raises(ValueError, match="đã nối"):
        job_edit.add_script_input(job, "lo_A", "r", "hai_lo_deu")
    assert job_edit.add_script_input(job, "g_kc_2lo", "measured", "hai_lo_deu") == "g_kc_2lo"
    job_edit.connect(job, "be_rong_ranh", "khe_ho", "hai_lo_deu", "in:g_kc_2lo")
    assert job.step("hai_lo_deu").inputs[2] == ScriptInput("g_kc_2lo", "be_rong_ranh", "khe_ho")
    job_edit.disconnect(job, "hai_lo_deu", "in:g_kc_2lo")
    assert len(job.step("hai_lo_deu").inputs) == 2


def test_renaming_an_input_updates_the_code(job):
    want = job.run(load_gray(PLATE / "train.png")).outputs
    job_edit.rename_script_input(job, "hai_lo_deu", "r_trai", "a")
    assert 'ctx.inp["a"]' in job.step("hai_lo_deu").script.text and "r_trai" not in job.step("hai_lo_deu").script.text
    assert job.run(load_gray(PLATE / "train.png")).outputs == want
    with pytest.raises(ValueError, match="trùng tên"):
        job_edit.rename_script_input(job, "hai_lo_deu", "a", "r_phai")


def test_wrong_entry_is_refused():
    with pytest.raises(ValueError, match=AFTER_RUN):
        small_job(step('ctx.out["a"] = 1'))
