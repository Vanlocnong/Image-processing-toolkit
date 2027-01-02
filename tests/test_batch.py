"""Buổi 15: nguồn ảnh thư mục, chạy hàng loạt, ghi CSV, nhận loại file job, dòng lệnh."""
import csv
import json
import shutil
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from vision_toolkit import run_folder
from vision_toolkit.core import FixtureError, Pipeline, RectROI, run_batch
from vision_toolkit.core.batch import BatchItem
from vision_toolkit.io.image_source import FolderSource, Frame, list_images, load_gray
from vision_toolkit.io.job_file import job_kind
from vision_toolkit.io.pipeline_file import load_pipeline
from vision_toolkit.io.result_logger import ResultLogger, _Stats, new_run_dir
from vision_toolkit.tools import HistogramTool

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "vision_toolkit" / "jobs"
JOB = JOBS / "buoi12_do_luong.json"
PLATE = ROOT / "samples" / "plate"


def read(path, delimiter=","):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    """Lô 5 ảnh: mất dấu F đứng ĐẦU (cột CSV vẫn phải đủ), tốt, file hỏng, rãnh hỏng, tốt."""
    d = tmp_path_factory.mktemp("lô ảnh")
    for i, stem in enumerate(["loi_mat_dau_F", "train", None, "loi_ranh_27", "lech_2_xoay_nho"], start=1):
        if stem is None:
            (d / f"{i}_hỏng.png").write_bytes(b"khong phai anh")
        else:
            shutil.copy(PLATE / f"{stem}.png", d / f"{i}_{stem}.png")
    (d / "ghi chú.txt").write_text("không phải ảnh", encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def ran(mixed, tmp_path_factory):
    """Chạy lô một lần, nhiều test cùng đọc kết quả."""
    pipe, _ = load_pipeline(JOB)
    out = new_run_dir(tmp_path_factory.mktemp("ra"), pipe.name)
    with ResultLogger(out, pipe, source="lô thử") as log:
        summary = run_batch(pipe, FolderSource(mixed), log.add)
    return pipe, out, summary


# --- nguồn ảnh ---------------------------------------------------------------------------------------

def test_natural_order_and_only_images(tmp_path):
    for n in ("anh_10.png", "anh_2.png", "Anh_1.PNG", "x.txt"):
        (tmp_path / n).write_bytes(b"")
    (tmp_path / "thư mục.png").mkdir()
    assert [f.name for f in list_images(tmp_path)] == ["Anh_1.PNG", "anh_2.png", "anh_10.png"]


def test_folder_source_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        FolderSource(tmp_path / "không có")
    with pytest.raises(ValueError, match="không có ảnh"):
        FolderSource(tmp_path)


def test_file_deleted_midway_becomes_error_frame(mixed, tmp_path):
    shutil.copy(PLATE / "train.png", tmp_path / "a.png")
    src = FolderSource(tmp_path)
    (tmp_path / "a.png").unlink()
    (frame,) = src
    assert frame.image is None and "Không đọc được ảnh" in frame.error


# --- chạy lô ------------------------------------------------------------------------------------------

def test_verdicts_and_bad_image_does_not_stop(ran):
    _, out, s = ran
    assert s.counts == {"ĐẠT": 2, "KHÔNG ĐẠT": 1, "LỖI": 2} and not s.stopped
    rows = read(out / "ket_qua.csv")
    assert [r["ket_luan"] for r in rows] == ["LỖI", "ĐẠT", "LỖI", "KHÔNG ĐẠT", "ĐẠT"]
    assert "Không đọc được ảnh" in rows[2]["ly_do"] and "g_rong_ranh" in rows[3]["ly_do"]
    assert rows[1]["ly_do"] == ""


def test_reason_is_root_cause_only(ran):
    """Mất dấu F kéo theo 2 Fixture + nhiều bước hỏng: chỉ kể bước đầu tiên, nguyên nhân thật."""
    _, out, _ = ran
    reason = read(out / "ket_qua.csv")[0]["ly_do"]
    assert reason.startswith("dinh_vi:") and "|" not in reason


def test_csv_numbers_equal_direct_run(ran, mixed):
    pipe, out, _ = ran
    row = read(out / "ket_qua.csv")[4]
    res = pipe.run(load_gray(mixed / row["anh"]))
    for name in pipe.names():
        if name.startswith("g_"):
            assert float(row[name]) == pytest.approx(res[name]["measured"], abs=5.1e-7)


def test_not_measured_is_blank_not_zero(ran):
    _, out, _ = ran
    rows = read(out / "ket_qua.csv")
    gauges = [k for k in rows[0] if k.startswith("g_")]
    assert len(gauges) == 7
    for i in (0, 2):
        assert all(rows[i][g] == "" for g in gauges)


def test_long_table_has_every_step(ran):
    pipe, out, _ = ran
    rows = read(out / "chi_tiet.csv")
    assert {r["buoc"] for r in rows if r["stt"] == "1"} == set(pipe.names())       # bước lỗi / bỏ qua vẫn có dòng
    g = next(r for r in rows if r["stt"] == "4" and r["buoc"] == "g_rong_ranh")
    assert (g["trang_thai"], g["don_vi"], g["gioi_han_duoi"], g["gioi_han_tren"]) == ("KHÔNG ĐẠT", "px", "23.9", "24.1")
    assert [r["trang_thai"] for r in rows if r["stt"] == "3"] == ["LỖI"]            # file hỏng: đúng một dòng


def test_summary_table(ran):
    _, out, _ = ran
    r = next(r for r in read(out / "tong_hop.csv") if r["phep_do"] == "g_rong_ranh")
    x = [float(v["g_rong_ranh"]) for v in read(out / "ket_qua.csv") if v["g_rong_ranh"]]
    assert (r["so_dat"], r["so_khong_dat"], r["khong_do_duoc"]) == ("2", "1", "2")
    assert float(r["trung_binh"]) == pytest.approx(statistics.mean(x), abs=2e-6)
    assert float(r["sigma"]) == pytest.approx(statistics.stdev(x), abs=2e-6)


def test_job_copy_runs_and_overlays_only_for_bad(ran):
    _, out, _ = ran
    _, info = load_pipeline(out / "job.json")
    assert info["image_source"] == "lô thử"
    assert [f.name for f in sorted((out / "overlay").iterdir())] == ["0001_1_loi_mat_dau_F.png", "0004_4_loi_ranh_27.png"]


def test_stop_keeps_what_was_done(mixed, tmp_path):
    pipe, _ = load_pipeline(JOB)
    seen = []
    with ResultLogger(tmp_path, pipe, overlays="khong") as log:
        s = run_batch(pipe, FolderSource(mixed), lambda i, im: (log.add(i, im), seen.append(i)), lambda: len(seen) == 2)
    assert s.stopped and s.done == 2 and "ĐÃ DỪNG" in s.text()
    assert len(read(tmp_path / "ket_qua.csv")) == 2 and (tmp_path / "tong_hop.csv").is_file()
    assert not (tmp_path / "overlay").exists()


class Frames:
    """Nguồn giả: chứng minh run_batch không cần thư mục (sau này thay bằng camera)."""
    def __init__(self, n):
        self.total = n

    def __iter__(self):
        return (Frame(f"khung {i}", np.full((20, 20), i, np.uint8)) for i in range(self.total))


def histogram_pipe():
    return Pipeline("đo sáng").add_tool("sang", HistogramTool(), RectROI(0, 0, 20, 20))


def test_rows_on_disk_after_each_image(tmp_path):
    """Đọc file TRONG LÚC đang chạy: chương trình tắt đột ngột thì các ảnh trước vẫn còn."""
    pipe = histogram_pipe()
    n = []
    with ResultLogger(tmp_path, pipe) as log:
        run_batch(pipe, Frames(3), lambda i, im: (log.add(i, im), n.append(len(read(tmp_path / "ket_qua.csv")))))
    assert n == [1, 2, 3]


def test_write_error_stops_batch():
    calls = []

    def full_disk(item, image):
        calls.append(item.index)
        raise OSError("No space left on device")
    with pytest.raises(OSError):
        run_batch(histogram_pipe(), Frames(5), full_disk)
    assert calls == [1]


def test_unexpected_exception_in_one_image_is_recorded(monkeypatch):
    pipe, items = histogram_pipe(), []
    real = pipe.run
    monkeypatch.setattr(pipe, "run", lambda im, **kw: 1 / 0 if im[0, 0] == 1 else real(im, **kw))
    run_batch(pipe, Frames(3), lambda i, im: items.append(i))
    assert [i.verdict for i in items] == ["ĐẠT", "LỖI", "ĐẠT"] and "ZeroDivisionError" in items[1].error


def test_empty_or_untrained_pipeline_rejected():
    with pytest.raises(ValueError, match="chưa có bước"):
        run_batch(Pipeline(), Frames(1))
    d = json.loads(JOB.read_text(encoding="utf-8"))
    for s in d["steps"]:
        s.pop("train_pose", None)
    with pytest.raises(FixtureError, match="chưa train"):
        run_batch(Pipeline.from_dict(d), Frames(1))


# --- định dạng file -------------------------------------------------------------------------------------

def test_vietnamese_excel_style(tmp_path):
    pipe, _ = load_pipeline(JOB)
    with ResultLogger(tmp_path, pipe, "viet_nam", "khong") as log:
        log.add(BatchItem(1, "train.png", result=pipe.run(load_gray(PLATE / "train.png"))))
    raw = (tmp_path / "ket_qua.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and raw.count(b"\r\n") == 2 and b"\r\r\n" not in raw
    (r,) = read(tmp_path / "ket_qua.csv", ";")
    assert "." not in r["g_rong_ranh"] and float(r["g_rong_ranh"].replace(",", ".")) == pytest.approx(24.0005, abs=1e-3)


def test_cell_formatting(tmp_path):
    log = ResultLogger(tmp_path, histogram_pipe())
    try:
        assert [log._cell(v) for v in (None, 0.0, -1e-9, 24.5, 100.0, 3, np.float64(1 / 3))] == \
            ["", "0", "0", "24.5", "100", "3", "0.333333"]
    finally:
        log._close_files()


def test_run_dir_never_reused(tmp_path):
    now = datetime(2026, 12, 23, 21, 30)
    a, b = (new_run_dir(tmp_path, 'tấm: "A/B"', now) for _ in range(2))
    assert a.name == "20261223_213000_tấm_ _A_B_" and b.name == a.name + "_2"
    pipe = histogram_pipe()
    with ResultLogger(a, pipe):
        pass
    with pytest.raises(FileExistsError):               # dùng lại thư mục cũ: từ chối, không ghi đè
        ResultLogger(a, pipe)


def test_running_stats_are_stable():
    s = _Stats()
    x = [1e6 + v for v in (0.001, 0.002, 0.003)]
    for v in x:
        s.add(v)
    assert s.sigma == pytest.approx(0.001, rel=1e-3)
    assert _Stats().sigma is None


# --- nhận loại file job -----------------------------------------------------------------------------------

@pytest.mark.parametrize("name, kind", [("buoi12_do_luong", "pipeline"), ("buoi11_tam_chi_tiet", "pipeline"),
                                        ("vidu_blob_parts", "tool"), ("vidu_caliper_bar_slanted", "tool")])
def test_job_kind(name, kind):
    assert job_kind(JOBS / f"{name}.json") == kind


@pytest.mark.parametrize("content", [b"[1, 2]", b"{}", b"{ hong", b"\xff\xfe\x00", b'"chu"'])
def test_job_kind_rejects_other_files(tmp_path, content):
    p = tmp_path / "x.json"
    p.write_bytes(content)
    with pytest.raises(ValueError):
        job_kind(p)


# --- dòng lệnh ----------------------------------------------------------------------------------------------

def test_command_line_exit_codes(tmp_path, capsys):
    good, bad = tmp_path / "tốt", tmp_path / "xấu"
    good.mkdir(), bad.mkdir()
    shutil.copy(PLATE / "train.png", good)
    shutil.copy(PLATE / "loi_ranh_27.png", bad)
    out = tmp_path / "ra"
    assert run_folder.main([str(JOB), str(good), "--out", str(out)]) == 0
    assert run_folder.main([str(JOB), str(bad), "--out", str(out), "--excel-vn"]) == 1
    assert len(list(out.iterdir())) == 2
    assert run_folder.main([str(JOB), str(tmp_path / "không có"), "--out", str(out)]) == 2
    assert run_folder.main([str(JOBS / "vidu_blob_parts.json"), str(good), "--out", str(out)]) == 2
    assert len(list(out.iterdir())) == 2                    # không chạy được thì không để lại thư mục rỗng
    assert "KHÔNG ĐẠT" in capsys.readouterr().out
