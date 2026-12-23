"""Test phần chuẩn bị cho đóng gói (buổi 13). Bản thân file .exe được kiểm bởi dong_goi/build.py."""
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QMessageBox     # noqa: E402

from vision_toolkit.gui import app_paths, crash_log, self_test, viewer   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dong_goi"))
from compare_self_test import compare                       # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """Giả làm bản đóng gói. PyInstaller đặt frozen, _MEIPASS; sys.executable là chính file .exe."""
    monkeypatch.setattr(sys, "executable", str(tmp_path / "goi" / "VisionViewer.exe"))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "goi"), raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "nha"))
    return tmp_path


# --- đường dẫn ---

def test_paths_from_source_unchanged():
    assert not app_paths.is_frozen()
    assert app_paths.resource_root() == ROOT
    assert app_paths.user_jobs_dir() == app_paths.open_jobs_dir() == ROOT / "vision_toolkit" / "jobs"


def test_frozen_user_jobs_outside_app_folder(app, frozen):
    assert app_paths.resource_root() == frozen / "goi"
    user = app_paths.user_jobs_dir()
    assert user.parts[-2:] == ("VisionToolkit", "jobs")
    assert not user.is_relative_to(app_paths.resource_root())     # cập nhật bản mới không xóa job của người dùng


def test_open_dialog_prefers_user_jobs_once_they_exist(frozen, monkeypatch):
    mine = frozen / "cua_toi"
    monkeypatch.setattr(app_paths, "user_jobs_dir", lambda: mine)
    assert app_paths.open_jobs_dir() == app_paths.bundled_jobs_dir()
    mine.mkdir()
    assert app_paths.open_jobs_dir() == app_paths.bundled_jobs_dir()      # thư mục rỗng: vẫn hiện job mẫu
    (mine / "a.json").write_text("{}")
    assert app_paths.open_jobs_dir() == mine


def test_image_ref_round_trip(tmp_path):
    inside = ROOT / "samples" / "plate" / "train.png"
    assert app_paths.image_ref(inside) == "samples/plate/train.png"
    assert app_paths.resolve_image("samples/plate/train.png") == inside
    outside = tmp_path / "a.png"
    assert app_paths.resolve_image(app_paths.image_ref(outside)) == outside
    assert app_paths.image_ref(None) is None and app_paths.resolve_image(None) is None


def test_tool_file_opens_its_image_from_any_folder(app, tmp_path, monkeypatch):
    """Lỗi có sẵn: ảnh tương đối trong file Tool từng tính từ thư mục hiện tại, nên bấm đúp .exe là không mở được."""
    monkeypatch.chdir(tmp_path)
    w = viewer.MainWindow()
    assert w.load_tool_file(ROOT / "vision_toolkit" / "jobs" / "vidu_blob_parts.json")
    assert w.image is not None and w.last_result.success
    out = tmp_path / "luu.json"
    assert w.save_tool_file(out)
    assert json.loads(out.read_text("utf-8"))["image"] == "samples/images/parts.png"
    w.close()


def test_save_failure_shows_message_not_crash(app, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[1]))
    w = viewer.MainWindow()
    w.load_pipeline_file(ROOT / "vision_toolkit" / "jobs" / "buoi12_do_luong.json")
    assert not w.save_pipeline_file(tmp_path / "khong_co" / "job.json")
    monkeypatch.setattr(w, "_ask_image", lambda *a: "giu")     # buổi 15: đang mở ảnh khác thì viewer hỏi; ở đây trả lời thay
    w.load_tool_file(ROOT / "vision_toolkit" / "jobs" / "vidu_blob_parts.json")
    assert not w.save_tool_file(tmp_path / "khong_co" / "tool.json")
    assert len(shown) == 2
    w.close()


# --- log lỗi ---

@pytest.fixture
def hook(tmp_path):
    old = sys.excepthook
    log = tmp_path / "sau" / "viewer.log"
    yield log
    sys.excepthook = old


def _raise_into_hook(msg):
    try:
        raise RuntimeError(msg)
    except RuntimeError as exc:
        sys.excepthook(type(exc), exc, exc.__traceback__)


def test_crash_log_without_console(app, hook, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: shown.append(a[2]))
    monkeypatch.setattr(sys, "stderr", None)              # đúng như trong .exe kiểu cửa sổ
    crash_log.install(hook, "Vision Toolkit thử")
    _raise_into_hook("hỏng ở đây")
    text = hook.read_text("utf-8")
    assert "hỏng ở đây" in text and "_raise_into_hook" in text and "Vision Toolkit thử" in text
    assert len(shown) == 1 and str(hook) in shown[0]


def test_crash_log_one_dialog_at_a_time(app, hook, monkeypatch):
    shown = []

    def critical(*a, **k):
        shown.append(a[2])
        _raise_into_hook("lỗi khi hộp thoại đang mở")
    monkeypatch.setattr(QMessageBox, "critical", critical)
    crash_log.install(hook, "v")
    _raise_into_hook("lỗi đầu")
    assert len(shown) == 1
    assert "lỗi khi hộp thoại đang mở" in hook.read_text("utf-8")      # vẫn ghi log


def test_crash_log_restarts_when_too_big(tmp_path, monkeypatch):
    monkeypatch.setattr(crash_log, "MAX_BYTES", 10)
    p = tmp_path / "a.log"
    assert crash_log.write_log(p, "x" * 50) and crash_log.write_log(p, "moi")
    assert p.read_text("utf-8") == "moi"
    (tmp_path / "file").write_text("")
    assert not crash_log.write_log(tmp_path / "file" / "a.log", "x")   # không ghi được: báo False, không văng


# --- tự kiểm tra ---

def test_self_test_passes_and_detects_failure(app, tmp_path, monkeypatch):
    out, png = tmp_path / "ok.json", tmp_path / "ok.png"
    assert self_test.run(out, png) == 0 and png.stat().st_size > 10_000
    good = json.loads(out.read_text("utf-8"))
    assert good["ok"] and not good["frozen"] and len(good["numbers"]) > 1000
    assert compare(good["numbers"], good["numbers"]) == []

    # Gói thiếu file dữ liệu: phải báo HỎNG, không được treo ở hộp thoại và không được báo đạt.
    monkeypatch.setattr(app_paths, "resource_root", lambda: tmp_path)
    before = QMessageBox.warning
    assert self_test.run(tmp_path / "hong.json") == 1
    assert QMessageBox.warning is before
    bad = json.loads((tmp_path / "hong.json").read_text("utf-8"))
    assert not bad["ok"] and not bad["checks"][0]["ok"]


def test_outside_files_flags_borrowed_modules(frozen):
    """Giả đóng gói nhưng module nạp từ site-packages của máy: đúng tình huống "máy mình chạy, máy khác không"."""
    assert any("numpy" in f for f in self_test.outside_files())


def test_compare_finds_differences():
    a = {"x": 1.0, "y": 2.0, "n": float("nan")}
    assert compare(a, dict(a)) == []
    assert compare(a, {**a, "x": 1.0 + 1e-6})
    assert compare(a, {"x": 1.0, "n": float("nan")})
    assert compare({}, {})                                # không có số nào thì không phải là "giống nhau"


def test_parse_self_test_args():
    assert viewer._parse_self_test([]) is None and viewer._parse_self_test(["anh.png"]) is None
    assert viewer._parse_self_test(["--self-test", "a.json", "b.png"]) == ("a.json", "b.png")


# --- cấu hình đóng gói ---

def test_every_data_source_in_spec_exists():
    text = (ROOT / "dong_goi" / "vision_viewer.spec").read_text("utf-8")
    sources = re.findall(r'\(str\(ROOT / "([^"]+)"\)', text)
    assert len(sources) >= 4 and all(list(ROOT.glob(s)) for s in sources)


def test_about_text_has_paths_and_versions(app):
    w = viewer.MainWindow()
    text = w.about_text()
    assert "mã nguồn" in text and str(app_paths.log_file()) in text and "LGPL" in text
    w.close()
