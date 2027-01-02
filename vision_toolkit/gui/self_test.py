"""Bản đóng gói tự kiểm tra chính nó (buổi 13).

    VisionViewer.exe --self-test bao_cao.json          (hoặc: python -m vision_toolkit.gui.viewer --self-test ...)

Mở viewer thật, chạy job mẫu trên cả bộ ảnh tấm chi tiết, thử từng việc hay hỏng khi đóng gói, ghi kết quả ra file
JSON. Mã thoát 0 = đạt hết. Bản .exe không có console nên phải ghi ra file, print() không đi đâu cả.

Báo cáo có mọi số đo, nên chạy một lần từ mã nguồn, một lần từ .exe rồi so (dong_goi/compare_self_test.py) là biết
đóng gói có làm đổi kết quả đo không.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
import time
import traceback
from pathlib import Path

from .. import __version__
from ..core.pipeline import DAT, KHONG_DAT, LOI
from . import app_paths

EXPECTED = {     # kết luận đúng của job buổi 12 trên từng ảnh (docs/buoi12_gauge.md, mục 4)
    "train": DAT, "lech_1_doi": DAT, "lech_2_xoay_nho": DAT, "lech_3_xoay_am": DAT, "lech_4_xoay_lon": DAT,
    "lech_5_nguoc": DAT, "lech_6_xoay_lech": DAT,
    "loi_lo_khoan_lech": KHONG_DAT, "loi_lo_nho": KHONG_DAT, "loi_ranh_27": KHONG_DAT, "loi_vet_ban": KHONG_DAT,
    "loi_mat_dau_F": LOI,
}
TOOL_JOBS = ("vidu_blob_parts", "vidu_caliper_bar_slanted", "vidu_circlefinder_circle_defect", "vidu_mtf_edge_slanted")


def _numbers(value, prefix: str, out: dict) -> None:
    """Gom mọi số trong dict lồng nhau thành {"a.b.0.c": số}."""
    if isinstance(value, dict):
        for k, v in value.items():
            if k != "elapsed_ms":                       # thời gian chạy đổi mỗi lần, không phải số đo
                _numbers(v, f"{prefix}.{k}", out)
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _numbers(v, f"{prefix}.{i}", out)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        out[prefix] = float(value)


def _inside(path: str, roots: list[Path]) -> bool:
    p = Path(path).resolve()
    return any(p.is_relative_to(r) for r in roots)


def loaded_dlls() -> list[str]:
    """Mọi file .dll/.pyd tiến trình này đang nạp (chỉ Windows)."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    psapi.EnumProcessModules.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE), wintypes.DWORD,
                                         ctypes.POINTER(wintypes.DWORD)]
    mods, need = (wintypes.HMODULE * 4096)(), wintypes.DWORD()
    if not psapi.EnumProcessModules(k32.GetCurrentProcess(), mods, ctypes.sizeof(mods), ctypes.byref(need)):
        raise ctypes.WinError(ctypes.get_last_error())
    out, buf = [], ctypes.create_unicode_buffer(32768)
    for h in mods[:need.value // ctypes.sizeof(wintypes.HMODULE)]:
        if k32.GetModuleFileNameW(h, buf, len(buf)):
            out.append(buf.value)
    return out


def outside_files() -> list[str]:
    """File mà bản đóng gói đang mượn từ BÊN NGOÀI thư mục của nó. Khác rỗng ⇒ sang máy khác có thể không chạy.

    DLL trong C:\\Windows (hệ điều hành, driver) thì máy nào cũng có, không tính."""
    app = [app_paths.resource_root().resolve(), Path(sys.executable).resolve().parent]
    # Đường dẫn tương đối: module nén trong kho của PyInstaller, chỉ là cái tên chứ không phải file trên đĩa.
    bad = [f for m in list(sys.modules.values())
           if (f := getattr(m, "__file__", None)) and Path(f).is_absolute() and not _inside(f, app)]
    if sys.platform == "win32":
        ok = app + [Path(os.environ.get("SystemRoot", r"C:\Windows")).resolve()]
        bad += [f for f in loaded_dlls() if not _inside(f, ok)]
    return sorted(set(bad))


def run(report_path: str | Path, screenshot: str | Path | None = None) -> int:
    """Chạy mọi bước; bước hỏng không chặn bước sau. Trả 0 nếu đạt hết, 1 nếu có bước hỏng."""
    from PySide6.QtWidgets import QApplication, QMessageBox
    checks: list[dict] = []
    numbers: dict[str, float] = {}
    # Hộp thoại sẽ treo vô hạn vì không ai bấm OK: trong lúc tự kiểm tra, biến nó thành lỗi.
    saved_warning = QMessageBox.warning

    def no_dialog(_parent, title, text, *a, **k):
        raise AssertionError(f"hộp thoại: {title}: {text}")

    def check(name, fn):
        try:
            checks.append({"name": name, "ok": True, "detail": str(fn() or "")})
        except Exception as exc:
            checks.append({"name": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}",
                           "traceback": traceback.format_exc()})

    from .viewer import MainWindow
    app = QApplication.instance()
    win = MainWindow()
    win.show()
    app.processEvents()
    root = app_paths.resource_root()

    def open_job():
        assert win.load_pipeline_file(app_paths.bundled_jobs_dir() / "buoi12_do_luong.json"), "không mở được job"
        assert win.image is not None, "không mở được ảnh train ghi trong job"
        return f"{len(win.pipeline.steps)} bước"

    def plate(stem):
        assert win.open_image(root / "samples" / "plate" / f"{stem}.png")
        res = win.pipeline_result
        _numbers(res.to_dict()["steps"], f"plate.{stem}", numbers)
        assert res.verdict == EXPECTED[stem], f"ra {res.verdict}, đúng phải là {EXPECTED[stem]}"
        return res.verdict

    def tool_job(stem):
        fresh = MainWindow()                # cửa sổ mới: thử cả việc tự mở ảnh theo đường dẫn tương đối
        try:
            assert fresh.load_tool_file(app_paths.bundled_jobs_dir() / f"{stem}.json"), "không mở được file"
            assert fresh.image is not None, "không tự mở được ảnh ghi trong file"
            r = fresh.last_result
            assert r is not None and r.success, "tool không chạy được"
            _numbers(r.to_dict(), f"tool.{stem}", numbers)
            return r.tool_name
        finally:
            fresh.close()

    def batch_folder():
        """Chạy cả thư mục qua đúng cửa sổ + luồng phụ, đọc lại CSV: cùng kết luận với khi mở từng ảnh."""
        import csv
        dlg = win.open_batch_dialog()
        dlg.folder_edit.setText(str(root / "samples" / "plate"))
        dlg.style_combo.setCurrentIndex(dlg.style_combo.findData("quoc_te"))
        assert dlg.start(), dlg.status.text()
        while dlg.running:
            app.processEvents()
            time.sleep(0.01)
        assert dlg.summary is not None, dlg.status.text()
        with open(dlg.run_dir / "ket_qua.csv", encoding="utf-8-sig", newline="") as f:
            got = {Path(r["anh"]).stem: r["ket_luan"] for r in csv.DictReader(f)}
        dlg.close()
        assert got == EXPECTED, f"kết luận trong CSV sai: {got}"
        return dlg.summary.text()

    def calibrate_and_measure():
        """Tìm tấm mẫu qua đúng hộp thoại hiệu chuẩn, gắn vào job đo mm, chạy ảnh tốt và ảnh lỗi."""
        from .calibration_dialog import CalibrationDialog
        fresh = MainWindow()
        try:
            assert fresh.open_image(root / "samples" / "calib" / "tam_mau.png")
            dlg = CalibrationDialog(fresh.image, "", fresh)
            assert dlg.compute(), dlg.status.text()
            fresh.apply_calibration_dialog(dlg)
            assert fresh.load_pipeline_file(app_paths.bundled_jobs_dir() / "buoi18_do_mm.json")
            fresh.set_calibration(dlg.calibration)
            assert fresh.attach_calibration()
            for stem, want in (("vat_trai", DAT), ("loi_ranh_rong", KHONG_DAT)):
                assert fresh.open_image(root / "samples" / "calib" / "vat" / f"{stem}.png")
                res = fresh.pipeline_result
                _numbers(res.to_dict()["steps"], f"calib.{stem}", numbers)
                assert res.verdict == want, f"{stem} ra {res.verdict}, đúng phải là {want}"
            return dlg.calibration.summary()
        finally:
            fresh.close()

    def save_unicode():
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "Thư mục có dấu" / "job thử.json"
            p.parent.mkdir()
            win.save_pipeline_file(p)
            assert win.load_pipeline_file(p), "không mở lại được"
        return "lưu + mở lại OK"

    def full_job():
        """Job buổi 19: mở một file là cửa sổ chạy thư mục đã điền sẵn, lưu ra chỗ khác rồi mở lại vẫn đủ."""
        fresh = MainWindow()
        try:
            assert fresh.load_pipeline_file(app_paths.bundled_jobs_dir() / "buoi19_do_mm_ca_thu_muc.json")
            assert fresh.pipeline_result.verdict == DAT, fresh.pipeline_result.verdict
            dlg = fresh.open_batch_dialog()
            assert Path(dlg.folder_edit.text()).is_dir(), f"không thấy {dlg.folder_edit.text()}"
            assert dlg.current_config() == fresh.run_config, "ô trong cửa sổ khác với file job"
            with tempfile.TemporaryDirectory() as d:
                run = fresh.run_config
                assert fresh.save_pipeline_file(Path(d) / "a.json") and fresh.load_pipeline_file(Path(d) / "a.json")
                assert fresh.run_config == run and not fresh.unsaved_changes()
            return f"thư mục {run.image_folder}, CSV {run.csv_style}"
        finally:
            fresh.close()

    def tool_tree():
        """Cây tool buổi 20: đủ bước, đủ dây, không dây nào sai kiểu, vẽ được."""
        t = win.pipe_tree
        assert t.topLevelItemCount() == len(win.pipeline.steps) + 2, f"cây có {t.topLevelItemCount()} nút"
        assert t.graph.links and all(k.ok for k in t.graph.links), "có dây sai kiểu"
        assert len(t.paths()) == len(t.graph.links) and not t.grab().isNull()
        return f"{len(t.graph.nodes)} nút, {len(t.graph.links)} dây"

    def edit_job():
        """Sửa job buổi 21: xóa một Fixture thì job phải LỖI (không được đo tiếp với ROI đứng yên), hoàn tác thì ĐẠT lại."""
        fresh = MainWindow()
        try:
            assert fresh.load_pipeline_file(app_paths.bundled_jobs_dir() / "buoi12_do_luong.json")
            assert fresh.remove_step("fx_mau") and fresh.pipeline_result.verdict != DAT, "xóa Fixture mà vẫn ĐẠT"
            fresh.undo()
            assert fresh.pipeline_result.verdict == DAT and not fresh.unsaved_changes(), "hoàn tác không về như cũ"
            assert not fresh.connect_wire("lo_trai", "pose", "g_song_song", "src0"), "nối được dây sai kiểu"
            return "xóa, hoàn tác, chặn dây sai kiểu"
        finally:
            fresh.close()

    def linked_params():
        """Buổi 22: ngưỡng đi theo độ sáng nền, đèn hỏng thì LỖI; sửa tool trong job rồi hoàn tác."""
        fresh = MainWindow()
        try:
            assert fresh.load_pipeline_file(app_paths.bundled_jobs_dir() / "buoi22_nguong_theo_nen.json")
            for stem, want in (("tot_den_080", DAT), ("vet_den_135", KHONG_DAT), ("den_hong_040", LOI)):
                assert fresh.open_image(root / "samples" / "anh_sang" / f"{stem}.png")
                res = fresh.pipeline_result
                assert res.verdict == want, f"{stem} ra {res.verdict}, đúng phải là {want}"
                for name, value in res.outputs.items():
                    if value is not None:
                        numbers[f"den.{stem}.{name}"] = float(value)
            assert fresh.begin_step_edit("vet_ban"), "không mở được bước để sửa"
            fresh.form.set_value("min_area", 30)
            assert fresh.apply_step_edit() and fresh.pipeline.step("vet_ban").tool.min_area == 30, "sửa tool không vào job"
            fresh.undo()
            assert not fresh.unsaved_changes(), "hoàn tác không về như cũ"
            return "ngưỡng theo nền, giới hạn, sửa tool trong job"
        finally:
            fresh.close()

    def code_in_job():
        """Buổi 23: code sau tool và bước Script chạy được, module cho phép có đủ trong gói, vòng lặp vô tận bị dừng."""
        from ..core.script import MODULES, Script, ScriptError, run_tool_script
        from ..core.tool import ToolResult
        fresh = MainWindow()
        try:
            assert fresh.load_pipeline_file(app_paths.bundled_jobs_dir() / "buoi23_code.json")
            for stem, want in (("train", DAT), ("loi_lo_nho", KHONG_DAT)):
                assert fresh.open_image(root / "samples" / "plate" / f"{stem}.png")
                res = fresh.pipeline_result
                assert res.verdict == want, f"{stem} ra {res.verdict}, đúng phải là {want}"
                for name, value in res.outputs.items():
                    numbers[f"code.{stem}.{name}"] = float(value)
        finally:
            fresh.close()
        lines = "".join(f"import {m}\n" for m in MODULES)
        got = run_tool_script(Script(lines + "def after_run(ctx):\n    ctx.out['x'] = statistics.mean([1, numpy.sqrt(9.0)])"), ToolResult("t"))
        assert got.values == {"x": 2.0}, got.values
        try:
            run_tool_script(Script("def after_run(ctx):\n    ctx.out['x'] = 1\n    while True: pass"), ToolResult("t"))
        except ScriptError as exc:
            return f"dừng vòng lặp vô tận: {exc}"
        raise AssertionError("vòng lặp vô tận không bị dừng")

    def codes_and_text():
        """Buổi 24: đọc mã, đọc chữ, so hai chuỗi; dạy lại một dòng chữ. Thư viện giải mã phải có trong gói."""
        fresh = MainWindow()
        try:
            assert fresh.load_pipeline_file(app_paths.bundled_jobs_dir() / "buoi24_ma_va_chu.json")
            for stem, want in (("tot_xoay", DAT), ("loi_in_nham", KHONG_DAT), ("loi_ma_hong", LOI)):
                assert fresh.open_image(root / "samples" / "ma_va_chu" / f"{stem}.png")
                res = fresh.pipeline_result
                assert res.verdict == want, f"{stem} ra {res.verdict}, đúng phải là {want}"
                _numbers(res.to_dict()["steps"], f"nhan.{stem}", numbers)
            assert res.outputs["chu_in"] == "VT24A00187", res.outputs
            return f"đọc được {res.outputs['chu_in']}"
        finally:
            fresh.close()

    def geometry():
        """Buổi 25: góc tấm, đường nối hai lỗ, vòng tròn qua ba góc; lỗ khoan lệch 1 px phải KHÔNG ĐẠT."""
        fresh = MainWindow()
        try:
            assert fresh.load_pipeline_file(app_paths.bundled_jobs_dir() / "buoi25_dung_hinh.json")
            for stem, want in (("lech_4_xoay_lon", DAT), ("loi_lo_khoan_lech", KHONG_DAT), ("loi_mat_dau_F", LOI)):
                assert fresh.open_image(root / "samples" / "plate" / f"{stem}.png")
                res = fresh.pipeline_result
                assert res.verdict == want, f"{stem} ra {res.verdict}, đúng phải là {want}"
                for name, value in res.outputs.items():
                    if value is not None:
                        numbers[f"hinh.{stem}.{name}"] = float(value)
            return "góc, đường, vòng tròn dựng từ số đo"
        finally:
            fresh.close()

    def bayer_and_raw():
        """Buổi 26: job đo trên ảnh Bayer, file RAW kèm .json, và ghi ngược ra RAW."""
        from ..io.raw_file import RawConfig, load_raw_gray, save_gray_as_raw
        fresh, folder = MainWindow(), root / "samples" / "bayer"
        try:
            for job, files in (("buoi26_anh_bayer", (("lech_4_xoay_lon.png", DAT), ("loi_ranh_27.png", KHONG_DAT), ("loi_mat_dau_F.png", LOI))),
                               ("buoi12_do_luong", (("raw/train.raw", DAT), ("raw/loi_ranh_27.raw", KHONG_DAT)))):
                assert fresh.load_pipeline_file(app_paths.bundled_jobs_dir() / f"{job}.json")
                for name, want in files:
                    assert fresh.open_image(folder / name)
                    res = fresh.pipeline_result
                    assert res.verdict == want, f"{name} ra {res.verdict}, đúng phải là {want}"
                    if want != LOI:
                        numbers[f"bayer.{name}.rong_ranh"] = float(res["g_rong_ranh"]["measured"])
            with tempfile.TemporaryDirectory() as d:
                gray = fresh.image
                save_gray_as_raw(Path(d) / "a.raw", gray, RawConfig(640, 480, 10, "GRBG", "mipi", method="neutral"))
                assert (load_raw_gray(Path(d) / "a.raw") == gray).all(), "ghi rồi đọc lại RAW không ra ảnh cũ"
            return "Bayer, RAW 10 bit, RAW 12 bit nén MIPI"
        finally:
            fresh.close()

    def user_dir_writable():
        d = app_paths.user_jobs_dir()
        d.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=d):
            pass
        return str(d)

    def self_contained():
        if not app_paths.is_frozen():
            return "bỏ qua (đang chạy từ mã nguồn)"
        bad = outside_files()
        assert not bad, "đang dùng file bên ngoài gói: " + "; ".join(bad[:10])
        return "mọi module và DLL nằm trong gói hoặc của Windows"

    try:
        QMessageBox.warning = staticmethod(no_dialog)
        check("mở job mẫu + ảnh train", open_job)
        for stem in EXPECTED:
            check(f"ảnh {stem}", lambda s=stem: plate(s))
        check("chạy cả thư mục, ghi CSV", batch_folder)
        for stem in TOOL_JOBS:
            check(f"tool {stem}", lambda s=stem: tool_job(s))
        check("hiệu chuẩn px → mm + job đo mm", calibrate_and_measure)
        check("đường dẫn có dấu tiếng Việt", save_unicode)
        check("cấu hình job: mở là chạy được ngay", full_job)
        check("cây tool", tool_tree)
        check("sửa job trên cây", edit_job)
        check("số đo vào tham số, [Outputs], sửa tool", linked_params)
        check("code trong job", code_in_job)
        check("đọc mã và chữ in", codes_and_text)
        check("dựng hình từ số đo", geometry)
        check("ảnh Bayer và RAW", bayer_and_raw)
        check("ghi được vào thư mục người dùng", user_dir_writable)
        check("có đủ ảnh mẫu và icon", lambda: _bundled(root))
        check("không mượn file ngoài gói", self_contained)
        if screenshot:
            def shot():
                win.open_image(root / "samples" / "plate" / "loi_lo_khoan_lech.png")
                app.processEvents()
                assert win.grab().save(str(screenshot)), "không lưu được ảnh"
            check("chụp cửa sổ", shot)
    finally:
        QMessageBox.warning = saved_warning
        win.close()

    ok = all(c["ok"] for c in checks)
    report = {"ok": ok, "version": __version__, "frozen": app_paths.is_frozen(),
              "python": platform.python_version(), "os": platform.platform(), "libs": lib_versions(),
              "checks": checks, "numbers": numbers}
    Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if ok else 1


def _bundled(root: Path) -> str:
    n = {d: len(list((root / "samples" / d).glob("*.png"))) for d in ("images", "plate", "public", "sfr", "calib", "calib/vat", "anh_sang", "ma_va_chu", "bayer")}
    assert all(n.values()), f"thiếu ảnh mẫu: {n}"
    assert app_icon_path().is_file(), "thiếu icon"
    return str(n)


def app_icon_path() -> Path:
    return app_paths.resource_root() / "vision_toolkit" / "gui" / "vision_viewer.ico"


def lib_versions() -> dict[str, str]:
    """Lấy từ chính thư viện, không từ importlib.metadata: bản đóng gói không chắc có metadata."""
    import cv2
    import numpy
    import PySide6
    return {"numpy": numpy.__version__, "opencv": cv2.__version__, "PySide6": PySide6.__version__}
