"""Đóng gói viewer: build → thêm giấy phép → tự kiểm tra → so số đo với bản mã nguồn → nén .zip.

    python dong_goi/build.py

Kết quả: dist/VisionViewer/ (chạy được ngay) và dist/VisionViewer-<phiên bản>-<hệ điều hành>.zip (để gửi đi).
PyInstaller KHÔNG build chéo: muốn .exe cho Windows thì phải chạy script này trên Windows.
"""
from __future__ import annotations

import importlib.metadata
import json
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from compare_self_test import compare        # cùng thư mục: Python tự thêm thư mục của script vào sys.path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
APP = DIST / "VisionViewer"
EXE = APP / ("VisionViewer.exe" if sys.platform == "win32" else "VisionViewer")
REPORTS = ROOT / "output" / "dong_goi"
LICENSED = ("opencv-python-headless", "numpy", "zxing-cpp", "pyinstaller")


def step(msg: str):
    print(f"\n=== {msg}", flush=True)


def self_test(cmd: list[str], name: str) -> dict:
    """Chạy --self-test, trả báo cáo. subprocess.run luôn chờ, kể cả với .exe kiểu cửa sổ (PowerShell thì không)."""
    report = REPORTS / f"{name}.json"
    report.unlink(missing_ok=True)           # không đọc nhầm báo cáo của lần trước
    # cwd = REPORTS: cố ý không đứng ở thư mục dự án, để lộ lỗi dùng đường dẫn tương đối
    code = subprocess.run([*cmd, "--self-test", str(report), str(REPORTS / f"{name}.png")], cwd=REPORTS,
                          timeout=300).returncode
    if not report.exists():
        sys.exit(f"{name}: không ghi được báo cáo, mã thoát {code}")
    r = json.loads(report.read_text(encoding="utf-8"))
    for c in r["checks"]:
        print(f"  {'OK ' if c['ok'] else 'HỎNG'}  {c['name']}: {c['detail']}")
    if code or not r["ok"]:
        sys.exit(f"{name}: tự kiểm tra KHÔNG đạt (mã thoát {code})")
    return r


def copy_licenses():
    out = APP / "licenses"
    # Gói pip của PySide6 không kèm file giấy phép, nên chép bản LGPL/GPL để sẵn trong dự án.
    shutil.copytree(ROOT / "dong_goi" / "licenses", out)
    for dist in LICENSED:
        files = [f for f in importlib.metadata.files(dist) or []
                 if ".dist-info" in f.parts[0] and any(w in f.name.upper() for w in ("LICENSE", "COPYING", "NOTICE"))]
        for f in files:
            shutil.copyfile(f.locate(), out / "__".join((dist, *f.parts[1:])))    # giữ thư mục con: numpy có nhiều LICENSE.txt
        print(f"  {dist}: {len(files)} file")
    lic = Path(sysconfig.get_path("stdlib")).parent / "LICENSE.txt"        # Python cho Windows để file này ở gốc
    if lic.is_file():
        shutil.copyfile(lic, out / "Python__LICENSE.txt")
    shutil.copyfile(ROOT / "dong_goi" / "DOC_TRUOC.txt", APP / "DOC_TRUOC.txt")


def folder_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def main() -> int:
    if sys.stdout.encoding.lower() != "utf-8":       # console Windows có thể là cp1252, không in được tiếng Việt
        sys.stdout.reconfigure(encoding="utf-8")
    REPORTS.mkdir(parents=True, exist_ok=True)
    step("1/5 Tự kiểm tra bản mã nguồn")
    src = self_test([sys.executable, "-m", "vision_toolkit.gui.viewer"], "nguon")
    step("2/5 PyInstaller")
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", "WARN",
                    "--distpath", str(DIST), "--workpath", str(ROOT / "build"),
                    str(ROOT / "dong_goi" / "vision_viewer.spec")], check=True, cwd=ROOT)
    step("3/5 Giấy phép + hướng dẫn")
    copy_licenses()
    step("4/5 Tự kiểm tra bản đóng gói, so số đo với bản mã nguồn")
    exe = self_test([str(EXE)], "exe")
    if not exe["frozen"]:
        sys.exit("Báo cáo không phải của bản đóng gói")
    diff = compare(src["numbers"], exe["numbers"])
    if diff:
        sys.exit("Số đo của bản đóng gói KHÁC bản mã nguồn:\n  " + "\n  ".join(diff[:20]))
    print(f"  {len(exe['numbers'])} số: giống hệt")
    step("5/5 Nén")
    name = f"VisionViewer-{exe['version']}-{sysconfig.get_platform()}"
    z = Path(shutil.make_archive(str(DIST / name), "zip", DIST, "VisionViewer"))
    print(f"  Thư mục {folder_mb(APP):.0f} MB, zip {z.stat().st_size / 1e6:.0f} MB\n  {z}")
    big = sorted((f for f in APP.rglob("*") if f.is_file()), key=lambda f: -f.stat().st_size)[:12]
    for f in big:
        print(f"    {f.stat().st_size / 1e6:6.1f} MB  {f.relative_to(APP)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
