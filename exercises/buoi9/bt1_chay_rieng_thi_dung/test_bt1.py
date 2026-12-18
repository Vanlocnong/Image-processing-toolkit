"""Xanh khi: import do_be_rong KHÔNG in gì và KHÔNG đổi ngưỡng; chạy riêng vẫn có demo; trạm đo PASS."""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}


def py(*args):
    return subprocess.run([sys.executable, *args], cwd=HERE, capture_output=True, text=True, encoding="utf-8",
                          env=ENV, timeout=60)


def test_import_khong_in_gi_va_giu_nguong_128():
    r = py("-c", "import do_be_rong as m; print('NGUONG', m.NGUONG)")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "NGUONG 128", f"import mà in ra / đổi ngưỡng:\n{r.stdout}"


def test_tram_do_pass():
    r = py("kiem_tra_san_pham.py")
    assert r.returncode == 0, r.stderr
    assert "PASS" in r.stdout and "[demo]" not in r.stdout, r.stdout


def test_chay_rieng_van_co_demo():
    r = py("do_be_rong.py")
    assert r.returncode == 0, r.stderr
    assert "[demo]" in r.stdout


def test_demo_van_dung_nguong_60():
    """Demo ảnh tối phải vẫn đo đúng ~40 px (ngưỡng 60 vẫn phải áp dụng khi chạy riêng)."""
    r = py("do_be_rong.py")
    w = float(r.stdout.split("=")[1].split("px")[0])
    assert abs(w - 40.0) < 0.05, r.stdout
