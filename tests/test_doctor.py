"""Buổi 9: công cụ "bác sĩ" (python -m vision_toolkit) và cơ chế import."""
import os
import subprocess
import sys
from pathlib import Path

from vision_toolkit import doctor


def run_doctor(cwd: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}   # Windows: ống (pipe) mặc định không phải UTF-8
    return subprocess.run([sys.executable, "-m", "vision_toolkit"], cwd=cwd, capture_output=True, text=True,
                          encoding="utf-8", env=env, timeout=60)


def test_collect_tim_thay_thu_vien_bat_buoc():
    rep = doctor.collect()
    names = {m.name: m for m in rep.modules}
    assert names["numpy"].found and names["cv2"].found
    assert not names["numpy"].shadowed and not names["cv2"].shadowed
    assert Path(rep.package_dir).name == "vision_toolkit"


def test_editable_tro_ve_thu_muc_du_an():
    """Cài -e ⇒ package nạp từ thư mục dự án (cạnh pyproject.toml), không từ site-packages."""
    rep = doctor.collect()
    if rep.editable:
        assert (Path(rep.package_dir).parent / "pyproject.toml").exists()


def test_chay_bang_dash_m(tmp_path):
    r = run_doctor(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "sys.path" in r.stdout and "numpy" in r.stdout
    assert f"[0] {tmp_path}" in r.stdout          # python -m: sys.path[0] = thư mục hiện tại


def test_phat_hien_cv2_bi_che_khuat(tmp_path):
    """Một file cv2.py ở thư mục hiện tại đứng ở sys.path[0] ⇒ thắng OpenCV thật."""
    (tmp_path / "cv2.py").write_text("# file tự đặt tên trùng thư viện\n", encoding="utf-8")
    r = run_doctor(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "CHE KHUẤT" in r.stdout
    assert str(tmp_path / "cv2.py") in r.stdout


def test_inspect_module_khong_ton_tai():
    m = doctor.inspect_module("khong_co_module_nay_xyz", required=False)
    assert not m.found and not m.shadowed


def test_git_info_ngoai_repo(tmp_path):
    """Thư mục không phải repo (hoặc máy không có git) ⇒ available=False, không ném lỗi."""
    assert doctor.git_info(tmp_path).available is False
