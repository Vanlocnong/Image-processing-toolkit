"""Xanh khi repo_nhap/ đã gộp xong tang-nguong vào main, giữ cả hai thay đổi, không còn dấu xung đột."""
import shutil
import subprocess
from pathlib import Path

import pytest

NHAP = Path(__file__).parent / "repo_nhap"
pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="cần git trong PATH")


def git(*args):
    return subprocess.run(["git", *args], cwd=NHAP, capture_output=True, text=True, encoding="utf-8").stdout.strip()


@pytest.fixture(scope="module", autouse=True)
def co_repo():
    if not (NHAP / ".git").exists():
        pytest.fail("Chưa có repo_nhap/. Chạy trước: python exercises\\buoi9\\bt2_xung_dot_merge\\tao_repo_nhap.py")


def test_dang_o_main_va_merge_xong():
    assert git("rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert not (NHAP / ".git" / "MERGE_HEAD").exists(), "merge còn dở: sửa file, git add, rồi git commit"


def test_tang_nguong_da_vao_lich_su_main():
    """Đã có một merge commit (2 commit cha) gộp tang-nguong vào main."""
    gop = git("rev-list", "--merges", "HEAD").split()
    assert gop, "chưa có merge commit nào trên main (cần git merge tang-nguong)"
    r = subprocess.run(["git", "merge-base", "--is-ancestor", "tang-nguong", "HEAD"], cwd=NHAP)
    assert r.returncode == 0, "nhánh tang-nguong chưa nằm trong lịch sử của main"


def test_khong_con_dau_xung_dot():
    s = (NHAP / "cau_hinh_job.py").read_text(encoding="utf-8")
    for dau in ("<<<<<<<", "=======", ">>>>>>>"):
        assert dau not in s, f"còn dấu {dau} trong cau_hinh_job.py"


def test_giu_ca_hai_thay_doi():
    ns = {}
    exec((NHAP / "cau_hinh_job.py").read_text(encoding="utf-8"), ns)
    assert ns["CALIPER"] == dict(nguong_canh=35, sigma=1.5, so_canh=2)
    assert ns["DUNG_SAI_MM"] == 0.02
    assert (NHAP / "GHI_CHU.txt").exists(), "file GHI_CHU.txt của nhánh tang-nguong bị mất"


def test_thu_muc_sach():
    assert git("status", "--porcelain") == "", "còn thay đổi chưa commit"
