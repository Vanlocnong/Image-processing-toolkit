"""Tạo một repo git NHÁP (repo_nhap/) có sẵn một xung đột merge để tập gỡ. Không đụng tới repo thật.

Chạy lại bất cứ lúc nào để làm lại từ đầu (repo_nhap/ cũ bị xóa).
"""
import shutil
import stat
import subprocess
import sys
from pathlib import Path

NHAP = Path(__file__).parent / "repo_nhap"

GOC = '''"""Tham số job đo bề rộng chốt (giả lập)."""

CALIPER = dict(nguong_canh=20, sigma=1.0, so_canh=2)

DUNG_SAI_MM = 0.02
'''


def git(*args):
    subprocess.run(["git", *args], cwd=NHAP, check=True, capture_output=True, text=True)


def ghi(noi_dung, ten="cau_hinh_job.py"):
    (NHAP / ten).write_text(noi_dung, encoding="utf-8", newline="\n")


def xoa_cu():
    def mo_khoa(func, path, _):          # Windows: file trong .git có thể chỉ-đọc
        Path(path).chmod(stat.S_IWRITE)
        func(path)
    if NHAP.exists():
        shutil.rmtree(NHAP, onexc=mo_khoa) if sys.version_info >= (3, 12) else shutil.rmtree(NHAP, onerror=mo_khoa)


def main():
    if shutil.which("git") is None:
        sys.exit("Không tìm thấy lệnh git trong PATH.")
    xoa_cu()
    NHAP.mkdir()
    git("init", "-b", "main")
    git("config", "user.name", "Hoc vien")            # chỉ cho repo nháp này
    git("config", "user.email", "hoc.vien@example.com")
    git("config", "core.autocrlf", "false")
    ghi(GOC)
    git("add", ".")
    git("commit", "-m", "Job đo chốt: tham số ban đầu")

    # Nhánh của "đồng nghiệp A": ảnh nhiễu ⇒ tăng ngưỡng cạnh; thêm ghi chú (file khác, không xung đột)
    git("switch", "-c", "tang-nguong")
    ghi(GOC.replace("nguong_canh=20", "nguong_canh=35"))
    ghi("Ảnh lô mới nhiễu hơn: tăng ngưỡng cạnh 20 → 35 để bỏ cạnh giả.\n", "GHI_CHU.txt")
    git("add", ".")
    git("commit", "-m", "Tăng ngưỡng cạnh lên 35 (ảnh lô mới nhiễu)")

    # Trên main, "đồng nghiệp B": cạnh mờ hơn ⇒ tăng sigma, CÙNG dòng ⇒ xung đột
    git("switch", "main")
    ghi(GOC.replace("sigma=1.0", "sigma=1.5"))
    git("add", ".")
    git("commit", "-m", "Tăng sigma lọc lên 1.5 (ống kính mới, cạnh mờ hơn)")

    print(f"Đã tạo {NHAP}")
    print("Nhánh main: sigma 1.0 → 1.5.   Nhánh tang-nguong: nguong_canh 20 → 35.")
    print("Việc của bạn: đứng ở main, gộp nhánh tang-nguong vào, giữ CẢ HAI thay đổi. Xem README.md.")


if __name__ == "__main__":
    main()
