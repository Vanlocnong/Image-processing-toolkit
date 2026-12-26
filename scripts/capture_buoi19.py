"""Chạy tuần tự các bước review buổi 19 trên viewer thật, kiểm tra từng bước và chụp cửa sổ.

    python scripts/capture_buoi19.py [thư_mục_ra]        # mặc định: output/review_buoi19/anh

Làm việc trên BẢN SAO của job mẫu trong output/, không sửa file nào của dự án. Cửa sổ tự mở rồi tự đóng, đừng bấm vào nó.
Mã thoát 0 nếu mọi bước đúng mong đợi.
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from capture_buoi18 import Review as Base  # noqa: E402
from vision_toolkit.core.pipeline import DAT, KHONG_DAT  # noqa: E402
from vision_toolkit.gui import app_paths  # noqa: E402
from vision_toolkit.io.job_config import load_job  # noqa: E402

JOBS = ROOT / "vision_toolkit" / "jobs"
WORK = ROOT / "output" / "review_buoi19"


class Review(Base):
    def same(self, step: str, what: str, expected, got):
        self.check(step, what, str(expected), str(got), expected == got)

    def answer(self, button: str, shot: str):
        """Hẹn giờ chụp rồi bấm nút trong hộp thoại "Job chưa lưu" (hộp thoại chặn viewer)."""
        def press():
            box = self.app.activeModalWidget()
            if isinstance(box, QMessageBox):
                self.shot(shot, box)
                next(b for b in box.buttons() if b.text() == button).click()
        QTimer.singleShot(300, press)

    def run(self) -> bool:
        w = self.win
        mine = WORK / "job_cua_toi.json"
        shutil.copy(JOBS / "buoi19_do_mm_ca_thu_muc.json", mine)
        # 1. Mở một file là đủ: ảnh, Pipeline, hiệu chuẩn, thư mục
        w.open_job_file(mine)
        self.verdict("1", DAT)
        self.same("1", "Có gì chưa lưu", [], w.unsaved_changes())
        self.shot("b1_mo_job")
        # 2. Cửa sổ chạy thư mục điền sẵn, chạy được ngay
        dlg = w.open_batch_dialog()
        dlg.run_btn.click()
        end = time.monotonic() + 60
        while dlg.running and time.monotonic() < end:
            self.settle(50)
        c = dlg.summary.counts
        self.same("2", "ĐẠT / KHÔNG ĐẠT", (3, 1), (c[DAT], c[KHONG_DAT]))
        self.shot("b2_ca_thu_muc", dlg)
        # 3. Sửa dung sai: báo chưa lưu
        t = w.pipeline.step("g_rong_ranh").tool
        w.apply_gauge("g_rong_ranh", {**t.get_params(), "tol_plus": 0.5})
        self.same("3", "Số phần chưa lưu", 1, len(w.unsaved_changes()))
        self.shot("b3_chua_luu")
        # 4. Mở job khác: hỏi trước, bấm Lưu; job px không còn dính hiệu chuẩn
        w.ask_unsaved = True
        self.answer("Lưu", "b4a_hoi_truoc")
        w.open_job_file(JOBS / "buoi12_do_luong.json")
        w.ask_unsaved = False
        self.same("4", "Dung sai mới trong file", 0.5, load_job(mine).pipeline.step("g_rong_ranh").tool.tol_plus)
        self.same("4", "Thanh dưới", "Chưa hiệu chuẩn", w.calib_label.text())
        w.open_image(ROOT / "samples" / "plate" / "train.png")
        self.verdict("4", DAT)
        self.shot("b4b_job_px")
        w.close()
        return all(r["dung"] for r in self.rows)


def main(argv: list[str]) -> int:
    out = Path(argv[0]).resolve() if argv else WORK / "anh"
    out.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    app_paths.results_dir = lambda: WORK / "ket_qua"
    review = Review(out)
    ok = review.run()
    print(f"{sum(r['dung'] for r in review.rows)}/{len(review.rows)} kiểm tra đúng. Ảnh nằm trong {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
