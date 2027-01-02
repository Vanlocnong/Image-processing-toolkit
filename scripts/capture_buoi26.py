"""Chạy các bước review buổi 26 (Image Convert: ảnh Bayer, RAW) trên viewer thật bằng CHUỘT và PHÍM giả lập, kiểm tra và chụp.

    python scripts/capture_buoi26.py [thư_mục_ra]        # mặc định: output/review_buoi26/anh

Không ghi đè file nào của dự án. Cửa sổ tự mở rồi tự đóng, đừng bấm vào nó. Mã thoát 0 nếu mọi bước đúng mong đợi.
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from capture_buoi21 import LEFT  # noqa: E402
from capture_buoi23 import Review as Base  # noqa: E402
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI  # noqa: E402
from vision_toolkit.gui import app_paths  # noqa: E402
from vision_toolkit.gui.convert_dialog import ConvertDialog  # noqa: E402
from vision_toolkit.io.image_source import load_gray  # noqa: E402
from vision_toolkit.io.raw_file import load_raw  # noqa: E402

JOBS, BAYER = ROOT / "vision_toolkit" / "jobs", ROOT / "samples" / "bayer"
WORK = ROOT / "output" / "review_buoi26"


class Review(Base):
    def open(self, name: str):
        self.win.open_image(BAYER / name)
        self.settle(50)

    def choose(self, dlg, name: str, text: str):
        """Chọn một dòng của ô chọn bằng phím mũi tên."""
        box = dlg.packing if name == "packing" else dlg.form.widgets[name]
        box.setFocus()
        want = next(i for i in range(box.count()) if text in box.itemText(i))
        while box.currentIndex() != want:
            QTest.keyClick(box, Qt.Key.Key_Down if box.currentIndex() < want else Qt.Key.Key_Up)
        self.settle(30)

    def number_in(self, dlg, name: str, value: float):
        box = dlg.form.widgets[name]
        box.setFocus()
        box.selectAll()
        text = str(int(value)) if name == "bits" else box.locale().toString(float(value), "f", 3)
        QTest.keyClicks(box, text)
        QTest.keyClick(box, Qt.Key.Key_Tab)
        self.settle(30)

    def files(self, *paths):
        """Hộp thoại chọn file của hệ điều hành không bấm giả lập được: trả lời thay nó."""
        todo = [str(p) for p in paths]
        answer = staticmethod(lambda *a, **k: (todo.pop(0), ""))
        QFileDialog.getOpenFileName = QFileDialog.getSaveFileName = answer

    def window(self) -> ConvertDialog:
        """Ctrl+I: phím tắt của File ▸ Chuyển đổi ảnh."""
        self.settle(50)                                  # cửa sổ lần trước vừa đóng: chờ viewer nhận lại bàn phím
        self.win.activateWindow()
        self.settle(50)
        QTest.keyClick(self.win, Qt.Key.Key_I, Qt.KeyboardModifier.ControlModifier)
        self.settle(80)
        return self.win.convert_dialog

    def add_step(self, start: str, shot: str = "", **numbers):
        """Bấm một dòng của menu Thêm bước, gõ số trong cửa sổ hiện ra rồi bấm OK."""
        def go():
            dlg = self.app.activeModalWidget()
            if not isinstance(dlg, ConvertDialog):
                QTimer.singleShot(100, go)
                return
            for name, v in numbers.items():
                self.number_in(dlg, name, v)
            if shot:
                self.shot(shot, dlg)
            QTest.mouseClick(dlg.ok_btn, LEFT)
        menu = self.win.add_menu
        menu.popup(QPoint(60, 60))
        self.settle(60)
        QTimer.singleShot(200, go)
        act = next(a for a in menu.actions() if a.text().startswith(start))
        QTest.mouseClick(menu, LEFT, pos=menu.actionGeometry(act).center())
        self.settle(80)

    def bayer_to_gray(self):
        """A. Một ảnh Bayer PNG → ảnh xám, lưu ra file."""
        self.open("train.png")
        dlg = self.window()
        self.number_in(dlg, "gain_r", 1.6)
        self.number_in(dlg, "gain_b", 1.4)
        QTest.mouseClick(dlg.before, LEFT, pos=QPoint(85, 78))               # chữ F ở góc trên trái của tấm
        self.settle(50)
        x, y = dlg.center
        self.same("A1", "Ô phóng to nhảy tới chỗ bấm", True, abs(x - 0.27) < 0.02 and abs(y - 0.325) < 0.02)
        flat = dlg.result.image[10:30, 300:340]
        self.near("A1", "Nền sau khi đổi: độ lệch chuẩn", float(flat.std()), 1.3, 0.4, "mức")
        self.shot("a1_bayer_sang_xam", dlg)
        self.files(WORK / "train_xam.png")
        self.click(dlg.save_btn)
        self.same("A2", "File lưu ra giống ảnh xem trước", True, np.array_equal(load_gray(WORK / "train_xam.png"), dlg.result.image))
        self.choose(dlg, "pattern", "GRBG")
        self.same("A3", "Chọn sai kiểu Bayer thì cảnh báo", True, "kiểm tra lại kiểu Bayer" in dlg.note.text())
        self.shot("a3_sai_kieu", dlg)
        dlg.close()

    def four_patterns(self):
        """B. Bốn kiểu Bayer của cùng một cảnh phải ra cùng một ảnh xám."""
        ref = None
        for p in ("RGGB", "BGGR", "GBRG", "GRBG"):
            self.open(f"kieu/{p.lower()}.png")
            dlg = self.window()
            self.choose(dlg, "pattern", p)
            self.number_in(dlg, "gain_r", 1.6)
            self.number_in(dlg, "gain_b", 1.4)
            img = dlg.result.image.astype(float)
            ref = img if ref is None else ref
            # mỗi ảnh có nhiễu riêng (σ ≈ 1.6 mức), nên so trung bình từng ô 16×16: nhiễu triệt tiêu, còn lệch thật thì lộ ra
            blocks = (img - ref).reshape(30, 16, 40, 16).mean(axis=(1, 3))
            self.near("B1", f"{p}: ô 16×16 lệch nhiều nhất so với RGGB", float(np.abs(blocks).max()), 0, 1.0, "mức")
            dlg.close()

    def raw(self):
        """C. RAW + .json → xám; thiếu .json; ảnh xám → RAW."""
        lone = WORK / "khong_cau_hinh.raw"
        shutil.copy(BAYER / "raw" / "train.raw", lone)
        self.open("raw/train.raw")
        dlg = self.window()
        v = dlg.form.values()
        self.same("C1", "Tham số lấy từ .json", ("RGGB", 10, 64.0, 1.6), (v["pattern"], v["bits"], v["black_level"], v["gain_r"]))
        self.shot("c1_raw", dlg)
        self.files(lone, BAYER / "raw" / "train.json")
        self.click(dlg.open_btn)
        self.same("C2", "Thiếu .json thì báo lỗi", True, dlg.result is None and "khong_cau_hinh.json" in dlg.source.text())
        self.shot("c2_thieu_json", dlg)
        self.click(dlg.config_btn)
        self.same("C3", "Chọn .json bằng tay", True, dlg.result is not None)
        dlg.close()
        self.win.open_image(ROOT / "samples" / "plate" / "train.png")
        dlg = self.window()
        self.choose(dlg, "direction", "xám → Bayer")
        self.choose(dlg, "pattern", "GBRG")
        self.choose(dlg, "packing", "MIPI")
        self.number_in(dlg, "bits", 10)
        self.number_in(dlg, "black_level", 64)
        self.shot("c4_xam_sang_raw", dlg)
        self.files(WORK / "ra.raw")
        self.click(dlg.raw_btn)
        got, c = load_raw(WORK / "ra.raw")
        self.same("C4", "RAW ghi ra", (True, "GBRG", 10, "mipi", 384000), (np.array_equal(got, dlg.result.image), c.pattern, c.bits, c.packing, (WORK / "ra.raw").stat().st_size))
        dlg.close()
        self.win.open_image(WORK / "ra.raw")
        self.near("C5", "Đổi đi rồi đổi về, lệch trung bình", float(np.abs(self.win.image.astype(float) - load_gray(ROOT / "samples/plate/train.png")).mean()), 0, 1.5, "mức")

    def job(self):
        """D. Bước ImageConvert trong job."""
        w = self.win
        w.open_job_file(JOBS / "buoi12_do_luong.json")
        w.pipeline_train_image = BAYER / "train.png"
        self.open("train.png")
        self.verdict("D1", KHONG_DAT)
        self.shot("d1_chua_doi")
        self.add_step("ImageConvert: ảnh Bayer", shot="d2_them_buoc", gain_r=1.6, gain_b=1.4)
        self.verdict("D2", DAT)
        self.same("D2", "Bước mới đứng đầu job, Fixture đã train lại", ("doi_anh_1", True), (w.pipeline.names()[0], w.pipeline.trained))
        self.shot("d2_da_doi")
        self.open("lech_4_xoay_lon.png")
        self.verdict("D3", DAT)
        self.open("loi_ranh_27.png")
        self.verdict("D3", KHONG_DAT)
        self.near("D3", "Bề rộng rãnh", self.number("g_rong_ranh", "measured"), 27, 0.05, "px")
        self.open("raw/train.raw")
        self.verdict("D4", LOI)
        self.same("D4", "RAW không bị đổi hai lần", True, "đổi hai lần" in w.pipeline_result["doi_anh_1"].message)
        self.shot("d4_doi_hai_lan")
        w.undo()
        self.verdict("D5", DAT)                                              # job ảnh xám thường chạy thẳng trên RAW

    def folder(self):
        """E. Cả thư mục ảnh Bayer."""
        w = self.win
        w._saved_job = w._job().to_dict()
        w.open_job_file(JOBS / "buoi26_anh_bayer.json")
        dlg = w.open_batch_dialog()
        dlg.folder_edit.setText(str(BAYER))
        dlg.run_btn.click()
        end = time.monotonic() + 60
        while dlg.running and time.monotonic() < end:
            self.settle(50)
        c = dlg.summary.counts
        self.same("E1", "ĐẠT / KHÔNG ĐẠT / LỖI", (3, 1, 1), (c[DAT], c[KHONG_DAT], c[LOI]))
        dlg.close()

    def run(self) -> bool:
        saved = QFileDialog.getOpenFileName, QFileDialog.getSaveFileName
        try:
            self.bayer_to_gray()
            self.four_patterns()
            self.raw()
            self.job()
            self.folder()
        finally:
            QFileDialog.getOpenFileName, QFileDialog.getSaveFileName = saved
        self.win.close()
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
