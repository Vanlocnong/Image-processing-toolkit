"""Chạy tuần tự 7 bước review buổi 18 trên viewer thật, kiểm tra kết quả từng bước và chụp cửa sổ.

    python scripts/capture_buoi18.py [thư_mục_ra]        # mặc định: docs/images/buoi18_review

Script điều khiển đúng các nút và menu của viewer. Riêng hộp thoại chọn file của Windows thì bỏ qua: đường dẫn được đưa thẳng vào
hàm mà hộp thoại đó gọi. Cửa sổ viewer sẽ tự mở, tự đổi ảnh rồi tự đóng, đừng bấm vào nó. Mã thoát 0 nếu mọi bước đúng mong đợi.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

from PySide6.QtCore import QPointF, QTimer
from PySide6.QtWidgets import QApplication, QDialogButtonBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision_toolkit.core.pipeline import DAT, KHONG_DAT  # noqa: E402
from vision_toolkit.gui import app_paths  # noqa: E402
from vision_toolkit.gui.calibration_dialog import CalibrationDialog  # noqa: E402
from vision_toolkit.gui.viewer import MainWindow  # noqa: E402

CALIB, JOBS = ROOT / "samples" / "calib", ROOT / "vision_toolkit" / "jobs"
SIZE = (1700, 950)


class Review:
    def __init__(self, out: Path):
        self.out = out
        self.rows: list[dict] = []
        self.app = QApplication.instance() or QApplication(sys.argv)
        self.app.setStyle("Fusion")                       # giống viewer.main()
        self.win = MainWindow()
        self.win.resize(*SIZE)
        self.win.show()
        self.settle()

    def settle(self, ms: int = 250):
        """Cho Qt vẽ xong trước khi chụp."""
        end = time.monotonic() + ms / 1000
        while time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.01)

    def shot(self, name: str, widget=None):
        self.settle()
        f = self.out / f"{name}.png"
        if not (widget or self.win).grab().save(str(f)):
            raise OSError(f"Không ghi được {f}")

    def check(self, step: str, what: str, expected: str, got: str, ok: bool):
        self.rows.append({"buoc": step, "kiem_tra": what, "mong_doi": expected, "thuc_te": got, "dung": bool(ok)})
        print(f"[{'ĐÚNG' if ok else 'SAI '}] bước {step}: {what}: mong đợi {expected}, thực tế {got}", flush=True)

    def number(self, step: str, key: str) -> float:
        """Số đo lấy từ kết quả Pipeline mà viewer đang hiển thị."""
        return float(self.win.pipeline_result.steps[step].result.values[key])

    def verdict(self, step: str, expected: str):
        got = self.win.pipeline_result.verdict
        self.check(step, f"Kết luận {self.win.path.name}", expected, got, got == expected)

    def near(self, step: str, what: str, value: float, expected: float, tol: float, unit: str):
        self.check(step, what, f"{expected:g} ± {tol:g} {unit}", f"{value:.4f} {unit}", abs(value - expected) <= tol)

    def calibrate(self, step: str, shot: str, model: int = 0):
        """Bấm Hiệu chuẩn ▸ Hiệu chuẩn từ ảnh… (Ctrl+K). Hộp thoại chặn viewer nên phải hẹn giờ để bấm nút bên trong nó."""
        errors = []

        def drive():
            dlg = self.app.activeModalWidget()
            try:
                assert isinstance(dlg, CalibrationDialog), dlg
                dlg.compute_btn.click()
                self.settle(100)
                n, c = len(dlg.detection.px), dlg.candidates
                self.check(step, "Số chấm tìm được", "187", str(n), n == 187)
                self.near(step, "Sai số RMS, homography", c["homography"].rms_mm, 0.0010, 0.0002, "mm")
                self.near(step, "Sai số RMS, một tỷ lệ chung", c["scale"].rms_mm, 1.2445, 0.001, "mm")
                dlg.model.setCurrentIndex(model)
                self.shot(shot, dlg)
                dlg.buttons.button(QDialogButtonBox.StandardButton.Ok).click()
            except Exception as exc:                       # lỗi ở đây mà không đóng hộp thoại thì script treo mãi
                errors.append(exc)
                if dlg is not None:
                    dlg.reject()

        QTimer.singleShot(200, drive)
        self.win.calibrate_dialog()
        if errors:
            raise errors[0]

    def run(self) -> bool:
        w = self.win
        # 1. Hiệu chuẩn
        w.open_image(CALIB / "tam_mau.png")
        self.calibrate("1", "b1a_hop_thoai")
        w.view.cursor_moved.emit(*QPointF(640, 480).toTuple())
        msg = w.statusBar().currentMessage()
        self.check("1", "Thanh dưới có tọa độ mm", "có", "có" if " mm " in msg else "không", " mm " in msg)
        self.shot("b1b_da_hieu_chuan")
        # 2. Đo bằng mm
        w.open_job_file(JOBS / "buoi18_do_mm.json")
        w.open_image(CALIB / "vat" / "vat_giua.png")
        self.verdict("2", DAT)
        self.near("2", "Khoảng cách hai lỗ", self.number("g_kc_2lo", "measured"), 60.0, 0.02, "mm")
        self.slot("2", 56.55)
        self.shot("b2_vat_giua")
        # 3. Cùng vật, chỗ khác: PgDown hai lần
        for name, px in (("vat_phai", 57.89), ("vat_trai", 55.26)):
            w.step_image(+1)
            self.check("3", "PgDown mở ảnh", f"{name}.png", w.path.name, w.path.stem == name)
            self.verdict("3", DAT)
            self.slot("3", px)
            self.shot(f"b3_{name}")
        # 4. Hàng hỏng
        w.open_image(CALIB / "vat" / "loi_ranh_rong.png")
        self.verdict("4", KHONG_DAT)
        self.near("4", "Bề rộng rãnh", self.number("g_rong_ranh", "measured"), 10.301, 0.002, "mm")
        self.shot("b4_loi_ranh_rong")
        # 5. Một tỷ lệ chung sai thế nào
        w.open_image(CALIB / "tam_mau.png")
        self.calibrate("5", "b5a_chon_mot_ty_le", model=1)
        w.attach_calibration()
        w.open_image(CALIB / "vat" / "vat_trai.png")
        self.verdict("5", KHONG_DAT)
        self.near("5", "Khoảng cách hai lỗ (thật: 60)", self.number("g_kc_2lo", "measured"), 58.26, 0.02, "mm")
        self.shot("b5b_mot_ty_le_sai")
        # 6. Cả thư mục
        w.open_job_file(JOBS / "buoi18_do_mm.json")
        dlg = w.open_batch_dialog()
        dlg.folder_edit.setText(str(CALIB / "vat"))
        dlg.run_btn.click()
        end = time.monotonic() + 60
        while dlg.running and time.monotonic() < end:
            self.settle(50)
        c = dlg.summary.counts
        got = f"{c[DAT]} ĐẠT, {c[KHONG_DAT]} KHÔNG ĐẠT"
        self.check("6", "Chạy cả thư mục", "3 ĐẠT, 1 KHÔNG ĐẠT", got, got == "3 ĐẠT, 1 KHÔNG ĐẠT")
        self.shot("b6_ca_thu_muc", dlg)
        dlg.close()
        # 7. Job cũ vẫn đo px
        w.open_image(ROOT / "samples" / "plate" / "train.png")
        w.open_job_file(JOBS / "buoi12_do_luong.json")
        self.verdict("7", DAT)
        units = {s.tool.unit for s in w.pipeline.steps if hasattr(s, "tool") and s.tool.name == "Gauge"}
        self.check("7", "Đơn vị các phép đo", "px", ", ".join(sorted(units)), units == {"px"})
        self.shot("b7_job_cu")
        w.close()
        return all(r["dung"] for r in self.rows)

    def slot(self, step: str, px: float):
        name = self.win.path.stem
        self.near(step, f"Rãnh theo px, {name}", self.number("ranh", "width"), px, 0.02, "px")
        self.near(step, f"Rãnh theo mm, {name}", self.number("g_rong_ranh", "measured"), 10.0, 0.01, "mm")


def main(argv: list[str]) -> int:
    out = Path(argv[0]).resolve() if argv else ROOT / "docs" / "images" / "buoi18_review"
    out.mkdir(parents=True, exist_ok=True)
    results = ROOT / "output" / "review_buoi18"
    app_paths.results_dir = lambda: results               # không ghi lẫn vào thư mục kết quả của người dùng
    review = Review(out)
    ok = review.run()
    screen = review.app.primaryScreen()
    info = {"he_dieu_hanh": platform.platform(), "python": platform.python_version(), "qt": review.app.platformName(),
            "ti_le_man_hinh": screen.devicePixelRatio(), "font": review.app.font().family(), "tat_ca_dung": ok, "kiem_tra": review.rows}
    (out / "ket_qua.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{sum(r['dung'] for r in review.rows)}/{len(review.rows)} kiểm tra đúng. Ảnh nằm trong {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")              # cửa sổ dòng lệnh Windows có thể không phải UTF-8
    sys.exit(main(sys.argv[1:]))
