"""Chạy các bước review buổi 24 (đọc mã, dạy và đọc chữ in, so hai chuỗi) trên viewer thật bằng CHUỘT và PHÍM giả lập, kiểm tra và chụp.

    python scripts/capture_buoi24.py [thư_mục_ra]        # mặc định: output/review_buoi24/anh

Không ghi đè file nào của dự án. Cửa sổ tự mở rồi tự đóng, đừng bấm vào nó. Mã thoát 0 nếu mọi bước đúng mong đợi.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from capture_buoi21 import LEFT  # noqa: E402
from capture_buoi23 import Review as Base  # noqa: E402
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI  # noqa: E402
from vision_toolkit.core.terminals import OUTPUTS_NODE  # noqa: E402
from vision_toolkit.gui import app_paths  # noqa: E402

JOB = ROOT / "vision_toolkit" / "jobs" / "buoi24_ma_va_chu.json"
LABELS = ROOT / "samples" / "ma_va_chu"
SHEETS = [LABELS / "bang_chu" / f"bang_chu_{k}.png" for k in (1, 2, 3)]
LINES = ("0123456789", "ABCDEFGHIJKLM", "NOPQRSTUVWXYZ")
WORK = ROOT / "output" / "review_buoi24"


class Review(Base):
    def label(self, name: str):
        self.win.open_image(LABELS / f"{name}.png")
        self.settle(50)

    def draw(self, x0: float, y0: float, x1: float, y1: float):
        """Kéo chuột trên ảnh để vẽ ROI, sau khi xóa ROI cũ (nếu không, bấm vào trong ROI cũ là dời nó)."""
        v = self.win.view
        v.set_roi(None)
        self.settle(30)
        a, m, b = (v.mapFromScene(QPointF(x, y)) for x, y in ((x0, y0), ((x0 + x1) / 2, (y0 + y1) / 2), (x1, y1)))
        QTest.mousePress(v.viewport(), LEFT, pos=a)
        QTest.mouseMove(v.viewport(), m)
        QTest.mouseMove(v.viewport(), b)
        QTest.mouseRelease(v.viewport(), LEFT, pos=b)
        self.settle(50)

    def write(self, field, text: str):
        """Bấm vào ô chữ, chọn hết rồi gõ đè."""
        QTest.mouseClick(field, LEFT)
        QTest.keyClick(field, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClick(field, Qt.Key.Key_Delete)
        QTest.keyClicks(field, text)
        self.settle(50)

    def choose(self, tool: str):
        self.win.tool_combo.setCurrentText(tool)
        self.settle(50)

    def codes(self):
        """A. Đọc mã trên một ảnh."""
        w = self.win
        self.choose("CodeReader")
        self.label("train")
        w.view.set_roi(None)
        self.click(w.run_btn)
        self.same("A1", "Không vẽ ROI: số mã tìm thấy", 2, w.last_result["count"])
        self.shot("a1_ca_anh")
        self.draw(125, 215, 236, 335)
        self.same("A2", "ROI quanh mã 2D", ("VT24A00187", True), (w.last_result["text"], w.last_result.passed))
        self.write(w.form.widgets["pattern"], "VT##@#####")
        self.same("A3", "Mẫu chuỗi đúng", True, w.last_result.passed)
        self.write(w.form.widgets["pattern"], "AB*")
        self.same("A3", "Mẫu chuỗi sai", (True, False), (w.last_result.success, w.last_result.passed))
        self.shot("a3_sai_mau")
        self.write(w.form.widgets["pattern"], "")
        self.label("tot_xuoc_nhe")
        self.same("A4", "Mã xước nhẹ vẫn đọc được", "VT24A00187", w.last_result["text"])
        self.same("A4", "Sửa lỗi dư đã tụt", True, w.last_result["uec"] < 0.9)
        self.label("loi_ma_hong")
        self.same("A5", "Mã xước nặng", ("", False), (w.last_result["text"], w.last_result.passed))

    def teach(self):
        """B. Dạy bộ chữ từ ba ảnh, đọc số sê-ri."""
        w, box = self.win, self.win.font_box
        self.choose("Ocr")
        for k, sheet in enumerate(SHEETS):
            w.open_image(sheet)
            for i, line in enumerate(LINES):
                self.draw(55, 114 + 100 * i, 585, 166 + 100 * i)
                if k == i == 0:
                    self.same("B1", "Chưa dạy: tách được", 10, w.last_result["count"])
                    self.shot("b1_tach_chu")
                    self.write(box.text, line[:-1])
                    self.click(box.teach_btn)
                    self.same("B2", "Gõ thiếu một chữ thì không dạy", (0, True), (len(w.font), "bạn gõ 9" in box.info.text()))
                    self.shot("b2_go_thieu")
                self.write(box.text, line)
                self.click(box.teach_btn)
        self.same("B3", "Số ký tự đã dạy", 36, len({g.char for g in w.font}))
        self.shot("b3_da_day")
        self.label("train")
        self.draw(226, 188, 514, 243)
        self.same("B4", "Đọc số sê-ri trên nhãn", ("VT24A00187", True), (w.last_result["text"], w.last_result.passed))
        self.write(w.form.widgets["pattern"], "VT##@#####")
        self.shot("b4_doc_duoc")
        self.write(box.text, "8")
        self.click(box.forget_btn)
        self.same("B5", "Bỏ số 8: ghi ?, không đoán", ("VT24A001?7", False), (w.last_result["text"], w.last_result.passed))
        self.shot("b5_chua_day_8")

    def job(self):
        """C. Job mẫu: hai mã và chữ in phải giống nhau."""
        w = self.win
        w.open_job_file(JOB)
        for name, gt in json.loads((LABELS / "ground_truth.json").read_text(encoding="utf-8")).items():
            self.label(name)
            self.same("C1", name, gt["verdict"], w.pipeline_result.verdict)
            self.shot(f"c1_{name}")
        self.label("loi_in_nham")
        w.add_gauge_step("text")
        self.verdict("C2", LOI)                              # chưa nối dây thì không được ĐẠT
        name = w.pipeline.steps[-1].name
        self.drag(self.item("ma_1d", "text"), self.item(name, "src0", True), shot="c2_keo_chuoi")
        self.drag(self.item("chu_in", "text"), self.item(name, "src1", True))
        self.near("C2", "Số ký tự khác nhau", self.number(name, "measured"), 2, 0, "ký tự")
        self.drag(self.item("ma_1d", "module_px"), self.item(name, "src1", True))
        self.same("C3", "Số không nối được vào chuỗi", True, "Sai kiểu" in self.say())
        n = len(w.pipeline.outputs)
        self.drag(self.item("ma_1d", "text"), self.item(OUTPUTS_NODE))
        self.same("C4", "Thêm cột chuỗi vào [Outputs]", n + 1, len(w.pipeline.outputs))
        for _ in range(4):
            w.undo()
        self.same("C4", "Hoàn tác về như file", [], w.unsaved_changes())

    def edit(self):
        """D. Sửa bộ chữ ngay trong job."""
        w = self.win
        self.label("train")
        self.double_click("chu_in")
        self.write(w.font_box.text, "8")
        self.click(w.font_box.forget_btn)
        self.verdict("D1", DAT)                              # chưa bấm Áp dụng thì job chưa đổi
        self.shot("d1_sua_bo_chu")
        self.click(w.edit_apply)
        self.verdict("D2", KHONG_DAT)
        w.undo()
        self.verdict("D3", DAT)

    def folder(self):
        """E. Chạy cả thư mục, chuỗi vào CSV."""
        w = self.win
        dlg = w.open_batch_dialog()
        dlg.folder_edit.setText(str(LABELS)) if hasattr(dlg, "folder_edit") else None
        dlg.run_btn.click()
        end = time.monotonic() + 60
        while dlg.running and time.monotonic() < end:
            self.settle(50)
        c = dlg.summary.counts
        self.same("E1", "ĐẠT / KHÔNG ĐẠT / LỖI", (5, 3, 1), (c[DAT], c[KHONG_DAT], c[LOI]))
        self.shot("e1_ca_thu_muc", dlg)
        out = max((WORK / "ket_qua").rglob("ket_qua.csv"), key=lambda f: f.stat().st_mtime)
        rows = list(csv.DictReader(open(out, encoding="utf-8-sig", newline="")))
        self.same("E2", "Số sê-ri trong ket_qua.csv", True, any("VT24B30562" in r.values() for r in rows))
        dlg.close()

    def run(self) -> bool:
        self.codes()
        self.teach()
        self.job()
        self.edit()
        self.folder()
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
