"""Chạy các bước review buổi 23 (tab Code, bước Script, hỏi trước khi chạy code lạ) trên viewer thật bằng CHUỘT và PHÍM giả lập, kiểm tra và chụp.

    python scripts/capture_buoi23.py [thư_mục_ra]        # mặc định: output/review_buoi23/anh

Không ghi đè file nào của dự án. Cửa sổ tự mở rồi tự đóng, đừng bấm vào nó. Mã thoát 0 nếu mọi bước đúng mong đợi.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from capture_buoi21 import LEFT, Review as Base  # noqa: E402
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI  # noqa: E402
from vision_toolkit.gui import app_paths  # noqa: E402
from vision_toolkit.gui.code_panel import AllowCodeDialog  # noqa: E402

JOBS = ROOT / "vision_toolkit" / "jobs"
PLATE = ROOT / "samples" / "plate"
WORK = ROOT / "output" / "review_buoi23"


class Review(Base):
    def __init__(self, out: Path):
        super().__init__(out)
        WORK.mkdir(parents=True, exist_ok=True)
        memory = WORK / "code_da_cho_phep.json"             # không đụng vào danh sách đã tin thật của người dùng
        memory.unlink(missing_ok=True)
        app_paths.trusted_code_file = lambda: memory

    def plate(self, name: str):
        self.win.open_image(PLATE / f"{name}.png")
        self.settle(50)

    def double_click(self, key: str):
        t = self.win.pipe_tree
        t.scrollToItem(self.item(key), t.ScrollHint.PositionAtTop)
        self.settle(50)
        at = QPoint(80, t.visualItemRect(self.item(key)).center().y())
        QTest.mouseClick(t.viewport(), LEFT, pos=at)
        QTest.mouseDClick(t.viewport(), LEFT, pos=at)
        self.settle(80)

    def click(self, widget):
        QTest.mouseClick(widget, LEFT)
        self.settle(50)

    def tab(self, i: int):
        bar = self.win.panel_tabs.tabBar()
        QTest.mouseClick(bar, LEFT, pos=bar.tabRect(i).center())
        self.settle(50)

    def type(self, *lines: str):
        """Gõ từng phím như người dùng: Enter tự thụt lề, nên chỉ gõ phần chữ của mỗi dòng."""
        e = self.win.code_panel.edit
        QTest.mouseClick(e.viewport(), LEFT, pos=QPoint(60, 20))
        QTest.keyClick(e, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        for i, line in enumerate(lines):
            if i:
                QTest.keyClick(e, Qt.Key.Key_Return)
            QTest.keyClicks(e, line)
        self.settle(50)

    def said(self) -> str:
        return self.win.code_panel.message.text()

    def tool_code(self):
        """A. Khe hở = bề rộng rãnh trừ bề rộng chốt, viết ngay trong Caliper."""
        w, p = self.win, self.win.code_panel
        w.open_job_file(JOBS / "buoi12_do_luong.json")
        self.plate("train")
        self.double_click("be_rong_ranh")
        self.tab(1)
        path = w.path
        self.type("def after_run(ctx):", 'ctx.out["khe_ho"] = ctx.result["width"] - 23.8')
        self.same("A1", "Code gõ bằng phím, Enter tự thụt lề", 'def after_run(ctx):\n    ctx.out["khe_ho"] = ctx.result["width"] - 23.8', p.edit.toPlainText())
        self.same("A1", "Phím gõ không lọt ra cửa sổ", (path, 1), (w.path, w.panel_tabs.currentIndex()))
        self.click(p.try_btn)
        self.same("A2", "Chạy thử", True, "khe_ho = 0.2005" in self.said())
        self.same("A2", "Chạy thử không đổi job", {}, w.pipeline.codes())
        self.shot("a2_chay_thu")
        self.click(w.edit_apply)
        w.add_gauge_step("value")
        self.drag(self.item("be_rong_ranh", "khe_ho"), self.item("g_1", "src0", True), shot="a3_keo_sang_gauge")
        w.apply_gauge("g_1", {"nominal": 0.2, "tol_minus": 0.1, "tol_plus": 0.1, "unit": "px"})
        self.verdict("A3", DAT)
        self.plate("loi_ranh_27")
        self.near("A4", "Khe hở trên ảnh rãnh 27", self.number("g_1", "measured"), 3.2, 0.05, "px")
        self.verdict("A4", KHONG_DAT)

    def script_step(self):
        """B. Hai lỗ phải to bằng nhau: một bước Script nhận hai bán kính."""
        w, p = self.win, self.win.code_panel
        self.plate("train")
        w.add_script_step()
        self.verdict("B1", LOI)                              # chưa có code thì không được ĐẠT
        self.drag(self.item("lo_trai", "r"), self.item("script_1"), shot="b1_keo_vao_script")
        self.drag(self.item("lo_phai", "r"), self.item("script_1"))
        self.same("B1", "Đầu vào", ["lo_trai_r", "lo_phai_r"], [k.name for k in w.pipeline.step("script_1").inputs])
        self.double_click("script_1")
        self.type("def run(ctx):", 'ctx.out["chenh"] = abs(ctx.inp["lo_trai_r"] - ctx.inp["lo_phai_r"])', 'ctx.passed = ctx.out["chenh"] <= 0.15')
        self.click(p.try_btn)
        self.same("B2", "Chạy thử trên ảnh train", True, "Kết luận: ĐẠT" in self.said())
        self.plate("loi_lo_nho")                             # đang viết code vẫn đổi ảnh được
        self.click(p.try_btn)
        self.same("B2", "Chạy thử trên ảnh lỗ nhỏ", True, "chenh = 0.50" in self.said() and "KHÔNG ĐẠT" in self.said())
        self.shot("b2_script")
        self.click(w.edit_apply)
        self.same("B3", "Bước Script trên ảnh lỗ nhỏ", False, w.pipeline_result["script_1"].passed)
        self.plate("lech_4_xoay_lon")
        self.verdict("B3", DAT)

    def mistakes(self):
        """C. Code sai: báo đúng dòng, job giữ nguyên, vòng lặp vô tận không treo viewer."""
        w, p = self.win, self.win.code_panel
        before = w.pipeline.to_dict()
        self.double_click("be_rong_ranh")
        self.tab(1)
        self.type("def after_run(ctx):", 'ctx.out["khe_ho"] = ctx.result["widht"] - 23.8')
        self.click(p.try_btn)
        self.same("C1", "Gõ sai tên số đo", True, "dòng 2" in self.said() and "không có 'widht'" in self.said())
        self.shot("c1_sai_ten")
        self.type("def after_run(ctx):", 'ctx.result["width"] = 24')
        self.click(p.check_btn)
        self.type("def after_run(ctx):", 'ctx.out["khe_ho"] = 1', 'ctx.result["width"] = 24')
        self.click(p.try_btn)
        self.same("C2", "Ghi đè số đo gốc", True, "chỉ đọc" in self.said())
        self.type("def after_run(ctx):", 'ctx.out["khe_ho"] = 1', "while True: pass")
        self.click(p.try_btn)
        self.same("C3", "Vòng lặp vô tận bị dừng", True, "quá 1 giây" in self.said())
        self.click(w.edit_cancel)
        self.same("C4", "Bấm Thôi, job giữ nguyên", True, w.pipeline.to_dict() == before)

    def foreign(self):
        """D. Mở job có code chưa từng thấy: hỏi trước."""
        w = self.win
        f = WORK / "job_nguoi_khac_gui.json"
        f.write_text((JOBS / "buoi23_code.json").read_text(encoding="utf-8"), encoding="utf-8")
        self.plate("train")
        for yes, want in ((False, LOI), (True, DAT)):
            def go():
                dlg = self.app.activeModalWidget()
                if not isinstance(dlg, AllowCodeDialog):
                    QTimer.singleShot(100, go)
                    return
                if yes:
                    self.shot("d1_hoi_truoc", dlg)
                QTest.mouseClick(dlg.allow_btn if yes else dlg.deny_btn, LEFT)
            w._saved_job = None                              # job đang mở là job thử, bỏ luôn không hỏi lưu
            w.ask_unsaved = True
            QTimer.singleShot(200, go)
            w.open_job_file(f)
            w.ask_unsaved = False
            self.verdict("D1", want)

    def run(self) -> bool:
        self.tool_code()
        self.script_step()
        self.mistakes()
        self.foreign()
        self.win.close()
        return all(r["dung"] for r in self.rows)


def main(argv: list[str]) -> int:
    out = Path(argv[0]).resolve() if argv else WORK / "anh"
    out.mkdir(parents=True, exist_ok=True)
    review = Review(out)
    ok = review.run()
    print(f"{sum(r['dung'] for r in review.rows)}/{len(review.rows)} kiểm tra đúng. Ảnh nằm trong {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
