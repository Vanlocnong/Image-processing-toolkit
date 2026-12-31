"""Chạy các bước review buổi 25 (dựng đường, vòng tròn, giao điểm) trên viewer thật bằng CHUỘT và PHÍM giả lập, kiểm tra và chụp.

    python scripts/capture_buoi25.py [thư_mục_ra]        # mặc định: output/review_buoi25/anh

Không ghi đè file nào của dự án. Cửa sổ tự mở rồi tự đóng, đừng bấm vào nó. Mã thoát 0 nếu mọi bước đúng mong đợi.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from capture_buoi21 import LEFT  # noqa: E402
from capture_buoi23 import Review as Base  # noqa: E402
from vision_toolkit.core import Transform2D  # noqa: E402
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI  # noqa: E402
from vision_toolkit.gui import app_paths  # noqa: E402
from vision_toolkit.gui.geometry_dialog import GeometryDialog  # noqa: E402
from vision_toolkit.gui.link_dialog import ParamLinkDialog  # noqa: E402

JOB = ROOT / "vision_toolkit" / "jobs" / "buoi25_dung_hinh.json"
PLATE = ROOT / "samples" / "plate"
WORK = ROOT / "output" / "review_buoi25"
POSES = {n: g["pose"] for n, g in json.loads((PLATE / "ground_truth.json").read_text(encoding="utf-8"))["images"].items()}


class Review(Base):
    def add(self, start: str) -> str:
        """Bấm chuột vào một dòng của menu Thêm bước ▸ Dựng hình. Trả về tên bước vừa thêm."""
        w, before = self.win, set(self.win.pipeline.names())
        sub = next(a.menu() for a in w.add_menu.actions() if a.menu() and a.text().startswith("Dựng hình"))
        sub.popup(QPoint(60, 60))
        self.settle(60)
        act = next(a for a in sub.actions() if a.text().startswith(start))
        QTest.mouseClick(sub, LEFT, pos=sub.actionGeometry(act).center())
        self.settle(80)
        return (set(w.pipeline.names()) - before).pop()

    def wire(self, src: str, out: str, dst: str, dst_in: str, shot: str = ""):
        self.drag(self.item(src, out), self.item(dst, dst_in, True), shot=shot)

    def dialog(self, kind, shot: str = "", mode: str = "", **values):
        """Hẹn giờ: hộp thoại hiện ra thì chọn cách dựng, gõ số vào từng ô, chụp, bấm OK."""
        def go():
            dlg = self.app.activeModalWidget()
            if not isinstance(dlg, kind):
                QTimer.singleShot(100, go)
                return
            if mode:
                dlg.mode.setCurrentIndex(dlg.mode.findData(mode))
            for name, v in values.items():
                box = dlg.spins[name] if kind is GeometryDialog else getattr(dlg, name)
                box.setFocus()
                box.selectAll()
                QTest.keyClicks(box, box.locale().toString(float(v), "f", 3))
                QTest.keyClick(box, Qt.Key.Key_Tab)
            if shot:
                self.shot(shot, dlg)
            QTest.mouseClick(dlg.buttons.button(dlg.buttons.StandardButton.Ok), LEFT)
        QTimer.singleShot(300, go)

    def at(self, step: str, what: str, name: str, u: float, v: float):
        """So vị trí của một bước với vị trí thật trên tấm (u, v), gốc ở tâm tấm."""
        x, y = Transform2D(*POSES[Path(self.win.path).stem]).apply(u, v)
        p = self.win.pipeline_result[name].pose
        self.near(step, what, float(((p.tx - x) ** 2 + (p.ty - y) ** 2) ** 0.5), 0, 0.06, "px")

    def corner(self):
        """A. Góc dưới phải của tấm: giao điểm của hai cạnh."""
        w = self.win
        w.open_job_file(JOB)
        self.plate("train")
        self.verdict("A1", DAT)
        self.shot("a1_job_mau")
        w.pipe_tree.setCurrentItem(self.item("vong_dem"))
        name = self.add("IntersectLineLine")
        self.verdict("A2", LOI)                                   # chưa nối dây
        self.shot("a2_chua_noi")
        self.wire("canh_phai", "pose", name, "src0", shot="a3_dang_keo")
        self.wire("canh_duoi", "pose", name, "src1")
        self.verdict("A3", DAT)
        self.at("A3", "Góc dưới phải lệch", name, 190, 120)
        self.shot("a3_goc_duoi_phai")
        self.wire("lo_trai", "pose", name, "src0")
        self.same("A4", "Điểm không nối được vào chỗ cần đường", True, "một điểm không có góc" in self.say())
        self.plate("lech_5_nguoc")
        self.at("A5", "Tấm xoay 176°: góc dưới phải lệch", name, 190, 120)
        self.plate("train")

    def circle(self):
        """B. Vòng tròn từ tâm: gõ bán kính, rồi cho bán kính nhận số đo."""
        name = self.add("CreateCircle: Vòng tròn từ tâm")
        self.wire("lo_trai", "pose", name, "src0")
        self.dialog(GeometryDialog, "b1_hop_thoai", radius=30)
        self.double_click(name)
        self.near("B1", "Bán kính gõ tay", self.number(name, "r"), 30, 1e-6, "px")
        self.at("B1", "Tâm trùng tâm lỗ trái, lệch", name, -120, 60)
        self.dialog(ParamLinkDialog, "b2_noi_ban_kinh", gain=2, low=40, high=50)
        self.drag(self.item("lo_trai", "r"), self.item(name))
        self.near("B2", "Bán kính = 2 × lỗ trái", self.number(name, "r"), 44, 0.05, "px")
        self.verdict("B2", DAT)

    def line(self):
        """C. Đường gõ số trên ảnh train phải đi theo vật."""
        w = self.win
        name = self.add("CreateLine: Đường gõ số")
        self.verdict("C1", LOI)
        self.same("C1", "Lý do", "Chưa nối 'Dời theo'", w.pipeline_result[name].message)
        self.wire("fx_2lo", "T", name, "roi_T")
        self.dialog(GeometryDialog, "c2_go_so", x=320, y=240, angle_deg=30)
        self.double_click(name)
        self.verdict("C2", DAT)
        self.near("C2", "Góc trên ảnh train", self.number(name, "angle_deg"), 30, 0.02, "°")
        self.plate("lech_4_xoay_lon")
        self.near("C3", "Tấm xoay 38°: góc", self.number(name, "angle_deg"), 68, 0.03, "°")
        self.at("C3", "Đường vẫn qua tâm tấm, lệch", name, 0, 0)
        self.shot("c3_xoay")
        self.dialog(GeometryDialog, mode="points")
        self.double_click(name)
        self.verdict("C4", LOI)                                   # đổi cách dựng: đầu vào mới chưa nối
        w.undo()
        self.verdict("C4", DAT)

    def errors(self):
        """D. Ảnh lỗi, hai đường song song, xóa một cạnh, hoàn tác."""
        w = self.win
        w._saved_job = w._job().to_dict()
        w.open_job_file(JOB)
        self.plate("loi_lo_khoan_lech")
        self.verdict("D1", KHONG_DAT)
        self.near("D1", "Góc phải tới lỗ phải", self.number("g_goc_toi_lo_phai", "measured"), 194.06, 0.06, "px")
        self.shot("d1_lo_lech")
        self.plate("train")
        w.pipe_tree.setCurrentItem(self.item("vong_dem"))
        name = self.add("IntersectLineLine")
        self.wire("canh_trai", "pose", name, "src0")
        self.wire("canh_phai", "pose", name, "src1")
        self.verdict("D2", LOI)
        self.same("D2", "Hai cạnh song song bị từ chối", True, "gần song song" in w.pipeline_result[name].message)
        self.shot("d2_song_song")
        for _ in range(3):
            w.undo()
        w.pipe_tree.setCurrentItem(self.item("canh_tren"))
        QTest.keyClick(w.pipe_tree, Qt.Key.Key_Delete)
        self.verdict("D3", LOI)
        w.undo()
        self.verdict("D3", DAT)
        self.same("D3", "Hoàn tác về như file", [], w.unsaved_changes())

    def folder(self):
        """E. Cả thư mục."""
        dlg = self.win.open_batch_dialog()
        dlg.folder_edit.setText(str(PLATE)) if hasattr(dlg, "folder_edit") else None
        dlg.run_btn.click()
        end = time.monotonic() + 60
        while dlg.running and time.monotonic() < end:
            self.settle(50)
        c = dlg.summary.counts
        self.same("E1", "ĐẠT / KHÔNG ĐẠT / LỖI", (9, 2, 1), (c[DAT], c[KHONG_DAT], c[LOI]))
        self.shot("e1_ca_thu_muc", dlg)
        dlg.close()

    def run(self) -> bool:
        self.corner()
        self.circle()
        self.line()
        self.errors()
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
