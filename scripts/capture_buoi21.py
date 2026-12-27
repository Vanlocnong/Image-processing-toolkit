"""Chạy các bước review buổi 21 (sửa job trên cây) trên viewer thật bằng CHUỘT giả lập, kiểm tra từng bước và chụp cửa sổ.

    python scripts/capture_buoi21.py [thư_mục_ra]        # mặc định: output/review_buoi21/anh

Phần A dựng một job từ số không: mẫu → Fixture → lỗ → Gauge, không gõ dòng code hay sửa file JSON nào. Phần B sửa job buổi 12.
Không ghi đè file nào của dự án. Cửa sổ tự mở rồi tự đóng, đừng bấm vào nó. Mã thoát 0 nếu mọi bước đúng mong đợi.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from capture_buoi19 import Review as Base  # noqa: E402
from vision_toolkit.core.pipeline import DAT, LOI, ToolStep  # noqa: E402
from vision_toolkit.gui.job_tree import IS_INPUT, NODE, TERM  # noqa: E402
from vision_toolkit.io.job_config import load_job  # noqa: E402
from vision_toolkit.io.tool_file import save_tool  # noqa: E402

JOBS = ROOT / "vision_toolkit" / "jobs"
PLATE = ROOT / "samples" / "plate"
WORK = ROOT / "output" / "review_buoi21"
LEFT = Qt.MouseButton.LeftButton


class Review(Base):
    def item(self, key: str, name: str | None = None, is_input: bool = False):
        return next(i for i in self.win.pipe_tree._all_items() if i.data(0, NODE).key == key
                    and (i.data(0, TERM).name if i.data(0, TERM) else None) == name and bool(i.data(0, IS_INPUT)) == is_input)

    def drag(self, start, end, dy: int = 0, shot: str = ""):
        """Nhấn ở dòng `start`, rê tới dòng `end` (lệch dy px), thả. shot: chụp ngay trước khi thả."""
        t = self.win.pipe_tree
        t.scrollToItem(start)
        self.settle(50)
        a = QPoint(80, t.visualItemRect(start).center().y())
        QTest.mousePress(t.viewport(), LEFT, pos=a)
        QTest.mouseMove(t.viewport(), a + QPoint(0, 15))
        if not 30 < t.visualItemRect(end).center().y() < t.viewport().height() - 30:       # sát mép thì cây tự cuộn
            t.scrollToItem(end, t.ScrollHint.PositionAtCenter)
        b = QPoint(150, t.visualItemRect(end).center().y() + dy)
        QTest.mouseMove(t.viewport(), b)
        if shot:
            self.shot(shot)
        QTest.mouseRelease(t.viewport(), LEFT, pos=b)
        self.settle(80)

    def say(self) -> str:
        return self.win.statusBar().currentMessage()

    def panel(self, step: ToolStep):
        """Đặt tool + tham số + ROI của một bước mẫu lên bảng điều khiển, thay cho việc bấm chuột chọn từng ô."""
        f = WORK / "tam_tool.json"
        save_tool(f, step.tool, step.roi)
        self.win.load_tool_file(f)

    def build(self):
        w, src = self.win, load_job(JOBS / "buoi12_do_luong.json").pipeline
        w.open_image(PLATE / "train.png")
        w.new_job()
        self.panel(src.step("dinh_vi"))
        w.add_tool_step("mau_F")
        w.add_fixture_step(1)
        self.same("A1", "Fixture chưa nối thì job", LOI, w.pipeline_result.verdict)
        self.shot("a1_chua_noi")
        self.drag(self.item("mau_F", "pose"), self.item("fx_1", "src0", True))
        self.verdict("A2", DAT)
        for name in ("lo_trai", "lo_phai"):
            self.panel(src.step(name))
            w.add_tool_step(name, "fx_1")
        w.add_gauge_step("distance")
        self.drag(self.item("lo_trai", "pose"), self.item("g_1", "src0", True), shot="a3_dang_keo_day")
        self.drag(self.item("lo_phai", "pose"), self.item("g_1", "src1", True))
        self.near("A3", "Khoảng cách hai lỗ", self.number("g_1", "measured"), 240, 0.05, "px")
        w.apply_gauge("g_1", {"nominal": 240.0, "tol_minus": 0.1, "tol_plus": 0.1, "unit": "px"})
        self.verdict("A3", DAT)
        for img in sorted(PLATE.glob("lech_*.png")):
            w.open_image(img)
            self.verdict("A4", DAT)
        self.shot("a4_job_tu_dung")
        self.same("A5", "Lưu job mới", True, w.save_pipeline_file(WORK / "job_tu_dung.json"))
        self.same("A5", "Tên job theo tên file", "job_tu_dung", w.pipeline.name)

    def edit(self):
        w = self.win
        w.open_job_file(JOBS / "buoi12_do_luong.json")
        w.open_image(PLATE / "train.png")
        order = w.pipeline.names()
        self.drag(self.item("lo_trai", "pose"), self.item("g_song_song", "src0", True), shot="b1_sai_kieu")
        self.same("B1", "Dây sai kiểu bị từ chối", True, "một điểm không có góc" in self.say())
        self.drag(self.item("lo_phai"), self.item("fx_mau"), dy=-8, shot="b2_qua_khoang")
        self.same("B2", "Kéo lên trên nguồn", (True, order), ("phải nằm dưới fx_mau" in self.say(), w.pipeline.names()))
        w.pipe_tree.setCurrentItem(self.item("lo_phai"))
        QTest.keyClick(w.pipe_tree, Qt.Key.Key_Up, Qt.KeyboardModifier.AltModifier)
        self.same("B3", "Alt+↑ đổi chỗ hai lỗ", ["lo_phai", "lo_trai"], w.pipeline.names()[2:4])
        self.verdict("B3", DAT)
        w.pipe_tree.setCurrentItem(self.item("fx_mau"))
        QTest.keyClick(w.pipe_tree, Qt.Key.Key_Delete)
        self.verdict("B4", LOI)
        self.same("B4", "Mất dây", ["lo_phai", "lo_trai"], [n for n, _ in w.pipeline.unwired()])
        self.shot("b4_xoa_fixture")
        w.undo()
        w.undo()
        self.verdict("B5", DAT)
        self.same("B5", "Hoàn tác hai lần: thứ tự và phần chưa lưu", (order, []), (w.pipeline.names(), w.unsaved_changes()))

    def run(self) -> bool:
        WORK.mkdir(parents=True, exist_ok=True)
        self.build()
        self.edit()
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
