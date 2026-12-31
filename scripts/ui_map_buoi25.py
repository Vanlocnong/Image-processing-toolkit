"""Bản đồ UI của buổi 25: chụp và đánh số mọi thứ mới trên giao diện (menu Dựng hình, hộp thoại chọn cách dựng, dòng mới trên cây tool).

    python scripts/ui_map_buoi25.py [thư_mục_ra]        # mặc định: output/ui_map_buoi25

Ra ảnh .png và ban_do_ui.md (phần này đã được chép vào docs/buoi25_dung_hinh.md). Không ghi đè file nào của dự án.
Nếu một nút hay dòng menu không còn đúng tên, script dừng với lỗi: phải sửa bản đồ theo UI mới.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QPointF, QRect

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from capture_buoi25 import JOB, Review  # noqa: E402
from ui_map import Mark, UiMap, where  # noqa: E402
from ui_map_buoi22 import Mapper as Base  # noqa: E402
from vision_toolkit.gui.geometry_dialog import GeometryDialog  # noqa: E402


class Mapper(Review, Base):
    def __init__(self, out: Path):
        Review.__init__(self, out)
        self.ui = UiMap(out, "9. Bản đồ UI mới của buổi 25", "images/buoi25/ui/")

    def shot(self, name, widget=None):
        """Các bước dùng lại của Review không chụp ảnh riêng ở đây."""

    def on_image(self, x0, y0, x1, y1) -> QRect:
        """Một vùng của ảnh (tọa độ ảnh) trong tọa độ của khung ảnh."""
        v = self.win.view
        return where(v.viewport(), v, QRect(v.mapFromScene(QPointF(x0, y0)), v.mapFromScene(QPointF(x1, y1))).normalized())

    def top(self, key: str):
        t = self.win.pipe_tree
        t.scrollToItem(self.item(key), t.ScrollHint.PositionAtTop)
        self.settle(80)

    def part(self, name, title, how, key, last, marks):
        self.top(key)
        self.ui.add(name, title, how, self.win.pipe_tree, [Mark(self.row(key, *at), what, does) for at, what, does in marks],
                    self.tree_crop(self.row(key), self.row(key, *last)))

    def menus(self):
        w = self.win
        text = "Dựng hình (đường, vòng tròn, giao điểm)"
        self.menu("menu_them_buoc", "Menu Thêm bước", "bấm nút Thêm bước.", w.add_menu, {text: "Mở menu con bên dưới."})
        sub = next(a.menu() for a in w.add_menu.actions() if a.menu() and a.text() == text)
        self.menu("menu_dung_hinh", "Menu con Dựng hình", "Thêm bước ▸ Dựng hình.", sub, {
            "CreateLine: Đường qua hai điểm": "Ví dụ đường nối tâm hai lỗ.",
            "CreateLine: Đường qua một điểm, song song / vuông góc với đường khác": "Ví dụ trục giữa: qua tâm tấm, vuông góc với cạnh trên.",
            "CreateLine: Đường qua một điểm, góc cố định trên ảnh": "Đường không xoay theo vật.",
            "CreateLine: Đường gõ số x, y, góc": "Giống CogCreateLineTool: gõ số đọc trên ảnh train, dời theo Fixture.",
            "CreateCircle: Vòng tròn từ tâm và bán kính": "Giống CogCreateCircleTool. **Đây là “Make Circle From Point”.**",
            "CreateCircle: Vòng tròn qua ba điểm": "Cách hiểu thứ hai của “from point”. Tìm được tâm khi không có lỗ nào ở đó.",
            "CreateCircle: Vòng tròn gõ số tâm và bán kính": "Gõ số đọc trên ảnh train, dời theo Fixture.",
            "IntersectLineLine: Giao điểm hai đường": "Ví dụ góc của tấm = cạnh trên gặp cạnh trái."})

    def tree(self):
        w, t = self.win, self.win.pipe_tree
        self.part("cay_giao_diem", "Cây tool: giao điểm", "mở job `buoi25_dung_hinh.json` và ảnh `train.png`.", "goc_tren_trai", ("error_gain",), [
            (("src1", True), "Đường 1, Đường 2", "Kéo đầu ra “Đường thẳng” của LineFinder hoặc CreateLine vào đây. Kéo một điểm vào thì bị từ chối, có nói lý do."),
            (("pose",), "Giao điểm", "Dùng như mọi điểm đo được: nối vào Gauge, Fixture, CreateLine, CreateCircle."),
            (("angle_deg",), "Góc", "Góc giữa hai đường, từ 0° tới 180°. Nối vào Gauge để kiểm độ vuông."),
            (("error_gain",), "error_gain", "Đầu vào lệch cỡ 1 px thì điểm này lệch cỡ bao nhiêu px. 1.4 là tốt nhất."),
        ])
        self.part("cay_vong_tron", "Cây tool: vòng tròn nhận bán kính qua dây", "cùng job đó.", "vong_dem", ("r",), [
            (("src0", True), "Tâm", "Kéo một điểm vào: tâm lỗ, giao điểm, góc Fixture."),
            (("param:radius", True), "Bán kính (px) nhận qua dây", "Ở đây là 1.5 × bán kính lỗ phải. Có giới hạn, ra ngoài thì LỖI. Bấm đúp để sửa."),
        ])
        t.setCurrentItem(self.item("vong_dem"))
        name = self.add("CreateLine: Đường gõ số")
        self.part("cay_chua_noi", "Cây tool: hình gõ số, chưa chọn Fixture", "thêm bước “Đường gõ số x, y, góc”.", name, ("angle_deg",), [
            ((), "Bước mới báo LỖI", "Chưa nối đủ thì không chạy. Bước dựng hình được chèn ngay dưới bước tool hoặc Fixture cuối cùng."),
            (("roi_T", True), "Dời theo", "Kéo một Fixture vào để hình đi theo vật."),
        ])
        self.menu("menu_doi_theo", "Menu chuột phải trên dòng Dời theo", "chuột phải lên *Dời theo* của bước vừa thêm.",
                  t.build_menu(self.item(name, "roi_T", True)), {
            "Nối từ": "Chọn Fixture trong danh sách, không cần kéo.",
            "Bỏ dây, cho hình đứng yên theo ảnh": "Dùng khi vật không bao giờ xê dịch. Phải tự chọn, chương trình không tự cho đứng yên."})
        w.undo()
        self.menu("menu_buoc", "Menu chuột phải trên tên một bước dựng hình", "chuột phải lên `vong_dem`.", t.build_menu(self.item("vong_dem")), {
            "Sửa cách dựng…": "Mở hộp thoại bên dưới. Giống bấm đúp.",
            "Cho tham số nhận số đo…": "Nối số đo vào bán kính hoặc góc mà không cần kéo."})

    def dialogs(self):
        w = self.win

        def m(dlg, widget, what, does, side="right", pad=0):
            return Mark(where(widget, dlg), what, does, side, pad)
        for name, step, title, how, marks in (
            ("hop_thoai_duong", "truc_giua", "Hộp thoại Dựng hình: đường", "bấm đúp `truc_giua`.", lambda d: [
                m(d, d.mode, "Cách dựng", "Đổi cách dựng tại chỗ. Đầu vào cùng kiểu, cùng vị trí thì giữ dây, còn lại thành “chưa nối”."),
                m(d, d.spins["x"], "Ô mờ", "Không có tác dụng với cách dựng đang chọn."),
                m(d, d.spins["angle_deg"], "Góc (°)", "Ở cách này: góc so với đường được nối. 90 = vuông góc."),
                m(d, d.note, "Giải thích", "Cách dựng này tính thế nào, và cần nối những gì trên cây.", pad=3),
                m(d, d.buttons.button(d.buttons.StandardButton.Ok), "OK", "Áp dụng và chạy lại job. Ctrl+Z để hoàn tác.", "left")]),
            ("hop_thoai_giao", "goc_tren_trai", "Hộp thoại Dựng hình: giao điểm", "bấm đúp `goc_tren_trai`.", lambda d: [
                m(d, d.spins["min_angle"], "Góc nhỏ nhất (°)", "Hai đường gặp nhau ở góc nhỏ hơn mức này thì báo LỖI.")]),
        ):
            dlg = GeometryDialog(w.pipeline.step(step), w)
            dlg.show()
            self.settle(80)
            self.ui.add(name, title, how, dlg, marks(dlg))
            dlg.close()

    def picture(self):
        w = self.win
        w.pipe_tree.setCurrentItem(self.item("tam_tam"))
        self.settle(80)
        self.ui.add("tren_anh", "Hình dựng trên ảnh", "job `buoi25_dung_hinh.json`, ảnh `train.png`.", w.view, [
            Mark(self.on_image(122, 352, 138, 368), "Dấu + tím", "Giao điểm. Hai cạnh được kéo dài tới đó bằng nét tím.", "left"),
            Mark(self.on_image(404, 264, 476, 336), "Vòng tròn tím", "`vong_dem`: vòng đệm vẽ quanh lỗ phải, bán kính lấy từ số đo."),
            Mark(self.on_image(4, 292, 60, 308), "Đường tím dài hết ảnh", "Đường dựng dài vô hạn nên vẽ tới mép ảnh. Màu tím = hình **dựng ra**, không phải cạnh thấy trên ảnh.", "left"),
        ], self.on_image(0, 0, 640, 480))

    def run(self) -> bool:
        self.win.open_job_file(JOB)
        self.plate("train")
        self.menus()
        self.dialogs()
        self.tree()
        self.picture()
        self.win.close()
        self.ui.write(self.ui.out / "ban_do_ui.md")
        return True


def main(argv: list[str]) -> int:
    out = Path(argv[0]).resolve() if argv else ROOT / "output" / "ui_map_buoi25"
    out.mkdir(parents=True, exist_ok=True)
    m = Mapper(out)
    m.run()
    print(f"{m.ui.count} chỗ mới trên UI, ảnh và ban_do_ui.md nằm trong {out}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
