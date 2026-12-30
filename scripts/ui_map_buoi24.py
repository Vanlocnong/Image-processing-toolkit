"""Bản đồ UI của buổi 24: chụp và đánh số mọi thứ mới trên giao diện (tool CodeReader, tool Ocr với khung Bộ chữ, Gauge so hai chuỗi).

    python scripts/ui_map_buoi24.py [thư_mục_ra]        # mặc định: output/ui_map_buoi24

Ra ảnh .png và ban_do_ui.md (phần này đã được chép vào docs/buoi24_doc_ma_va_chu.md). Không ghi đè file nào của dự án.
Nếu một nút hay dòng menu không còn đúng tên, script dừng với lỗi: phải sửa bản đồ theo UI mới.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QPointF, QRect

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from capture_buoi24 import JOB, LINES, SHEETS, Review  # noqa: E402
from ui_map import Mark, UiMap, where  # noqa: E402
from ui_map_buoi22 import Mapper as Base  # noqa: E402
from vision_toolkit.core.terminals import OUTPUTS_NODE  # noqa: E402


class Mapper(Review, Base):
    def __init__(self, out: Path):
        Review.__init__(self, out)
        self.ui = UiMap(out, "9. Bản đồ UI mới của buổi 24", "images/buoi24/ui/")
        self.panel_ = self.win.param_box.parentWidget()

    def m(self, widget, what, does, side="right", pad=0) -> Mark:
        return Mark(where(widget, self.panel_), what, does, side, pad)

    def field(self, name: str) -> QRect:
        """Cả dòng của một tham số: nhãn và ô nhập."""
        w = self.win.form.widgets[name]
        r = where(w, self.panel_)
        return QRect(where(self.win.form, self.panel_).x() - 3, r.y() - 2, where(self.win.form, self.panel_).width() + 6, r.height() + 4)

    def on_image(self, x0, y0, x1, y1) -> QRect:
        """Một vùng của ảnh (tọa độ ảnh) trong tọa độ của khung ảnh."""
        v = self.win.view
        a, b = v.mapFromScene(QPointF(x0, y0)), v.mapFromScene(QPointF(x1, y1))
        return where(v.viewport(), v, QRect(a, b).normalized())

    def crop(self, first, last) -> QRect:
        a, b = where(first, self.panel_), where(last, self.panel_)
        return QRect(0, a.y() - 26, self.panel_.width(), b.bottom() - a.y() + 38)

    def top(self, key: str):
        t = self.win.pipe_tree
        t.scrollToItem(self.item(key), t.ScrollHint.PositionAtTop)
        self.settle(80)

    def code_reader(self):
        w = self.win
        self.choose("CodeReader")
        self.label("train")
        w.view.set_roi(None)
        self.click(w.run_btn)
        self.ui.add("tool_codereader", "Tool CodeReader: tham số", "ô Tool chọn CodeReader, mở ảnh `train.png`, bấm Run.", self.panel_, [
            self.m(w.tool_combo, "Ô chọn tool", "Có thêm hai tool: **CodeReader** và **Ocr**."),
            Mark(self.field("formats"), "Loại mã", "auto = mọi loại thường gặp. Biết chắc loại nào thì chọn đúng loại đó: nhanh hơn, không đọc lạc sang mã khác."),
            Mark(self.field("pattern"), "Mẫu chuỗi", "`#` một chữ số, `@` một chữ in hoa, `?` một ký tự bất kỳ, `*` đoạn bất kỳ. Trống = nội dung nào cũng nhận."),
            Mark(self.field("expected_count"), "Số mã mong đợi", "“Ít nhất 1”, hoặc đúng bằng một số."),
            Mark(self.field("robust"), "Cố đọc mã khó", "Đọc thẳng không được thì phóng to, làm nét, xoay rồi đọc lại. Tắt khi cần nhanh và ảnh luôn đẹp."),
        ], self.crop(w.tool_combo, w.run_btn))
        self.ui.add("ket_qua_ma", "Kết quả đọc mã trên ảnh", "như trên.", w.view, [
            Mark(self.on_image(149, 246, 214, 303), "Khung quanh mã", "Xanh = khớp mẫu chuỗi, đỏ = không khớp. Với mã vạch 1D, khung là những dòng quét đọc được, không phải cả chiều cao vạch.", "left"),
            Mark(self.on_image(214, 223, 295, 242), "Nhãn", "Nội dung đọc được. Phím L đổi kiểu nhãn, kiểu Đầy đủ có thêm loại mã."),
        ], self.on_image(100, 105, 540, 365))

    def ocr(self):
        w, box = self.win, self.win.font_box
        self.choose("Ocr")
        w.open_image(SHEETS[0])
        self.draw(55, 114, 585, 166)
        self.write(box.text, LINES[0][:-1])
        self.click(box.teach_btn)
        self.ui.add("go_thieu", "Khung Bộ chữ khi số ký tự không khớp", "vẽ ROI quanh dòng số, gõ thiếu một chữ, bấm Dạy từ ROI.", self.panel_, [
            self.m(box.info, "Dòng báo màu đỏ", "Không dạy gì cả: lệch một chữ thì mọi chữ sau đó học sai tên. Các khung trên ảnh cho thấy chương trình tách chữ thế nào.", pad=3),
        ], self.crop(box, box))
        for sheet in SHEETS:
            w.open_image(sheet)
            for i, line in enumerate(LINES):
                self.draw(55, 114 + 100 * i, 585, 166 + 100 * i)
                self.write(box.text, line)
                self.click(box.teach_btn)
        self.ui.add("bo_chu", "Khung Bộ chữ", "ô Tool chọn Ocr. Khung này chỉ hiện với tool Ocr.", self.panel_, [
            self.m(box.text, "Ô gõ dòng chữ", "Gõ đúng dòng chữ đang nằm trong ROI, theo thứ tự trái sang phải."),
            self.m(box.teach_btn, "Dạy từ ROI", "Tách dòng chữ, gán tên từng ký tự, thêm vào bộ chữ. Mẫu trùng hệt thì không thêm.", "left"),
            self.m(box.forget_btn, "Bỏ các ký tự này", "Bỏ mọi mẫu của các ký tự đang gõ ở ô trên. Dùng khi lỡ dạy sai tên.", "top"),
            self.m(box.clear_btn, "Xóa hết", "Có hỏi lại trước khi xóa."),
            self.m(box.strip_area, "Các mẫu đã dạy", "Hình là mẫu, chữ nhỏ bên dưới là tên. Hai thứ phải là cùng một ký tự.", "left"),
            self.m(box.info, "Tóm tắt", "Đã dạy bao nhiêu, còn thiếu ký tự nào, cặp nào giống nhau dễ nhầm.", pad=3),
        ], self.crop(box, box))
        self.label("train")
        self.draw(226, 188, 514, 243)
        self.panel_.repaint()
        area = w.run_btn
        self.ui.add("tham_so_ocr", "Tool Ocr: tham số", "khung Tham số khi chọn Ocr.", self.panel_, [
            Mark(self.field("polarity"), "Màu chữ", "dark = chữ tối trên nền sáng, light = ngược lại."),
            Mark(self.field("pattern"), "Mẫu chuỗi", "Như ở CodeReader. Vị trí `#` chỉ so với chữ số, vị trí `@` chỉ so với chữ cái, nên 0 và O không còn lẫn nhau."),
            Mark(self.field("min_score"), "Điểm tối thiểu", "Giống mẫu tới mức nào mới nhận."),
            Mark(self.field("min_margin"), "Cách biệt tối thiểu", "Phải nghiêng hẳn về một ký tự. Lưng chừng thì ghi `?`."),
            Mark(self.field("flatten"), "Bù sáng không đều", "Tắt khi nét chữ rất dày."),
            Mark(self.field("threshold"), "Ngưỡng mực", "Để Tự động trừ khi tách chữ sai."),
            Mark(self.field("min_contrast"), "Tương phản tối thiểu", "Nhạt hơn thế thì coi như không có chữ."),
            Mark(self.field("min_area"), "Mảng nhỏ nhất", "Bỏ bụi."),
            Mark(self.field("join"), "Nối nét rời", "Cho chữ in phun dạng chấm."),
            Mark(self.field("max_width"), "Ký tự rộng nhất", "Tách hai chữ dính nhau."),
        ], self.crop(w.form, area))
        self.write(w.form.widgets["pattern"], "VT##@#####")
        self.write(box.text, "8")
        self.click(box.forget_btn)
        self.ui.add("canh_bao", "Khung Bộ chữ khi thiếu ký tự dễ nhầm", "gõ 8, bấm Bỏ các ký tự này.", self.panel_, [
            self.m(box.info, "Dòng CHÚ Ý", "Chưa dạy 8 thì 8 có thể bị đọc thành B mà điểm vẫn cao. Dạy cho đủ, hoặc đặt Mẫu chuỗi.", pad=3),
        ], self.crop(box, box))
        self.ui.add("ky_tu_khong_chac", "Ký tự không chắc trên ảnh", "đặt Mẫu chuỗi `VT##@#####`, bỏ số 8 khỏi bộ chữ rồi đọc `train.png`.", w.view, [
            Mark(self.on_image(457, 205, 477, 230), "Khung đỏ của một ký tự", "Nó giống B nhất, mà mẫu chuỗi đòi chữ số ở đây. Bảng Kết quả ghi lý do.", "top"),
            Mark(self.on_image(511, 221, 594, 240), "`?` trong nhãn", "Không đoán bừa: có `?` thì tool KHÔNG ĐẠT."),
        ], self.on_image(200, 170, 640, 270))

    def tree(self):
        w, t = self.win, self.win.pipe_tree
        w.open_job_file(JOB)
        self.label("loi_in_nham")
        self.top("chu_in")
        self.ui.add("cay_chuoi", "Cây tool: đầu ra là chuỗi", "mở job `buoi24_ma_va_chu.json` và ảnh `loi_in_nham.png`.", t, [
            Mark(self.row("chu_in", "text"), "Chuỗi", "Kiểu dữ liệu mới. Kéo được sang Gauge so chuỗi hoặc [Outputs], không kéo được vào chỗ cần số."),
            Mark(self.row("chu_in", "worst_score"), "worst_score", "Điểm của ký tự kém nhất dòng. Tụt dần theo ngày là dấu hiệu máy in sắp hỏng."),
        ], self.tree_crop(self.row("chu_in"), self.row("chu_in", "passed")))
        self.top("chu_dung")
        self.ui.add("gauge_chuoi", "Cây tool: Gauge so hai chuỗi", "cùng job đó.", t, [
            Mark(self.row("chu_dung", "src0", True), "Chuỗi 1, Chuỗi 2", "Hai đầu vào nhận chuỗi từ CodeReader hoặc Ocr."),
            Mark(self.row("chu_dung", "measured"), "“ký tự khác”", "Số ký tự phải sửa để chuỗi này thành chuỗi kia. 0 = giống hệt."),
            Mark(self.row(OUTPUTS_NODE, "out:so_seri", True), "Cột chuỗi trong [Outputs]", "Ghi thẳng số sê-ri vào `ket_qua.csv`."),
        ], self.tree_crop(self.row("chu_dung"), self.row(OUTPUTS_NODE, "out:so_seri", True)))
        self.menu("menu_them_buoc", "Menu Thêm bước", "bấm nút Thêm bước.", w.add_menu, {
            "Gauge: So hai chuỗi (mã và chữ in có giống nhau không)": "Thêm Gauge so chuỗi, rồi kéo hai chuỗi vào."})
        files = w.menuBar().actions()[0].menu()
        samples = next(a.menu() for a in files.actions() if a.menu() and "mẫu" in a.text().lower())
        self.menu("menu_anh_mau", "Menu ảnh mẫu", "File ▸ Ảnh mẫu.", samples, {
            "Nhãn có mã và chữ in (buổi 24)": "9 nhãn giả lập và 3 ảnh bảng chữ để dạy."})

    def run(self) -> bool:
        self.code_reader()
        self.ocr()
        self.tree()
        self.win.close()
        self.ui.write(self.ui.out / "ban_do_ui.md")
        return True


def main(argv: list[str]) -> int:
    out = Path(argv[0]).resolve() if argv else ROOT / "output" / "ui_map_buoi24"
    out.mkdir(parents=True, exist_ok=True)
    m = Mapper(out)
    m.run()
    print(f"{m.ui.count} chỗ mới trên UI, ảnh và ban_do_ui.md nằm trong {out}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
