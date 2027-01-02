"""Bản đồ UI của buổi 26: chụp và đánh số mọi thứ mới trên giao diện (cửa sổ chuyển đổi ảnh, bước ImageConvert trong job).

    python scripts/ui_map_buoi26.py [thư_mục_ra]        # mặc định: output/ui_map_buoi26

Ra ảnh .png và ban_do_ui.md (phần này đã được chép vào docs/buoi26_image_convert.md). Không ghi đè file nào của dự án.
Nếu một nút hay dòng menu không còn đúng tên, script dừng với lỗi: phải sửa bản đồ theo UI mới.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from capture_buoi26 import BAYER, JOBS, Review  # noqa: E402
from ui_map import Mark, UiMap, where  # noqa: E402
from ui_map_buoi22 import Mapper as Base  # noqa: E402


class Mapper(Review, Base):
    def __init__(self, out: Path):
        Review.__init__(self, out)
        self.ui = UiMap(out, "9. Bản đồ UI mới của buổi 26", "images/buoi26/ui/")

    def shot(self, name, widget=None):
        """Các bước dùng lại của Review không chụp ảnh riêng ở đây."""

    @staticmethod
    def field(d, name, what, does) -> Mark:
        """Cả dòng tham số (chữ và ô), để đường chỉ số không gạch lên chữ."""
        w = d.form.widgets[name]
        return Mark(where(d.form.layout().labelForField(w), d).united(where(w, d)), what, does, "left", 2)

    @staticmethod
    def note_rect(d):
        r = where(d.note, d)
        r.setHeight(d.note.heightForWidth(d.note.width()) if d.note.text() else 20)
        return r

    def menus(self):
        bar = {a.text().replace("&", ""): a.menu() for a in self.win.menuBar().actions()}
        file = bar["File"]
        self.menu("menu_file", "Menu File", "bấm File.", file, {
            "Chuyển đổi ảnh Bayer / RAW…": "Mở cửa sổ chuyển đổi bên dưới, với ảnh đang mở làm nguồn. Phím tắt Ctrl+I."})
        samples = next(a.menu() for a in file.actions() if a.menu() and "mẫu" in a.text())
        self.menu("menu_anh_mau", "Menu con ảnh mẫu", "File ▸ ảnh mẫu.", samples, {
            "Ảnh Bayer và RAW (buổi 26)": "5 ảnh Bayer RGGB, 4 kiểu Bayer của cùng một cảnh, 2 file RAW. Tất cả là ảnh giả lập."})
        self.menu("menu_them_buoc", "Menu Thêm bước", "bấm nút Thêm bước trên cây tool.", self.win.add_menu, {
            "ImageConvert: ảnh Bayer → ảnh xám…": "Thêm bước đổi ảnh vào **đầu** job. Mọi tool bên dưới nhận ảnh xám.",
            "ImageConvert: ảnh xám → ảnh Bayer…": "Chiều ngược lại."})

    def window_bayer(self):
        self.open("raw/train.raw")
        d = self.window()

        def m(widget, what, does, side="right"):
            return Mark(where(widget, d), what, does, side)
        self.ui.add("cua_so_raw", "Cửa sổ Chuyển đổi ảnh: RAW → xám", r"mở `samples\bayer\raw\train.raw` rồi bấm Ctrl+I.", d, [
            self.field(d, "direction", "Chiều đổi", "Bayer → xám hoặc xám → Bayer."),
            self.field(d, "pattern", "Kiểu Bayer", "RGGB, BGGR, GBRG, GRBG: màu của 2 × 2 pixel ở góc trên trái."),
            self.field(d, "method", "Cách nội suy", "4 cách, so sánh ở mục 4. Mặc định là theo cạnh."),
            self.field(d, "bits", "Số bit của ảnh Bayer", "RAW thì lấy từ `.json`. “Theo kiểu ảnh” = 8 hoặc 16 tùy file ảnh."),
            self.field(d, "black_level", "Mức đen", "Giá trị của pixel khi không có ánh sáng. Được trừ đi trước tiên."),
            self.field(d, "gain_r", "Hệ số kênh đỏ", "Cân bằng trắng. Chỉnh cho bàn cờ trên vật màu xám biến mất."),
            self.field(d, "gain_b", "Hệ số kênh lam", "Như trên, cho kênh lam."),
            self.field(d, "gray_bits", "Số bit của ảnh xám", "8 hoặc 16."),
            Mark(self.note_rect(d), "Dòng kết quả", "Trung bình từng kênh, phần trăm pixel bão hòa, và cảnh báo nếu có.", "left", 3),
            m(d.after, "Cả ảnh, trước và sau", "Bấm vào đâu thì ô bên dưới phóng to chỗ đó."),
            m(d.zoom_after, "Ô phóng to 8 lần", "Bên trái là bàn cờ Bayer, bên phải phải phẳng. Còn bàn cờ ở bên phải là sai kiểu Bayer hoặc sai cân bằng trắng."),
        ])
        src = d.source.parentWidget()
        self.ui.add("cua_so_nguon", "Cửa sổ Chuyển đổi ảnh: ảnh nguồn", "cùng cửa sổ đó, góc trên trái.", d, [
            Mark(where(d.source, d), "Ảnh nguồn", "Cỡ ảnh, số bit, kiểu Bayer và tên file `.json` đang dùng. Lỗi của RAW cũng hiện ở đây, màu đỏ.", "left", 3),
            m(d.open_btn, "Mở ảnh hoặc RAW…", "Chọn ảnh nguồn khác. Nhận PNG, BMP, TIFF, JPG và `.raw`.", "left"),
            m(d.config_btn, "Chọn file .json…", "Chỉ có khi nguồn là RAW: chọn cấu hình bằng tay khi tên không khớp tự động."),
        ], where(src, d))
        self.ui.add("cua_so_nut", "Cửa sổ Chuyển đổi ảnh: hàng nút", "cùng cửa sổ đó, phía dưới.", d, [
            m(d.view_btn, "Mở kết quả trong viewer", "Đưa ảnh đã đổi vào viewer để đo ngay, không cần lưu.", "left"),
            m(d.save_btn, "Lưu thành ảnh…", "PNG, TIFF, BMP. Không cho lưu JPEG vì JPEG nén mất dữ liệu.", "top"),
            m(d.raw_btn, "Lưu thành RAW + .json…", "Ghi cả hai file cùng lúc. Mờ khi đang đổi sang xám.", "top"),
        ], d.buttons.geometry().adjusted(-4, -6, 4, 6))
        d.close()

    def window_wrong(self):
        self.open("train.png")
        d = self.window()
        self.number_in(d, "gain_r", 1.6)
        self.number_in(d, "gain_b", 1.4)
        self.choose(d, "pattern", "GRBG")
        self.ui.add("sai_kieu", "Cảnh báo chọn sai kiểu Bayer", r"mở `samples\bayer\train.png` (RGGB), Ctrl+I, chọn kiểu GRBG.", d, [
            Mark(self.note_rect(d), "Cảnh báo", "Hai nửa kênh lục phải gần bằng nhau. Lệch nhiều là đã chọn sai kiểu. **Không bắt được** khi nhầm RGGB với BGGR.", "left", 3),
            Mark(where(d.zoom_after, d), "Ảnh sau khi đổi còn bàn cờ", "Dấu hiệu nhìn được bằng mắt của sai kiểu hoặc sai cân bằng trắng.")])
        d.close()

    def window_back(self):
        self.win.open_image(ROOT / "samples" / "plate" / "train.png")
        d = self.window()
        self.choose(d, "direction", "xám → Bayer")
        self.ui.add("cua_so_nguoc", "Cửa sổ Chuyển đổi ảnh: xám → Bayer / RAW", r"mở `samples\plate\train.png`, Ctrl+I, chọn chiều xám → Bayer.", d, [
            self.field(d, "method", "Ô mờ", "Không có tác dụng với chiều này."),
            Mark(where(d.packing_label, d).united(where(d.packing, d)), "Cách ghi file RAW", "Mỗi pixel 1 hoặc 2 byte, hoặc nén MIPI (10, 12, 14 bit).", "left", 2),
            Mark(self.note_rect(d), "Nhắc về màu", "Ảnh xám không còn thông tin màu, nên Bayer tạo ra là của vật không màu.", "left", 3)])
        d.close()

    def job(self):
        w, t = self.win, self.win.pipe_tree
        w.open_job_file(JOBS / "buoi26_anh_bayer.json")
        self.open("train.png")
        t.scrollToTop()
        self.settle(80)
        name = w.pipeline.names()[0]
        self.ui.add("cay_tool", "Cây tool: bước ImageConvert", r"mở job `buoi26_anh_bayer.json` và ảnh `samples\bayer\train.png`.", t, [
            Mark(self.row(name), "Bước đổi ảnh", "Bấm đúp để sửa."),
            Mark(self.row(name, "image"), "Ảnh xám", "Dây dày đi từ đây tới mọi tool đọc ảnh phía dưới. Tool phía trên bước này vẫn nhận ảnh gốc."),
            Mark(self.row(name, "mean_r"), "Số đo của ảnh", "Trung bình đỏ, lục, lam, độ lệch hai nửa lục, phần trăm bão hòa. Kéo vào Gauge hoặc [Outputs] được."),
        ], self.tree_crop(self.row(name), self.row(name, "clipped_pct")))
        self.menu("menu_buoc", "Menu chuột phải trên bước ImageConvert", "chuột phải lên tên bước.", t.build_menu(self.item(name)), {
            "Sửa cách đổi ảnh…": "Mở cửa sổ xem trước bên dưới."})
        self.popup(lambda: w.edit_convert_dialog(name), "cua_so_buoc", "Cửa sổ sửa bước ImageConvert", "bấm đúp bước trên cây.", lambda d: [
            Mark(where(d.form, d), "Tham số", "Giống cửa sổ chuyển đổi, không có nút chọn và lưu file.", "left", 4),
            Mark(where(d.ok_btn, d), "OK", "Áp dụng, train lại Fixture vì ảnh để đo đã khác, chạy lại job. Ctrl+Z để hoàn tác.", "left")])

    def run(self) -> bool:
        assert BAYER.is_dir()
        self.menus()
        self.window_bayer()
        self.window_wrong()
        self.window_back()
        self.job()
        self.win.close()
        self.ui.write(self.ui.out / "ban_do_ui.md")
        return True


def main(argv: list[str]) -> int:
    out = Path(argv[0]).resolve() if argv else ROOT / "output" / "ui_map_buoi26"
    out.mkdir(parents=True, exist_ok=True)
    m = Mapper(out)
    m.run()
    print(f"{m.ui.count} chỗ mới trên UI, ảnh và ban_do_ui.md nằm trong {out}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
