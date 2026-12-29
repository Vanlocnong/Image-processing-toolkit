"""Bản đồ UI của buổi 23: chụp và đánh số mọi thứ mới trên giao diện (tab Code, bước Script, hộp hỏi trước khi chạy code).

    python scripts/ui_map_buoi23.py [thư_mục_ra]        # mặc định: output/ui_map_buoi23

Ra ảnh .png và ban_do_ui.md (phần này đã được chép vào docs/buoi23_code_trong_job.md). Không ghi đè file nào của dự án.
Nếu một nút hay dòng menu không còn đúng tên, script dừng với lỗi: phải sửa bản đồ theo UI mới.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QRect
from PySide6.QtWidgets import QLabel

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from capture_buoi23 import JOBS, Review  # noqa: E402
from ui_map import Mark, UiMap, where  # noqa: E402
from ui_map_buoi22 import Mapper as Base  # noqa: E402
from vision_toolkit.gui.code_panel import AllowCodeDialog  # noqa: E402

JOB = JOBS / "buoi23_code.json"


class Mapper(Review, Base):
    def __init__(self, out: Path):
        Review.__init__(self, out)
        self.ui = UiMap(out, "9. Bản đồ UI mới của buổi 23", "images/buoi23/ui/")
        self.pending = None

    def shot(self, name, widget=None):
        """drag() gọi shot ngay trước khi thả: chụp thành một mục của bản đồ."""
        self.settle(50)
        self.pending()

    def top(self, key: str):
        t = self.win.pipe_tree
        t.scrollToItem(self.item(key), t.ScrollHint.PositionAtTop)
        self.settle(80)

    def overview(self):
        w = self.win
        w.open_job_file(JOB)
        self.plate("train")
        w.begin_step_edit("be_rong_ranh", code=True)
        w.pipe_tree.setCurrentItem(self.item("be_rong_ranh"))
        self.top("be_rong_ranh")
        self.ui.add("tong_quan", "Tổng quan: chỗ nào trên cửa sổ có thay đổi", "mở `buoi23_code.json`, chuột phải `be_rong_ranh` ▸ Viết code….", w, [
            Mark(where(w.menuBar(), w, w.menuBar().actionGeometry(w.menuBar().actions()[3])), "Menu Pipeline", "Thêm mục cho phép chạy code.", "top"),
            Mark(where(w.pipe_tree, w), "Cây tool", "Đầu ra từ code, bước Script, menu chuột phải mới.", "left"),
            Mark(where(self.hint_label(), w), "Dòng gợi ý", "Đổi chữ: bấm đúp tool để sửa tham số, ROI, code.", "left", 3),
            Mark(where(w.edit_box, w), "Khung “Đang sửa bước …”", "Có từ buổi 22, giờ nằm trên cả hai tab: Áp dụng lấy cả tham số, ROI và code."),
            Mark(where(w.panel_tabs, w), "Hai tab Tool và Code", "Tab Tool là bảng cũ. Tab Code là mới."),
        ], letters=True)
        w.cancel_step_edit()

    def tree(self):
        t = self.win.pipe_tree
        self.top("be_rong_ranh")
        self.ui.add("dau_ra_tu_code", "Cây tool: đầu ra do code tạo", "mở job `buoi23_code.json` và ảnh `train.png`.", t, [
            Mark(self.row("be_rong_ranh", "width"), "Số đo gốc", "Do Caliper đo. Code đọc được nhưng không sửa được."),
            Mark(self.row("be_rong_ranh", "khe_ho"), "Đầu ra có chữ “(từ code)”", "Kéo dây được như đầu ra thường: sang Gauge, tham số, Script, [Outputs]."),
        ], self.tree_crop(self.row("be_rong_ranh"), self.row("be_rong_ranh", "khe_ho")))
        t.scrollToBottom()
        self.settle(80)
        self.ui.add("buoc_script", "Cây tool: bước Script", "cuộn cây xuống cuối.", t, [
            Mark(self.row("hai_lo_deu"), "Dòng tên bước Script", "Thả một số vào đây để thêm đầu vào. Bấm đúp để viết code. Chấm xanh, đỏ như bước khác."),
            Mark(self.row("hai_lo_deu", "in:r_trai", True), "Một đầu vào", "Tên dùng trong code: `ctx.inp[\"r_trai\"]`. F2 hoặc bấm đúp để đổi tên, Delete để bỏ."),
            Mark(self.row("hai_lo_deu", "chenh"), "Một đầu ra", "Sinh ra từ dòng `ctx.out[\"chenh\"] = ...` trong code."),
            Mark(self.row("hai_lo_deu", "passed"), "passed", "Chỉ có khi code gán `ctx.passed`. Kết luận này tính vào kết luận chung của ảnh."),
        ], self.tree_crop(self.row("hai_lo_deu"), self.row("hai_lo_deu", "passed")))

    def script_empty(self):
        w, t = self.win, self.win.pipe_tree
        w.add_script_step()
        t.scrollToBottom()
        self.settle(80)
        self.ui.add("script_moi", "Bước Script vừa thêm", "Thêm bước ▸ Script: code Python tự viết.", t, [
            Mark(self.row("script_1"), "“kéo số cần dùng vào đây”", "Chưa có code thì bước báo LỖI, để job dựng dở không bao giờ ra ĐẠT.")],
            QRect(0, self.row("script_1").y() - 24, t.viewport().width(), 56))

        def dragging():
            self.ui.add("dang_keo", "Đang kéo một số vào bước Script", "giữ chuột ở *measured* của `g_kc_2lo` rồi kéo xuống `script_1`.", t, [
                Mark(self.row("script_1"), "Dòng tên sáng xanh", "Thả vào đây để thêm đầu vào.")],
                QRect(0, self.row("script_1").y() - 90, t.viewport().width(), 130))
        self.pending = dragging
        self.drag(self.item("g_kc_2lo", "measured"), self.item("script_1"), shot="dang_keo")
        w.undo()
        w.undo()

    def menus(self):
        w, t = self.win, self.win.pipe_tree
        self.menu("menu_them_buoc", "Menu Thêm bước", "bấm nút Thêm bước.", w.add_menu, {
            "Script: code Python tự viết": "Thêm bước Script ở cuối job, nơi nối được với mọi bước."})
        self.menu("menu_tool", "Menu chuột phải trên tên tool", "chuột phải lên tên `be_rong_ranh`. Bước Script cũng có dòng này.",
                  t.build_menu(self.item("be_rong_ranh")), {"Viết code…": "Mở thẳng tab Code của bước đó."})
        self.menu("menu_dau_vao", "Menu chuột phải trên một đầu vào của Script", "chuột phải lên `r_trai` của `hai_lo_deu`.",
                  t.build_menu(self.item("hai_lo_deu", "in:r_trai", True)), {
            "Nối từ": "Đổi sang số đo khác, tên trong code giữ nguyên.",
            "Đổi tên đầu vào…": "Tên trong code được sửa theo.",
            "Bỏ đầu vào này": "Code còn dùng tên đó thì bước báo LỖI."})
        self.menu("menu_pipeline", "Menu Pipeline", "bấm Pipeline.", w.menuBar().actions()[3].menu(), {
            "Cho phép chạy code trong job…": "Đổi ý sau khi đã mở job mà không cho chạy code."})

    def editor(self):
        w, p = self.win, self.win.code_panel
        w.begin_step_edit("be_rong_ranh", code=True)
        self.click(p.try_btn)
        panel = w.edit_box.parentWidget()

        def m(widget, what, does, side="right", pad=0):
            return Mark(where(widget, panel), what, does, side, pad)
        self.ui.add("tab_code", "Tab Code", "bấm đúp một tool rồi bấm tab Code, hoặc chuột phải ▸ Viết code….", panel, [
            m(w.panel_tabs.tabBar(), "Tab Tool / Code", "Tool: tham số và ROI. Code: đoạn chạy ngay sau khi tool đo xong."),
            m(p.names, "Code đọc được", "Mọi kết quả của tool và giá trị trên ảnh này. Bấm đúp để chèn vào chỗ con trỏ."),
            m(p.edit, "Ô soạn code", "Enter giữ mức thụt lề, Tab thêm 4 dấu cách, Ctrl+Z hoàn tác trong ô này."),
            m(p.check_btn, "Kiểm tra code", "Chỉ đọc code, chưa chạy: cú pháp và tên các đầu ra.", "left"),
            m(p.try_btn, "Chạy thử trên ảnh này", "Chạy một lần với số trên ảnh đang mở. Job chưa đổi."),
            m(p.message, "Thông báo", "Giá trị các đầu ra, dòng `print`, hoặc lỗi."),
        ])
        p.edit.setPlainText('def after_run(ctx):\n    chot = 23.80\n    ctx.out["khe_ho"] = ctx.result["widht"] - chot\n')
        self.click(p.try_btn)
        self.ui.add("code_loi", "Tab Code khi code có lỗi", "gõ sai `width` thành `widht`, bấm Chạy thử trên ảnh này.", p, [
            Mark(QRect(where(p.edit, p).x() + 2, where(p.edit, p).y() + 34, p.edit.width() - 4, 20), "Dòng lỗi tô nền đỏ", "Hết tô khi bạn gõ tiếp."),
            Mark(where(p.message, p), "Lỗi ở dòng nào, vì sao", "Kể luôn những tên đang có để chép lại cho đúng."),
        ], QRect(0, where(p.edit, p).y() - 6, p.width(), p.height() - where(p.edit, p).y() + 6))
        w.cancel_step_edit()
        self.settle(50)
        w.panel_tabs.setCurrentIndex(1)
        self.settle(80)
        self.ui.add("tab_code_trong", "Tab Code khi không sửa bước nào", "bấm tab Code khi chưa bấm đúp bước nào.", p, [
            Mark(where(p.title, p), "Dòng hướng dẫn", "Các ô bên dưới bị khóa cho tới khi chọn một bước.", pad=3)], QRect(0, 0, p.width(), 190))
        w.panel_tabs.setCurrentIndex(0)

    def trust(self):
        w = self.win
        dlg = AllowCodeDialog(w.pipeline.codes(), "job_nguoi_khac_gui.json", w)
        dlg.show()
        self.settle(80)
        text = next(x for x in dlg.findChildren(QLabel) if "có code ở" in x.text())
        self.ui.add("hoi_truoc", "Hộp “Job này có code Python”", "mở một file job có code chưa từng được cho phép trên máy này.", dlg, [
            Mark(where(text, dlg), "Bước nào có code, rủi ro gì", "Code chạy với quyền của bạn trên máy.", pad=3),
            Mark(where(dlg.view, dlg), "Toàn bộ code", "Chỉ để đọc trước khi quyết định."),
            Mark(where(dlg.allow_btn, dlg), "Cho chạy code", "Nhớ đoạn code này, lần sau không hỏi. Code bị sửa thì hỏi lại.", "left"),
            Mark(where(dlg.deny_btn, dlg), "Không chạy code", "Mặc định. Job vẫn mở, các bước có code báo LỖI."),
        ])
        dlg.close()
        w.pipeline.code_allowed = False
        w._update_job_label()
        w.run_pipeline()
        self.settle(80)
        box = w.pipe_dock.widget()
        self.ui.add("chua_cho_phep", "Đầu khung Pipeline khi code chưa được phép chạy", "chọn Không chạy code ở hộp trên.", box, [
            Mark(where(w.pipe_name, box), "“code chưa được phép chạy”", "Cho phép sau bằng menu Pipeline ▸ Cho phép chạy code trong job….")],
            QRect(0, 0, box.width(), where(w.pipe_verdict, box).bottom() + 6))
        w.pipeline.code_allowed = True
        w.run_pipeline()

    def run(self) -> bool:
        self.overview()
        self.tree()
        self.script_empty()
        self.menus()
        self.editor()
        self.trust()
        self.boxes_rename()
        self.win.close()
        self.ui.write(self.ui.out / "ban_do_ui.md")
        return True

    def boxes_rename(self):
        self.popup(lambda: self.win.rename_script_input_dialog("hai_lo_deu", "r_trai"), "doi_ten_dau_vao", "Hộp nhập “Đổi tên đầu vào”",
                   "F2 hoặc bấm đúp một đầu vào của bước Script.",
                   lambda b: [Mark(b.rect().adjusted(6, 6, -6, -6), "Tên mới", "Chỉ gồm chữ, số, dấu _. Trong code, `ctx.inp[\"tên cũ\"]` được đổi theo.")])


def main(argv: list[str]) -> int:
    out = Path(argv[0]).resolve() if argv else ROOT / "output" / "ui_map_buoi23"
    out.mkdir(parents=True, exist_ok=True)
    m = Mapper(out)
    m.run()
    print(f"{m.ui.count} chỗ mới trên UI, ảnh và ban_do_ui.md nằm trong {out}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
