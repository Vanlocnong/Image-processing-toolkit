"""Bản đồ UI của buổi 22: chụp và đánh số mọi thứ mới trên giao diện.

    python scripts/ui_map_buoi22.py [thư_mục_ra]        # mặc định: output/ui_map_buoi22

Ra ảnh .png và ban_do_ui.md (phần này đã được chép vào docs/buoi22_so_do_vao_tham_so.md). Không ghi đè file nào của dự án.
Nếu một nút, dòng menu hay hộp thoại không còn đúng tên, script dừng với lỗi: phải sửa bản đồ theo UI mới.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QPoint, QRect, QTimer
from PySide6.QtWidgets import QDialogButtonBox, QLabel, QMenu, QToolTip

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from capture_buoi22 import JOBS, LIGHT, Review  # noqa: E402
from ui_map import Mark, UiMap, where  # noqa: E402
from vision_toolkit.core.terminals import OUTPUTS_NODE  # noqa: E402
from vision_toolkit.gui.link_dialog import ParamLinkDialog  # noqa: E402
from vision_toolkit.gui.roi_edit import RECT, RoiShape  # noqa: E402

TRAIN = ROOT / "samples" / "plate" / "train.png"


class Mapper(Review):
    def __init__(self, out: Path):
        super().__init__(out)
        self.ui = UiMap(out, "10. Bản đồ UI mới của buổi 22", "images/buoi22/ui/")

    # --- khung của từng thứ, hỏi thẳng widget ---
    def row(self, key, name=None, is_input=False) -> QRect:
        t = self.win.pipe_tree
        r = t.visualItemRect(self.item(key, name, is_input))
        assert r.height() > 0 and t.viewport().rect().contains(r.center()), (key, name, "không nằm trong vùng nhìn thấy")
        return where(t.viewport(), t, QRect(4, r.y(), 330, r.height()))

    def tree_crop(self, first: QRect, last: QRect) -> QRect:
        return QRect(0, first.y() - 4, self.win.pipe_tree.viewport().width(), last.bottom() - first.y() + 10)

    def menu(self, name, title, how, menu: QMenu, does: dict[str, str]):
        """Hiện menu thật rồi chụp. does: chữ trên menu → giải thích; thiếu dòng nào trên menu là lỗi."""
        menu.popup(QPoint(40, 40))
        self.settle(80)
        acts = {a.text().split("\t")[0]: a for a in menu.actions()}
        self.ui.add(name, title, how, menu, [Mark(menu.actionGeometry(acts[t]), t, d) for t, d in does.items()])
        menu.close()

    def popup(self, trigger, name, title, how, marks):
        """trigger mở một hộp thoại chặn viewer. Hẹn giờ: chụp nó rồi đóng."""
        seen = []

        def go():
            box = self.app.activeModalWidget()
            if box is None:
                QTimer.singleShot(100, go)
                return
            self.settle(80)
            seen.append(box.windowTitle())
            self.ui.add(name, title, f"{how} Tiêu đề cửa sổ: “{box.windowTitle()}”.", box, marks(box))
            box.reject()
        QTimer.singleShot(200, go)
        trigger()
        assert seen, f"{title}: hộp thoại không hiện"

    @staticmethod
    def text_of(box) -> QRect:
        """Dòng chữ chính của một hộp thoại."""
        return where(max((x for x in box.findChildren(QLabel) if x.isVisible() and x.text()), key=lambda x: x.width() * x.height()), box)

    # --- từng phần của bản đồ ---
    def tree(self):
        w, t = self.win, self.win.pipe_tree
        w.open_job_file(JOBS / "buoi22_nguong_theo_nen.json")
        self.light("tot_den_100")
        t.setCurrentItem(self.item("vet_ban"))
        t.scrollToItem(self.item("nen"), t.ScrollHint.PositionAtTop)
        self.settle(80)
        self.ui.add("day_tham_so", "Cây tool: dây chạy vào tham số", "mở job `buoi22_nguong_theo_nen.json` và một ảnh.", t, [
            Mark(self.row("nen", "mean"), "Số đo nguồn", "Kéo dòng này thả lên tên một tool để nối vào tham số."),
            Mark(self.row("vet_ban", "param:threshold", True), "Dòng tham số nhận dây",
                 "Chỉ hiện khi tham số đã có dây. Số xám là giá trị đang dùng trên ảnh này. Rê chuột để xem công thức, bấm đúp để sửa."),
        ], self.tree_crop(self.row("nen"), self.row("vet_ban", "count")))
        self.light("den_hong_040")
        t.scrollToItem(self.item("nen"), t.ScrollHint.PositionAtTop)
        self.settle(80)
        self.ui.add("ngoai_gioi_han", "Cây tool: giá trị ra ngoài giới hạn", "cùng job đó, mở ảnh `den_hong_040.png`.", t, [
            Mark(self.row("vet_ban"), "Chấm đỏ và chữ LỖI", "Bước này không chạy, cả job là LỖI."),
            Mark(self.row("vet_ban", "param:threshold", True), "“63.83 ngoài 100 … 215”", "Giá trị nhận được và giới hạn bị vượt."),
        ], self.tree_crop(self.row("vet_ban"), self.row("vet_ban", "count")))
        self.light("tot_den_100")
        t.scrollToBottom()
        self.settle(80)
        names = [o.name for o in w.pipeline.outputs]
        self.ui.add("outputs", "Cây tool: nút [Outputs]", "cuộn cây xuống cuối.", t, [
            Mark(self.row(OUTPUTS_NODE), "[Outputs]", "Thả một số vào đây để có thêm một cột. Khi trống, dòng này ghi “kéo số cần báo ra vào đây”."),
            Mark(self.row(OUTPUTS_NODE, f"out:{names[0]}", True), "Một cột báo ra",
                 "Tên cột trong `ket_qua.csv` và giá trị trên ảnh này. F2 hoặc bấm đúp để đổi tên, Alt+↑/↓ đổi thứ tự, Delete để bỏ."),
        ], self.tree_crop(self.row(OUTPUTS_NODE), self.row(OUTPUTS_NODE, f"out:{names[-1]}", True)))

    def tree_more(self):
        """Những trạng thái chỉ hiện trong lúc thao tác: đang kéo, rê chuột, [Outputs] trống, bảng kết quả."""
        w, t = self.win, self.win.pipe_tree
        self.drag(self.item("g_r_trai", "measured"), self.item(OUTPUTS_NODE), shot="dang_keo")
        w.undo()
        tip = self.item("vet_ban", "param:threshold", True).toolTip(0)
        assert "giới hạn" in tip
        QToolTip.showText(QPoint(60, 60), tip, t)
        self.settle(150)
        label = next(x for x in self.app.topLevelWidgets() if x.metaObject().className() == "QTipLabel")
        self.ui.add("chu_khi_re_chuot", "Chữ hiện khi rê chuột lên dòng tham số nhận dây", "rê chuột lên *Ngưỡng cố định* của `vet_ban`.", label, [
            Mark(label.rect(), "Công thức và giới hạn", "Tham số được tính thế nào và khi nào thì báo LỖI.", pad=3)])
        QToolTip.hideText()
        w.pipe_tabs.setCurrentWidget(w.pipe_table)
        self.settle(80)
        row = w.pipeline.names().index("vet_ban")
        w.pipe_table.selectRow(row)
        w.pipe_table.scrollToItem(w.pipe_table.item(row, 0))
        self.settle(80)
        tb = w.pipe_table
        cell = tb.visualRect(tb.model().index(row, 0))
        r = where(tb.viewport(), tb, QRect(2, cell.y(), tb.viewport().width() - 4, cell.height()))
        self.ui.add("bang_ket_qua", "Tab Bảng kết quả", "bấm tab Bảng kết quả phía trên cây.", tb, [
            Mark(r, "Dòng của một tool", "Bấm đúp để sửa tool đó, trước đây chỉ dòng Gauge bấm đúp được. Cột Tool ở bên phải ghi thêm dây vào tham số.")],
            QRect(0, max(0, r.y() - 70), tb.width(), r.height() + 140))
        w.pipe_tabs.setCurrentIndex(0)
        w.open_job_file(JOBS / "buoi12_do_luong.json")
        self.light("tot_den_100")
        t.scrollToBottom()
        self.settle(80)
        self.ui.add("outputs_trong", "Nút [Outputs] khi chưa chọn cột nào", "mở job cũ, ví dụ `buoi12_do_luong.json`, cuộn cây xuống cuối.", t, [
            Mark(self.row(OUTPUTS_NODE), "“kéo số cần báo ra vào đây”", "Chưa chọn gì thì CSV vẫn có mỗi Gauge một cột như trước.")],
            QRect(0, self.row(OUTPUTS_NODE).y() - 24, t.viewport().width(), 56))
        w.open_job_file(JOBS / "buoi22_nguong_theo_nen.json")
        self.light("tot_den_100")

    def shot(self, name, widget=None):
        if name != "dang_keo":
            return super().shot(name, widget)
        self.settle(50)
        t = self.win.pipe_tree
        self.ui.add("dang_keo", "Đang kéo một số đo", "giữ chuột ở *measured* của `g_r_trai` rồi kéo xuống [Outputs].", t, [
            Mark(self.row(OUTPUTS_NODE), "Dòng tên sáng xanh", "Thả vào đây được. Tên tool nhận được số đo cũng sáng như vậy, thả vào thì mở hộp thoại nối dây.")],
            QRect(0, self.row(OUTPUTS_NODE).y() - 90, t.viewport().width(), 180))

    def overview(self):
        w = self.win
        w.open_job_file(JOBS / "buoi22_nguong_theo_nen.json")
        self.light("tot_den_120")
        w.begin_step_edit("vet_ban")
        w.pipe_tree.setCurrentItem(self.item("vet_ban"))
        w.pipe_tree.scrollToItem(self.item("nen"), w.pipe_tree.ScrollHint.PositionAtTop)
        self.settle(100)
        file_menu = w.menuBar().actionGeometry(w.menuBar().actions()[0])
        self.ui.add("tong_quan", "Tổng quan: chỗ nào trên cửa sổ có thay đổi", "mở `buoi22_nguong_theo_nen.json`, bấm đúp `vet_ban`.", w, [
            Mark(where(w.menuBar(), w, file_menu), "Menu File ▸ Ảnh mẫu", "Thêm bộ ảnh đèn mạnh yếu.", "left"),
            Mark(where(w.pipe_tree, w), "Cây tool", "Dây vào tham số, nút [Outputs], menu chuột phải mới, hộp thoại nối dây.", "left"),
            Mark(where(self.hint_label(), w), "Dòng gợi ý", "Đổi chữ.", "left", 3),
            Mark(where(w.statusBar(), w), "Thanh dưới", "Thông báo mới khi đang sửa dở.", "left"),
            Mark(where(w.edit_box, w), "Khung “Đang sửa bước …”", "Mới hoàn toàn, chỉ hiện khi đang sửa một tool trong job."),
        ], letters=True)
        w.cancel_step_edit()

    def hint_label(self) -> QLabel:
        return next(x for x in self.win.pipe_dock.findChildren(QLabel) if x.text().startswith("Kéo từ đầu ra"))

    def menus(self):
        t = self.win.pipe_tree
        self.menu("menu_tool", "Menu chuột phải trên tên tool", "chuột phải lên tên `vet_ban`.", t.build_menu(self.item("vet_ban")), {
            "Sửa tham số và ROI…": "Đưa tool lên bảng bên phải để sửa. Giống bấm đúp.",
            "Cho tham số nhận số đo…": "Mở hộp thoại nối dây mà không cần kéo."})
        self.menu("menu_tham_so", "Menu chuột phải trên dòng tham số nhận dây", "chuột phải lên *Ngưỡng cố định* của `vet_ban`.",
                  t.build_menu(self.item("vet_ban", "param:threshold", True)), {
            "Sửa hệ số và giới hạn…": "Mở lại hộp thoại với dây đang có.",
            "Bỏ dây, dùng giá trị cố định": "Tham số quay về số cố định đã lưu trong tool."})
        src = t.build_menu(self.item("nen", "mean"))
        sub = next(a.menu() for a in src.actions() if a.text() == "Nối tới")
        first = next(a.text() for a in sub.actions() if a.text().endswith("▸ một tham số…"))
        self.menu("menu_mot_tham_so", "Menu con “Nối tới” của một số đo", "chuột phải lên *mean* của `nen`, chọn Nối tới.", sub, {
            first: "Mở hộp thoại nối dây cho tool đó. Mỗi tool nằm dưới bước nguồn có một dòng như vậy.",
            "[Outputs]": "Báo số này ra thành một cột."})
        self.menu("menu_outputs", "Menu chuột phải trên một cột của [Outputs]", "chuột phải lên một dòng trong [Outputs].",
                  t.build_menu(self.item(OUTPUTS_NODE, f"out:{self.win.pipeline.outputs[0].name}", True)), {
            "Nối từ": "Đổi nguồn của cột này sang số đo khác.",
            "Đổi tên cột…": "Đặt tên cột trong CSV.",
            "Đưa lên": "Cột này đứng trước cột phía trên.",
            "Đưa xuống": "Cột này đứng sau cột phía dưới.",
            "Bỏ khỏi [Outputs]": "Bỏ cột khỏi báo cáo. Kết luận của job không đổi."})
        files = self.win.menuBar().actions()[0].menu()
        samples = next(a.menu() for a in files.actions() if a.text() == "Ảnh mẫu")
        self.menu("menu_anh_mau", "Menu File ▸ Ảnh mẫu", "bấm File, chọn Ảnh mẫu.", samples, {
            "Tấm chi tiết, đèn mạnh yếu (buổi 22)": "Mở nhanh 6 ảnh trong `samples\\anh_sang`."})

    def link_dialog(self):
        w = self.win
        w.open_image(TRAIN)
        dlg = ParamLinkDialog(w.pipeline, w.pipeline_result, "vet_ban", "threshold", None, w)
        dlg.show()
        self.settle(80)
        ok = dlg.buttons.button(QDialogButtonBox.StandardButton.Ok)

        def m(widget, what, does, side="right"):
            return Mark(where(widget, dlg), what, does, side, 5 if widget is dlg.preview else 0)
        self.ui.add("hop_thoai_noi_day", "Hộp thoại nối số đo vào tham số",
                    "thả số đo lên tên tool, hoặc bấm đúp dòng tham số nhận dây. Tiêu đề cửa sổ: “Số đo chạy vào tham số của vet_ban”.", dlg, [
            m(dlg.param, "Tham số", "Tham số sẽ nhận số đo. Chỉ liệt kê tham số nối được và đang có tác dụng."),
            m(dlg.source, "Lấy từ số đo", "Bước nguồn và số đo, chỉ gồm các bước nằm phía trên."),
            m(dlg.gain, "Nhân với", "Hệ số. Dùng khi đèn mạnh yếu."),
            m(dlg.offset, "Cộng thêm", "Số cộng. Dùng khi cả ảnh bị cộng thêm một lượng cố định."),
            m(dlg.low, "Giới hạn dưới", "Nhỏ hơn số này thì bước báo LỖI."),
            m(dlg.high, "Giới hạn trên", "Lớn hơn số này thì bước báo LỖI."),
            m(dlg.preview, "Dòng tính thử, xanh", "Giá trị tham số trên ảnh đang mở, đổi ngay khi bạn sửa số."),
            m(ok, "OK", "Nối dây rồi chạy lại job. Ctrl+Z để hoàn tác.", "left"),
        ])
        dlg.low.setValue(300)
        assert not ok.isEnabled()
        self.settle(50)
        self.ui.add("hop_thoai_sai", "Hộp thoại nối dây khi điền sai", "đặt giới hạn dưới lớn hơn giới hạn trên.", dlg, [
            m(dlg.preview, "Dòng tính thử, đỏ", "Nói rõ sai ở đâu."),
            m(ok, "OK bị khóa", "Không nối được cho tới khi sửa xong.", "left"),
        ])
        dlg.close()

    def edit_panel(self):
        w = self.win
        self.light("tot_den_120")
        w.begin_step_edit("vet_ban")
        self.settle(80)
        panel = w.edit_box.parentWidget()

        def m(widget, what, does, side="right"):
            return Mark(where(widget, panel), what, does, side, 4 if widget is w.edit_note else 0)
        self.ui.add("bang_sua_tool", "Bảng bên phải khi đang sửa một tool trong job", "bấm đúp tên tool trên cây, hoặc dòng của nó ở tab Bảng kết quả.",
                    panel, [
            m(w.edit_note, "Khung cam “Đang sửa bước …”", "Nhắc rằng job chưa đổi, ROI đang hiện theo ảnh nào, tham số nào nhận qua dây."),
            m(w.edit_apply, "Áp dụng vào job", "Ghi tham số và ROI vào job, rồi chạy lại. Ctrl+Z để hoàn tác.", "left"),
            m(w.edit_cancel, "Thôi", "Bỏ phần đang sửa, job giữ nguyên."),
            m(w.tool_combo, "Ô chọn tool bị khóa", "Đang sửa thì không đổi loại tool. Muốn loại khác thì thêm bước mới."),
            m(w.form.widgets["threshold"], "Tham số nhận qua dây bị khóa", "Hiện giá trị trên ảnh này. Rê chuột để xem công thức. Muốn tự đặt thì bỏ dây trước."),
        ], QRect(0, 0, panel.width(), where(w.form.widgets["threshold"], panel).bottom() + 12))

    def boxes(self):
        w = self.win
        w.form.set_value("min_area", 20)
        self.settle(50)
        w.link_param_dialog("", "", "vet_ban", "threshold")
        self.ui.add("tu_choi", "Thanh dưới khi đang sửa dở", "đang sửa dở một tool mà làm việc khác với job.", w.statusBar(), [
            Mark(QRect(2, 1, w.statusBar().fontMetrics().horizontalAdvance(self.say()) + 12, w.statusBar().height() - 2),
                 "“Không được: đang sửa dở vet_ban…”", "Phần đang sửa không bị mất âm thầm. Bấm Áp dụng vào job hoặc Thôi trước."),
        ], QRect(0, 0, 640, w.statusBar().height()))
        w.ask_unsaved = True
        self.popup(w.confirm_leave_job, "chua_luu", "Hộp “Job chưa lưu” kể thêm bước đang sửa", "đóng viewer hoặc mở job khác khi đang sửa dở.",
                   lambda b: [Mark(self.text_of(b), "“bước vet_ban đang sửa, chưa Áp dụng”", "Dòng mới trong hộp có từ buổi 19.", pad=5)])
        w.ask_unsaved = False
        w.form.set_value("max_area", 5)
        self.popup(w.apply_step_edit, "tham_so_sai", "Hộp báo “Tham số không hợp lệ”", "bấm Áp dụng vào job khi các tham số mâu thuẫn nhau.",
                   lambda b: [Mark(self.text_of(b), "Lý do", "Job giữ nguyên, bảng sửa vẫn mở để bạn sửa tiếp.", pad=5)])
        w.cancel_step_edit()
        w.begin_step_edit("vet_ban")
        w.open_image(ROOT / "samples" / "sfr" / "tot.png")
        w.view.set_roi(RoiShape(RECT, 200, 200, 80, 60))
        self.popup(w.apply_step_edit, "chua_ap_dung", "Hộp báo “Chưa áp dụng được”", "vẽ ROI trên ảnh mà Fixture không tìm thấy vật, rồi bấm Áp dụng.",
                   lambda b: [Mark(self.text_of(b), "Lý do", "Không biết vật nằm đâu thì không đổi ROI về ảnh train được, nên không ghi vào job.", pad=5)])
        w.cancel_step_edit()
        w.open_image(TRAIN)
        name, taken = (o.name for o in w.pipeline.outputs[:2])
        self.popup(lambda: w.rename_output_dialog(name), "doi_ten_cot", "Hộp nhập “Đổi tên cột”", "F2 hoặc bấm đúp một dòng trong [Outputs].",
                   lambda b: [Mark(b.rect().adjusted(6, 6, -6, -6), "Tên mới", "Tên cột trong `ket_qua.csv` và `tong_hop.csv`.")])
        self.popup(lambda: w.rename_output(name, taken), "trung_ten", "Hộp báo “Không sửa được job”", "đặt tên cột trùng với cột khác.",
                   lambda b: [Mark(self.text_of(b), "Lý do", "Hộp có từ buổi 21, giờ dùng thêm cho cột và dây tham số. Job giữ nguyên.", pad=5)])

    def hint(self):
        label = self.hint_label()
        assert "Bấm đúp tool: sửa tham số và ROI" in label.text()
        self.ui.add("goi_y", "Dòng gợi ý dưới cây", "luôn hiện dưới cây tool.", label, [
            Mark(label.rect(), "Dòng gợi ý", "Đổi chữ: bấm đúp tool để sửa tham số và ROI, bấm đúp Gauge để sửa dung sai.", pad=5)])

    def run(self) -> bool:
        self.overview()
        self.tree()
        self.tree_more()
        self.menus()
        self.link_dialog()
        self.edit_panel()
        self.boxes()
        self.hint()
        self.win.close()
        self.ui.write(self.ui.out / "ban_do_ui.md")
        return True


def main(argv: list[str]) -> int:
    out = Path(argv[0]).resolve() if argv else ROOT / "output" / "ui_map_buoi22"
    out.mkdir(parents=True, exist_ok=True)
    m = Mapper(out)
    m.run()
    print(f"{m.ui.count} chỗ mới trên UI, ảnh và ban_do_ui.md nằm trong {out}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
