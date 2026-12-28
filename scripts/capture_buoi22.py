"""Chạy các bước review buổi 22 (số đo vào tham số, [Outputs], sửa tool trong job) trên viewer thật bằng CHUỘT giả lập, kiểm tra và chụp.

    python scripts/capture_buoi22.py [thư_mục_ra]        # mặc định: output/review_buoi22/anh

Không ghi đè file nào của dự án. Cửa sổ tự mở rồi tự đóng, đừng bấm vào nó. Mã thoát 0 nếu mọi bước đúng mong đợi.
"""
from __future__ import annotations

import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QTimer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from capture_buoi21 import Review as Base  # noqa: E402
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI  # noqa: E402
from vision_toolkit.core.terminals import OUTPUTS_NODE  # noqa: E402
from vision_toolkit.gui.link_dialog import ParamLinkDialog  # noqa: E402

JOBS = ROOT / "vision_toolkit" / "jobs"
LIGHT = ROOT / "samples" / "anh_sang"
WORK = ROOT / "output" / "review_buoi22"


class Review(Base):
    def light(self, name: str):
        self.win.open_image(LIGHT / f"{name}.png")

    def fill_dialog(self, shot: str, **values):
        """Chờ hộp thoại nối dây hiện ra thì điền, chụp, rồi bấm OK (hộp thoại chặn viewer nên phải hẹn giờ trước)."""
        def go():
            dlg = self.app.activeModalWidget()
            if not isinstance(dlg, ParamLinkDialog):
                QTimer.singleShot(100, go)
            else:
                for name, v in values.items():
                    getattr(dlg, name).setValue(v)
                self.shot(shot, dlg)
                dlg.buttons.button(dlg.buttons.StandardButton.Ok).click()
        QTimer.singleShot(300, go)

    def link(self):
        """A. Từ job buổi 12: ngưỡng cố định sai ở đâu, rồi cho nó đi theo nền."""
        w = self.win
        w.open_job_file(JOBS / "buoi12_do_luong.json")
        self.light("tot_den_080")
        self.verdict("A1", KHONG_DAT)                       # báo hỏng oan
        self.shot("a1_bao_hong_oan")
        self.light("vet_den_135")
        self.verdict("A2", DAT)                             # bỏ lọt vết bẩn
        self.shot("a2_bo_lot")
        w.open_job_file(JOBS / "buoi22_nguong_theo_nen.json")
        w.disconnect_wire("vet_ban", "param:threshold")     # tự nối lại bằng chuột
        w.open_image(ROOT / "samples" / "plate" / "train.png")
        self.fill_dialog("a3_hop_thoai", low=100, high=215)
        self.drag(self.item("nen", "mean"), self.item("vet_ban"), shot="a3_dang_keo")
        self.near("A3", "Ngưỡng trên ảnh train", self.number("vet_ban", "threshold"), 160, 0.1, "")
        for name, want in (("tot_den_080", DAT), ("tot_den_120", DAT), ("vet_den_080", KHONG_DAT), ("vet_den_135", KHONG_DAT)):
            self.light(name)
            self.verdict("A4", want)
        self.shot("a4_vet_ban_den_135")
        self.light("den_hong_040")
        self.verdict("A5", LOI)
        w.pipe_tree.setCurrentItem(self.item("vet_ban", "param:threshold", True))
        w.pipe_tree.scrollToItem(self.item("vet_ban"), w.pipe_tree.ScrollHint.PositionAtCenter)
        self.shot("a5_den_hong")

    def outputs(self):
        w = self.win
        self.light("tot_den_100")
        self.drag(self.item("g_r_trai", "measured"), self.item(OUTPUTS_NODE), shot="b1_keo_vao_outputs")
        names = ["rong_ranh", "kc_hai_lo", "so_vet", "do_sang_nen", "g_r_trai"]
        self.same("B1", "Cột báo ra", names, [o.name for o in w.pipeline.outputs])
        w.pipe_tree.setCurrentItem(self.item(OUTPUTS_NODE))
        w.pipe_tree.scrollToBottom()
        self.shot("b2_outputs")
        dlg = w.open_batch_dialog()
        dlg.folder_edit.setText(str(LIGHT))
        dlg.style_combo.setCurrentIndex(dlg.style_combo.findData("quoc_te"))
        dlg.run_btn.click()
        end = time.monotonic() + 60
        while dlg.running and time.monotonic() < end:
            self.settle(50)
        with open(dlg.run_dir / "ket_qua.csv", encoding="utf-8-sig", newline="") as f:
            self.same("B3", "Cột trong ket_qua.csv", names, next(csv.reader(f))[6:])
        c = dlg.summary.counts
        self.same("B3", "ĐẠT / KHÔNG ĐẠT / LỖI", (3, 2, 1), (c[DAT], c[KHONG_DAT], c[LOI]))
        self.shot("b3_ca_thu_muc", dlg)
        dlg.close()

    def edit(self):
        w = self.win
        self.light("tot_den_120")
        old = w.pipeline.step("vet_ban")
        w.pipe_tree.scrollToItem(self.item("vet_ban"))
        w.activate_step("vet_ban")
        w.view.set_roi(replace(w.view.roi, width=120.0))
        w.form.set_value("min_area", 20)
        self.settle(80)
        self.shot("c1_dang_sua")
        self.light("vet_den_080")                           # vẫn đang sửa: ROI đi theo vật
        self.same("C2", "Đổi ảnh vẫn đang sửa", (True, 1), (w.editing is not None, w.last_result.values["count"]))
        w.edit_apply.click()
        now = w.pipeline.step("vet_ban")
        self.near("C3", "ROI đổi về ảnh train: rộng", now.roi.width, 120, 1e-6, "px")
        self.near("C3", "ROI đổi về ảnh train: góc", now.roi.angle_deg, old.roi.angle_deg, 1e-6, "°")
        self.same("C3", "Giá trị cố định của ngưỡng không bị ghi đè", old.tool.threshold, now.tool.threshold)
        self.verdict("C3", KHONG_DAT)
        w.undo()
        self.same("C4", "Hoàn tác", old.tool.get_params(), w.pipeline.step("vet_ban").tool.get_params())

    def run(self) -> bool:
        WORK.mkdir(parents=True, exist_ok=True)
        self.link()
        self.outputs()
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
