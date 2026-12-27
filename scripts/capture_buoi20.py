"""Chạy các bước review buổi 20 (cây tool) trên viewer thật, kiểm tra từng bước và chụp cửa sổ.

    python scripts/capture_buoi20.py [thư_mục_ra]        # mặc định: output/review_buoi20/anh

Không sửa file nào của dự án. Cửa sổ tự mở rồi tự đóng, đừng bấm vào nó. Mã thoát 0 nếu mọi bước đúng mong đợi.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from capture_buoi19 import Review as Base  # noqa: E402
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI  # noqa: E402
from vision_toolkit.gui.job_tree import NODE, TERM  # noqa: E402

JOBS = ROOT / "vision_toolkit" / "jobs"
PLATE = ROOT / "samples" / "plate"


class Review(Base):
    def pick(self, key: str, name: str | None = None):
        t = self.win.pipe_tree
        it = next(i for i in t._all_items() if i.data(0, NODE).key == key
                  and (i.data(0, TERM).name if i.data(0, TERM) else None) == name)
        t.setCurrentItem(it)
        self.settle(100)
        return {k.dst for k in t.highlighted()}

    def status(self, key: str) -> str:
        return self.win.pipeline_result.steps[key].status

    def run(self) -> bool:
        w = self.win
        w.open_job_file(JOBS / "buoi12_do_luong.json")
        self.verdict("1", DAT)
        self.same("1", "Dây sai kiểu", 0, sum(not k.ok for k in w.pipe_tree.graph.links))
        self.shot("b1_cay_tool")
        self.same("2", "Dây ra từ lo_trai ▸ r", {"g_r_trai"}, self.pick("lo_trai", "r"))
        self.same("2", "Dây ra từ lo_trai ▸ Tâm", {"fx_2lo", "g_kc_2lo", "g_lo_trai_canh"}, self.pick("lo_trai", "pose"))
        self.pick("lo_trai")
        self.shot("b2_chon_lo_trai")
        w.open_image(PLATE / "loi_ranh_27.png")
        self.verdict("3", KHONG_DAT)
        self.pick("g_rong_ranh")
        self.same("3", "g_rong_ranh", KHONG_DAT, self.status("g_rong_ranh"))
        self.shot("b3_khong_dat")
        w.open_image(PLATE / "loi_mat_dau_F.png")
        self.verdict("4", LOI)
        self.same("4", "lo_trai", "BỎ QUA", self.status("lo_trai"))
        w.tree_wired.setChecked(True)
        self.pick("fx_mau")
        self.shot("b4_loi_day_chuyen")
        w.open_job_file(JOBS / "buoi19_do_mm_ca_thu_muc.json")
        w.open_image(ROOT / "samples" / "calib" / "vat" / "vat_giua.png")
        self.verdict("5", DAT)
        self.same("5", "Số Gauge nối vào Hiệu chuẩn", 6, len(self.pick("@calib")))
        self.shot("b5_hieu_chuan")
        w.close()
        return all(r["dung"] for r in self.rows)


def main(argv: list[str]) -> int:
    out = Path(argv[0]).resolve() if argv else ROOT / "output" / "review_buoi20" / "anh"
    out.mkdir(parents=True, exist_ok=True)
    review = Review(out)
    ok = review.run()
    print(f"{sum(r['dung'] for r in review.rows)}/{len(review.rows)} kiểm tra đúng. Ảnh nằm trong {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
