"""Chạy một Pipeline trên cả thư mục ảnh từ dòng lệnh, ghi CSV (buổi 15). Không cần viewer, không cần PySide6.

    python -m vision_toolkit.run_folder <job.json> [thư mục ảnh] [--out THƯ_MỤC] [--csv quoc_te|viet_nam] [--overlay khong_dat|tat_ca|khong]

Thứ tự ưu tiên (buổi 19): gõ trên dòng lệnh > ghi trong job > mặc định. Job đã lưu thư mục ảnh thì chỉ cần tên file job.

Mã thoát (cho file .bat / lịch chạy tự động):  0 = mọi ảnh ĐẠT · 1 = có ảnh KHÔNG ĐẠT hoặc LỖI · 2 = không chạy được
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core.batch import run_batch
from .core.fixture import FixtureError
from .core.pipeline import DAT
from .gui import app_paths
from .io.image_source import FolderSource
from .io.job_config import RunConfig, load_job
from .io.result_logger import CSV_STYLES, OVERLAYS, ResultLogger, new_run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vision_toolkit.run_folder",
                                 description="Chạy Pipeline trên cả thư mục ảnh, ghi CSV")
    ap.add_argument("job", help="file Pipeline .json")
    ap.add_argument("folder", nargs="?", help="thư mục ảnh, không vào thư mục con (mặc định: thư mục ghi trong job)")
    ap.add_argument("--out", type=Path, default=None, help="nơi tạo thư mục kết quả (mặc định output/ket_qua)")
    ap.add_argument("--csv", choices=list(CSV_STYLES), help="kiểu CSV (mặc định: theo job, job không ghi thì quoc_te)")
    ap.add_argument("--excel-vn", dest="csv", action="store_const", const="viet_nam", help="viết tắt của --csv viet_nam")
    ap.add_argument("--overlay", choices=list(OVERLAYS), help="lưu ảnh có vẽ kết quả (mặc định: theo job, không ghi thì khong_dat)")
    a = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):              # console Windows đời cũ (cp1252) không in được "ĐẠT"
        if hasattr(s, "reconfigure"):
            s.reconfigure(errors="replace")

    def show(item, image):
        log.add(item, image)
        print(f"{item.index:4d}  {item.name:32s} {item.verdict:10s} {'; '.join(item.reasons)}")

    try:
        job = load_job(a.job)
        pipe = job.pipeline
        folder = a.folder or app_paths.resolve_image(job.run.image_folder)
        if folder is None:
            raise ValueError("Job chưa ghi thư mục ảnh: gõ thêm thư mục ảnh sau tên file job, hoặc lưu thư mục vào job trong viewer")
        source = FolderSource(folder)
        run = RunConfig(app_paths.image_ref(Path(folder).absolute()), a.csv or job.run.csv_style or "quoc_te",
                        a.overlay or job.run.overlays or "khong_dat")
        pipe.check_wired()
        if not pipe.trained:                        # trước khi tạo thư mục kết quả, để không để lại thư mục rỗng
            raise FixtureError("Pipeline chưa train: mở trong viewer, bấm Train lại, rồi lưu")
        out = new_run_dir(a.out or app_paths.results_dir(), pipe.name)
        with ResultLogger(out, pipe, run.csv_style, run.overlays, source.description, run.to_dict()) as log:
            print(f"Thư mục ảnh: {source.description}  ({source.total} ảnh)")
            summary = run_batch(pipe, source, show)
    except (OSError, ValueError, TypeError, KeyError, FixtureError) as exc:
        print(f"Không chạy được: {exc}", file=sys.stderr)
        return 2
    print(f"\n{summary.text()}\nKết quả: {out}")
    return 0 if summary.counts[DAT] == summary.done else 1


if __name__ == "__main__":
    sys.exit(main())
