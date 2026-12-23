"""Chạy một Pipeline trên cả thư mục ảnh từ dòng lệnh, ghi CSV (buổi 15). Không cần viewer, không cần PySide6.

    python -m vision_toolkit.run_folder <job.json> <thư mục ảnh> [--out THƯ_MỤC] [--excel-vn] [--overlay khong_dat|tat_ca|khong]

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
from .io.pipeline_file import load_pipeline
from .io.result_logger import OVERLAYS, ResultLogger, new_run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vision_toolkit.run_folder",
                                 description="Chạy Pipeline trên cả thư mục ảnh, ghi CSV")
    ap.add_argument("job", help="file Pipeline .json")
    ap.add_argument("folder", help="thư mục ảnh (không vào thư mục con)")
    ap.add_argument("--out", type=Path, default=None, help="nơi tạo thư mục kết quả (mặc định output/ket_qua)")
    ap.add_argument("--excel-vn", action="store_true", help="CSV cho Excel trên Windows đặt vùng Việt Nam (; và 24,012)")
    ap.add_argument("--overlay", choices=list(OVERLAYS), default="khong_dat", help="lưu ảnh có vẽ kết quả")
    a = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):              # console Windows đời cũ (cp1252) không in được "ĐẠT"
        if hasattr(s, "reconfigure"):
            s.reconfigure(errors="replace")

    def show(item, image):
        log.add(item, image)
        print(f"{item.index:4d}  {item.name:32s} {item.verdict:10s} {'; '.join(item.reasons)}")

    try:
        pipe, _ = load_pipeline(a.job)
        source = FolderSource(a.folder)
        if not pipe.trained:                        # trước khi tạo thư mục kết quả, để không để lại thư mục rỗng
            raise FixtureError("Pipeline chưa train: mở trong viewer, bấm Train lại, rồi lưu")
        out = new_run_dir(a.out or app_paths.results_dir(), pipe.name)
        with ResultLogger(out, pipe, "viet_nam" if a.excel_vn else "quoc_te", a.overlay, source.description) as log:
            summary = run_batch(pipe, source, show)
    except (OSError, ValueError, TypeError, KeyError, FixtureError) as exc:
        print(f"Không chạy được: {exc}", file=sys.stderr)
        return 2
    print(f"\n{summary.text()}\nKết quả: {out}")
    return 0 if summary.counts[DAT] == summary.done else 1


if __name__ == "__main__":
    sys.exit(main())
