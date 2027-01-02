"""Chạy một Pipeline trên cả loạt ảnh (buổi 15).

    nguồn ảnh ──Frame──▶ Pipeline.run ──BatchItem──▶ ghi file (io/result_logger.py), bảng trong viewer, màn hình lệnh

Module này không biết ảnh từ đâu tới và kết quả đi đâu: chỉ nhận một thứ lặp ra Frame (io/image_source.py) và gọi
`on_item` cho từng ảnh. Nhờ vậy dòng lệnh, viewer và test dùng chung đúng một vòng lặp.

Hai loại lỗi, xử lý ngược nhau:
    lỗi của MỘT ẢNH (file hỏng, không thấy dấu định vị)  ⇒ ghi thành dòng LỖI rồi đi tiếp
    lỗi khi GHI KẾT QUẢ (đầy ổ đĩa, mất quyền ghi)       ⇒ dừng ngay: chạy tiếp mà không lưu được là mất dữ liệu im lặng
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .fixture import FixtureError
from .pipeline import DAT, KHONG_DAT, LOI, Pipeline, PipelineResult


@dataclass
class BatchItem:
    """Kết quả của một ảnh trong lô. result = None khi không có gì để đo (không đọc được ảnh)."""
    index: int                              # 1, 2, 3... theo thứ tự chạy
    name: str
    path: Path | None = None
    result: PipelineResult | None = None
    error: str = ""
    elapsed_ms: float = 0.0                 # chỉ tính Pipeline, không tính đọc / ghi file

    @property
    def verdict(self) -> str:
        return LOI if self.result is None else self.result.verdict

    @property
    def reasons(self) -> list[str]:
        """Nguyên nhân GỐC khiến ảnh không ĐẠT: "bước: lý do". Không kể hậu quả dây chuyền: bước bị BỎ QUA, và
        Fixture lỗi vì bước nguồn của nó đã hỏng (đã có tên trong danh sách). Đủ mọi bước thì xem chi_tiet.csv."""
        if self.result is None:
            return [self.error]
        bad = {n: s for n, s in self.result.steps.items() if s.status != "OK"}
        root = [s for s in bad.values()
                if not s.skipped and not (s.kind == "fixture" and any(src in bad for src in s.sources))]
        return [f"{s.name}: {s.result.message or s.status}" for s in root]


@dataclass
class BatchSummary:
    total: int | None = None                # số ảnh dự định chạy
    counts: dict[str, int] = field(default_factory=lambda: {DAT: 0, KHONG_DAT: 0, LOI: 0})
    elapsed_s: float = 0.0
    stopped: bool = False                   # người dùng bấm dừng: số liệu chỉ là một phần của lô

    @property
    def done(self) -> int:
        return sum(self.counts.values())

    def text(self) -> str:
        s = f"{self.done} ảnh: " + ", ".join(f"{n} {k}" for k, n in self.counts.items()) + f"  ({self.elapsed_s:.1f} s)"
        return s + (f"  ·  ĐÃ DỪNG giữa chừng, lô có {self.total} ảnh" if self.stopped else "")


def run_batch(pipeline: Pipeline, source, on_item: Callable[[BatchItem, np.ndarray | None], None] | None = None,
              should_stop: Callable[[], bool] | None = None) -> BatchSummary:
    """Chạy lần lượt mọi ảnh của `source`. on_item(item, image) được gọi ngay sau từng ảnh.

    Không giữ lại kết quả các ảnh trước (chỉ đếm): lô 10 000 ảnh tốn RAM như lô 10 ảnh.
    """
    if not pipeline.steps:
        raise ValueError("Pipeline chưa có bước nào: mọi ảnh sẽ thành ĐẠT mà không đo gì")
    pipeline.check_wired()
    if not pipeline.trained:                # báo một lần ở đây thay vì mọi ảnh đều LỖI cùng một lý do
        raise FixtureError("Pipeline chưa train: mở ảnh train, bấm Train lại, rồi lưu job")
    summary = BatchSummary(total=source.total)
    t0 = time.perf_counter()
    for i, frame in enumerate(source, start=1):
        if should_stop is not None and should_stop():
            summary.stopped = True
            break
        item = BatchItem(i, frame.name, frame.path, error=frame.error)
        if frame.image is not None:
            t = time.perf_counter()
            try:
                item.result = pipeline.run(frame.image, from_raw=getattr(frame, "from_raw", False))
            except Exception as exc:        # Tool đã tự bắt lỗi của nó; tới đây là lỗi lập trình, vẫn không được mất lô
                item.error = f"{type(exc).__name__}: {exc}"
            item.elapsed_ms = (time.perf_counter() - t) * 1000
        summary.counts[item.verdict] += 1
        if on_item is not None:
            on_item(item, frame.image)
        summary.elapsed_s = time.perf_counter() - t0
    return summary
