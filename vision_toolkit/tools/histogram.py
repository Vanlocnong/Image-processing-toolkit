"""HistogramTool — thống kê mức xám trong ROI (tương đương Cognex Histogram Tool).

Đây là Tool đầu tiên, viết sớm để kiểm chứng interface Tool/ROI.
"""
from __future__ import annotations

import numpy as np

from ..core.params import Param
from ..core.roi import ROI
from ..core.terminals import NUMBER, Terminal
from ..core.tool import Tool, ToolResult


class HistogramTool(Tool):
    name = "Histogram"
    OUTPUTS = (Terminal("mean", NUMBER, tip="Mức xám trung bình"), Terminal("std", NUMBER, tip="Độ lệch chuẩn"),
               Terminal("min", NUMBER, tip="Mức xám nhỏ nhất"), Terminal("max", NUMBER, tip="Mức xám lớn nhất"))
    PARAMS = (Param("bins", "int", 256, label="Số bin", minimum=2, maximum=65536),)

    def _process(self, image: np.ndarray, roi: ROI | None) -> ToolResult:
        px = roi.pixels(image) if roi is not None else image.ravel()
        if px.size == 0:
            raise ValueError("ROI không chứa pixel nào")
        max_val = 255 if image.dtype == np.uint8 else 65535
        hist, _ = np.histogram(px, bins=self.bins, range=(0, max_val + 1))
        values = {
            "mean": float(px.mean()),
            "std": float(px.std()),
            "min": int(px.min()),
            "max": int(px.max()),
            "median": float(np.median(px)),
            "count": int(px.size),
            "histogram": hist,
        }
        return ToolResult(self.name, values=values)
