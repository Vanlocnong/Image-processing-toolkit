"""Tool — đơn vị xử lý độc lập (giống tư duy Cognex).

Mỗi Tool nhận: ảnh xám + ROI (tùy chọn) + tham số (truyền vào __init__),
và trả về ToolResult có cấu trúc: giá trị đo, pass/fail, tọa độ, overlay debug.

Cách viết Tool mới:
    class MyTool(Tool):
        name = "MyTool"
        def _process(self, image, roi) -> ToolResult: ...
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .roi import ROI


@dataclass
class ToolResult:
    tool_name: str
    success: bool = True                       # Tool chạy được hay không (khác pass/fail)
    passed: bool | None = None                 # Kết quả so dung sai; None = chưa gauge
    values: dict[str, Any] = field(default_factory=dict)   # giá trị đo: {"mean": 127.3, ...}
    points: list[tuple[float, float]] = field(default_factory=list)  # tọa độ tìm được (x, y)
    overlay: np.ndarray | None = None          # ảnh BGR vẽ kết quả để debug
    message: str = ""
    elapsed_ms: float = 0.0

    def __getitem__(self, key: str) -> Any:
        return self.values[key]


class Tool(ABC):
    name: str = "Tool"

    def run(self, image: np.ndarray, roi: ROI | None = None) -> ToolResult:
        """Điểm vào chung: kiểm tra input, đo thời gian, bắt lỗi."""
        t0 = time.perf_counter()
        try:
            image = self.validate_image(image)
            result = self._process(image, roi)
        except Exception as exc:  # lỗi của tool không làm sập cả pipeline
            result = ToolResult(self.name, success=False, message=f"{type(exc).__name__}: {exc}")
        result.elapsed_ms = (time.perf_counter() - t0) * 1000
        return result

    @staticmethod
    def validate_image(image: np.ndarray) -> np.ndarray:
        """Chỉ nhận ảnh xám 2D (uint8 hoặc uint16)."""
        if not isinstance(image, np.ndarray):
            raise TypeError("image phải là numpy.ndarray")
        if image.ndim != 2:
            raise ValueError(f"Cần ảnh xám 2D, nhận được shape {image.shape}")
        if image.dtype not in (np.uint8, np.uint16):
            raise TypeError(f"Chỉ hỗ trợ uint8/uint16, nhận được {image.dtype}")
        return image

    @abstractmethod
    def _process(self, image: np.ndarray, roi: ROI | None) -> ToolResult:
        """Thuật toán chính của Tool."""
