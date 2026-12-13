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

import cv2
import numpy as np

from .roi import ROI


@dataclass
class Graphic:
    """Một nét vẽ kết quả dạng vector, tọa độ ảnh (x, y) lẻ được, quy ước tâm pixel là số nguyên.

    Khác `overlay` (ảnh raster đã vẽ sẵn): GUI tự vẽ Graphic lên trên ảnh nên phóng to 20× vẫn nét,
    thấy rõ vị trí subpixel. Giống "graphics" mà mỗi tool VisionPro trả về.

    kind    "polyline" (nối các điểm), "polygon" (polyline khép kín), "cross" (dấu + tại từng điểm),
            "xmark" (dấu × tại từng điểm: Finder dùng cho điểm ngoại lai, buổi 5)
    points  danh sách (x, y)
    color   (R, G, B)
    label   chữ ghi chú cạnh điểm đầu, có thể rỗng
    """
    kind: str
    points: list[tuple[float, float]]
    color: tuple[int, int, int] = (0, 255, 0)
    label: str = ""


@dataclass
class ToolResult:
    tool_name: str
    success: bool = True                       # Tool chạy được hay không (khác pass/fail)
    passed: bool | None = None                 # Kết quả so dung sai; None = chưa gauge
    values: dict[str, Any] = field(default_factory=dict)   # giá trị đo: {"mean": 127.3, ...}
    points: list[tuple[float, float]] = field(default_factory=list)  # tọa độ tìm được (x, y)
    overlay: np.ndarray | None = None          # ảnh BGR vẽ kết quả để debug
    graphics: list[Graphic] = field(default_factory=list)  # nét vẽ vector cho GUI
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


def draw_graphics(image: np.ndarray, graphics: list[Graphic]) -> np.ndarray:
    """Vẽ danh sách Graphic lên ảnh xám, trả về ảnh BGR (dùng làm ToolResult.overlay).

    OpenCV chỉ nhận tọa độ nguyên, nên nhân tọa độ với 2^4 và báo shift=4: vẽ được vị trí lẻ 1/16 px.
    """
    gray = image if image.dtype == np.uint8 else cv2.normalize(
        image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    shift = 4

    def fix(pt):
        return tuple(int(round(c * (1 << shift))) for c in pt)

    for g in graphics:
        bgr = g.color[::-1]
        pts = [fix(p) for p in g.points]
        if g.kind in ("polyline", "polygon") and len(pts) >= 2:
            cv2.polylines(out, [np.array(pts, np.int32)], g.kind == "polygon", bgr, 1, cv2.LINE_AA, shift)
        elif g.kind == "cross":
            r = 3 << shift
            for x, y in pts:
                cv2.line(out, (x - r, y), (x + r, y), bgr, 1, cv2.LINE_AA, shift)
                cv2.line(out, (x, y - r), (x, y + r), bgr, 1, cv2.LINE_AA, shift)
        elif g.kind == "xmark":
            r = 3 << shift
            for x, y in pts:
                cv2.line(out, (x - r, y - r), (x + r, y + r), bgr, 1, cv2.LINE_AA, shift)
                cv2.line(out, (x - r, y + r), (x + r, y - r), bgr, 1, cv2.LINE_AA, shift)
    return out
