"""ROI (Region of Interest) — vùng ảnh mà một Tool sẽ xử lý.

Ngày 1 có 2 loại: RectROI (chữ nhật thẳng trục) và CircleROI.
Các loại khác trong concept (rotated-rect, annulus, polygon) sẽ thêm ở Giai đoạn 3.

Quy ước tọa độ: x = cột, y = hàng, gốc (0, 0) ở góc trên-trái ảnh,
đơn vị pixel. Giống OpenCV.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class ROI(ABC):
    """Lớp cơ sở cho mọi ROI."""

    @abstractmethod
    def bounding_box(self) -> tuple[int, int, int, int]:
        """Trả về (x, y, w, h) nguyên, bao trọn ROI."""

    @abstractmethod
    def mask(self, shape: tuple[int, int]) -> np.ndarray:
        """Mask bool cùng kích thước ảnh: True = pixel nằm trong ROI."""

    def clipped_bbox(self, shape: tuple[int, int]) -> tuple[int, int, int, int]:
        """bounding_box đã cắt theo biên ảnh (h, w)."""
        x, y, w, h = self.bounding_box()
        H, W = shape[:2]
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, W), min(y + h, H)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"ROI {self} nằm ngoài ảnh kích thước {W}x{H}")
        return x0, y0, x1 - x0, y1 - y0

    def crop(self, image: np.ndarray) -> np.ndarray:
        """Cắt ảnh theo bounding box (đã clip). Trả về view, không copy."""
        x, y, w, h = self.clipped_bbox(image.shape)
        return image[y:y + h, x:x + w]

    def pixels(self, image: np.ndarray) -> np.ndarray:
        """Mảng 1D các giá trị pixel nằm trong ROI."""
        return image[self.mask(image.shape)]


@dataclass(frozen=True)
class RectROI(ROI):
    x: float
    y: float
    width: float
    height: float

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width/height phải > 0")

    def bounding_box(self):
        x0, y0 = int(np.floor(self.x)), int(np.floor(self.y))
        x1 = int(np.ceil(self.x + self.width))
        y1 = int(np.ceil(self.y + self.height))
        return x0, y0, x1 - x0, y1 - y0

    def mask(self, shape):
        m = np.zeros(shape[:2], dtype=bool)
        x, y, w, h = self.clipped_bbox(shape)
        m[y:y + h, x:x + w] = True
        return m

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.width / 2, self.y + self.height / 2


@dataclass(frozen=True)
class CircleROI(ROI):
    cx: float
    cy: float
    radius: float

    def __post_init__(self):
        if self.radius <= 0:
            raise ValueError("radius phải > 0")

    def bounding_box(self):
        x0 = int(np.floor(self.cx - self.radius))
        y0 = int(np.floor(self.cy - self.radius))
        x1 = int(np.ceil(self.cx + self.radius)) + 1
        y1 = int(np.ceil(self.cy + self.radius)) + 1
        return x0, y0, x1 - x0, y1 - y0

    def mask(self, shape):
        H, W = shape[:2]
        yy, xx = np.ogrid[:H, :W]
        return (xx - self.cx) ** 2 + (yy - self.cy) ** 2 <= self.radius ** 2
