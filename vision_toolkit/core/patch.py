"""Cắt vùng ROI ra thành ảnh con đã xoay thẳng, kèm phép đổi ngược về tọa độ ảnh gốc (buổi 24).

Đọc mã và đọc chữ đều làm việc trên "dòng nằm ngang". ROI xoay (hoặc ROI được Fixture xoay theo vật) lo việc làm cho nó nằm ngang; sau đó tool chỉ
cần nghĩ trên ảnh con, vẽ kết quả thì đổi tọa độ ngược lại bằng `to_image`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .roi import ROI, RotatedRectROI
from .transform import Transform2D


@dataclass(frozen=True)
class Patch:
    """gray: ảnh con uint8. T: điểm (cột, hàng) của ảnh con → (x, y) của ảnh gốc."""
    gray: np.ndarray
    T: Transform2D

    def to_image(self, points) -> list[tuple[float, float]]:
        p = np.asarray(points, np.float64)
        x, y = self.T.apply(p[:, 0], p[:, 1])
        return [(float(a), float(b)) for a, b in zip(x, y)]


def straight_patch(image: np.ndarray, roi: ROI | None) -> Patch:
    if isinstance(roi, RotatedRectROI):
        us, vs, _, _ = roi.sample_grid()
        x0, y0 = roi.to_image(us[0], vs[0])
        return Patch(_to_uint8(roi.sample(image)), Transform2D(float(x0), float(y0), roi.angle_deg))
    if roi is None:
        return Patch(_to_uint8(image), Transform2D.identity())
    x, y, _, _ = roi.clipped_bbox(image.shape)
    return Patch(_to_uint8(roi.crop(image)), Transform2D(float(x), float(y)))


def _to_uint8(gray: np.ndarray) -> np.ndarray:
    """uint16 co về 0..255 theo khoảng mức xám đang có trong vùng: camera 12 bit chứa trong uint16 chỉ dùng tới 4095, chia thẳng cho 257 thì gần đen."""
    if gray.dtype == np.uint8:
        return np.ascontiguousarray(gray)
    top = float(gray.max(initial=0))
    if top <= 255:
        return np.ascontiguousarray(np.rint(gray).astype(np.uint8))
    low = float(gray.min())
    return np.ascontiguousarray(np.rint((gray - low) * (255.0 / max(top - low, 1.0))).astype(np.uint8))
