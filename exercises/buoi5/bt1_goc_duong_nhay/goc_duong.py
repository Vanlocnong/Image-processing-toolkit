"""Bài tập buổi 5 — bt1. File này CỐ Ý CÓ LỖI. Code đúng nằm ở vision_toolkit/tools/circle_line_fit.py.

Một bạn viết hàm báo góc đường thẳng cho LineFinder bản riêng: fit TLS qua các điểm caliper,
rồi "cho hướng đường cùng chiều trục v của ROI để dễ đọc".
"""
import numpy as np

from vision_toolkit.core import RotatedRectROI
from vision_toolkit.tools.circle_line_fit import fit_line_tls


def goc_duong(points, roi: RotatedRectROI) -> float:
    """Góc (độ) của đường fit qua `points`, đo từ trục +x, dương = thuận kim đồng hồ trên màn hình."""
    d = fit_line_tls(points).direction
    _, v = roi.axes
    if np.dot(d, v) < 0:          # cho hướng đường cùng chiều trục v của ROI
        d = -d
    return float(np.degrees(np.arctan2(d[1], d[0])))
