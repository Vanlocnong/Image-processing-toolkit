"""Bài tập buổi 5 — bt1. File này CỐ Ý CÓ LỖI. Code đúng nằm ở vision_toolkit/tools/circle_line_fit.py.

Một bạn viết hàm báo góc đường thẳng cho LineFinder bản riêng: fit TLS qua các điểm caliper,
rồi "cho hướng đường cùng chiều trục v của ROI để dễ đọc".
"""
import numpy as np

from vision_toolkit.core import RotatedRectROI
from vision_toolkit.tools.circle_line_fit import fit_line_tls


def goc_duong(points, roi: RotatedRectROI) -> float:
    """Góc (độ) của đường fit qua `points`, đo từ trục +x, dương = thuận kim đồng hồ trên màn hình."""
    # LỜI GIẢI: đường thẳng không có chiều ⇒ không lấy chiều theo trục v của ROI (đổi khi ROI quay 180°),
    # mà đưa góc về một cách viết duy nhất trong (−90°, 90°] như LineFinderTool.
    d = fit_line_tls(points).direction
    a = float(np.degrees(np.arctan2(d[1], d[0])))
    a = (a + 90.0) % 180.0 - 90.0
    return 90.0 if a == -90.0 else a
