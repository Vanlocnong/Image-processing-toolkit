"""Xanh khi goc_duong() báo cùng một góc cho cùng một cạnh, dù ROI vẽ theo chiều nào."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from goc_duong import goc_duong                     # noqa: E402
from vision_toolkit.core import RotatedRectROI      # noqa: E402


def diem_tren_duong(goc_deg, n=10):
    t = np.linspace(-90, 90, n)
    a = np.deg2rad(goc_deg)
    return np.column_stack([160 + t * np.cos(a), 120 + t * np.sin(a)])


@pytest.mark.parametrize("goc_roi", [-5, 175, -185, 355])
def test_goc_khong_phu_thuoc_chieu_ve_roi(goc_roi):
    pts = diem_tren_duong(85)
    assert goc_duong(pts, RotatedRectROI(160, 120, 60, 200, goc_roi)) == pytest.approx(85, abs=1e-6)


@pytest.mark.parametrize("goc", [0, 30, -45, 60])
def test_goc_nam_trong_khoang_chuan(goc):
    """Cùng quy ước với LineFinderTool: góc đường thẳng nằm trong (−90°, 90°]."""
    pts = diem_tren_duong(goc)
    for goc_roi in (goc - 90, goc + 90):
        g = goc_duong(pts, RotatedRectROI(160, 120, 60, 200, goc_roi))
        assert -90 < g <= 90 and g == pytest.approx(goc, abs=1e-6)
