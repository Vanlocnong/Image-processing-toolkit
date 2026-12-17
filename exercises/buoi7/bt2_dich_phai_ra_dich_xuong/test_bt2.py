"""Xanh khi dinh_subpixel() trả đúng (du, dv) trên mặt bậc hai biết trước đỉnh."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from dinh_subpixel import dinh_subpixel   # noqa: E402


def mat_bac_hai(du, dv, xien=0.0):
    ys, xs = np.mgrid[0:5, 0:5].astype(np.float64)        # hàng = y, cột = x
    x, y = xs - 2 - du, ys - 2 - dv
    return 1 - (0.08 * x * x + xien * x * y + 0.05 * y * y)


@pytest.mark.parametrize("du, dv", [(0.3, 0.0), (0.0, -0.4), (0.25, 0.1), (-0.45, 0.35)])
def test_dinh_khong_xien(du, dv):
    assert dinh_subpixel(mat_bac_hai(du, dv), 2, 2) == pytest.approx((du, dv), abs=1e-9)


@pytest.mark.parametrize("du, dv", [(0.3, -0.2), (-0.1, 0.4)])
def test_dinh_xien(du, dv):
    assert dinh_subpixel(mat_bac_hai(du, dv, xien=0.05), 2, 2) == pytest.approx((du, dv), abs=1e-9)
