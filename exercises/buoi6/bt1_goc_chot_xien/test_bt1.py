"""Xanh khi goc_truc_chinh() cho đúng góc trục DÀI của elip ở mọi hướng."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from goc_blob import goc_truc_chinh   # noqa: E402


def mom_elip(a, b, goc_deg):
    """Mômen chuẩn hóa của elip đặc bán trục a (dọc góc), b: xoay ma trận diag(a²/4, b²/4)."""
    t = math.radians(goc_deg)
    c, s = math.cos(t), math.sin(t)
    l1, l2 = a * a / 4, b * b / 4
    return l1 * c * c + l2 * s * s, l1 * s * s + l2 * c * c, (l1 - l2) * c * s


@pytest.mark.parametrize("goc", [0, 10, 25, 44, 46, 60, 89, 90, -10, -60, -89])
def test_goc_truc_dai(goc):
    g = goc_truc_chinh(*mom_elip(38, 13, goc))
    assert -90 < g <= 90
    assert g == pytest.approx(goc if goc != -90 else 90, abs=1e-6)
