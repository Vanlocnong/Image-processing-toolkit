"""Xanh khi RANSAC tròn giữ đúng 21/24 điểm với inlier_tol = 0.5 px, và kết quả không phụ thuộc seed."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ransac_tron import sai_so_tron, tim_tron_ransac               # noqa: E402
from vision_toolkit.tools.circle_line_fit import CircleFit         # noqa: E402


def diem_co_loi(seed=7):
    t = np.deg2rad((np.arange(24) + 0.5) * 15)
    r = 70.5 + np.random.default_rng(seed).normal(0, 0.03, 24)
    r[[3, 12]] -= 6.0           # bụi: cạnh sớm 6 px
    r[20] += 8.0                # ba-via: cạnh muộn 8 px
    return np.column_stack([160.25 + r * np.cos(t), 120.75 + r * np.sin(t)])


def test_sai_so_tinh_bang_px():
    m = CircleFit(0.0, 0.0, 70.5, np.empty(0), 0.0)
    assert np.abs(sai_so_tron(m, [(71.0, 0.0), (0.0, -70.0)])) == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_giu_dung_21_diem_moi_seed(seed):
    m, mask = tim_tron_ransac(diem_co_loi(), inlier_tol=0.5, seed=seed)
    assert set(np.flatnonzero(~mask)) == {3, 12, 20}
    assert (m.cx, m.cy, m.r) == pytest.approx((160.25, 120.75, 70.5), abs=0.05)
