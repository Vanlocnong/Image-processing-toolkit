"""Xanh khi xoay_mau() xoay đúng chiều: 90° thuận kim đồng hồ = np.rot90(k=−1); một điểm sáng đi đúng chỗ."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from xoay_mau import xoay_mau   # noqa: E402


def test_90_do_thuan_kim_dong_ho():
    m = np.arange(49, dtype=np.float64).reshape(7, 7)
    assert np.abs(xoay_mau(m, 90) - np.rot90(m, k=-1)).max() < 1e-9


def test_diem_sang_o_ben_phai_xuong_duoi():
    """Điểm ở bên PHẢI tâm, xoay 90° thuận kim đồng hồ (y hướng xuống) phải xuống DƯỚI tâm."""
    m = np.zeros((9, 9))
    m[4, 7] = 255                                  # hàng 4 (= tâm), cột 7: bên phải tâm 3 px
    r = xoay_mau(m, 90)
    v, u = np.unravel_index(np.argmax(r), r.shape)
    assert (u, v) == (4, 7)                        # cột 4 (= tâm), hàng 7: dưới tâm 3 px


@pytest.mark.parametrize("goc", [0, 17.5, -40])
def test_xoay_roi_xoay_nguoc_ve_gan_nhu_cu(goc):
    m = np.random.default_rng(0).uniform(0, 255, (21, 21))
    m = (m + np.roll(m, 1, 0) + np.roll(m, 1, 1)) / 3
    back = xoay_mau(xoay_mau(m, goc), -goc)
    assert np.abs(back - m)[7:14, 7:14].mean() < 25
