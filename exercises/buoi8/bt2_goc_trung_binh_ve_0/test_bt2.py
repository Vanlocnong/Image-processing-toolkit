"""Xanh khi góc trung bình và độ lệch chuẩn đúng cả khi các lần đo nằm hai bên ±180°."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from goc_trung_binh import do_lech_chuan_goc, goc_trung_binh   # noqa: E402


def test_binh_thuong():
    assert goc_trung_binh([10.0, 12.0, 11.0]) == pytest.approx(11.0, abs=1e-6)


def test_quanh_180():
    g = goc_trung_binh([179.0, -179.0, 178.0, -178.0])
    assert abs((g - 180 + 180) % 360 - 180) == pytest.approx(0, abs=1e-6)       # 180 hay −180 đều đúng


def test_quanh_0_viet_kieu_360():
    assert goc_trung_binh([359.0, 1.0, 0.5, 359.5]) == pytest.approx(0.0, abs=1e-6)


def test_do_lech_chuan_quanh_180():
    assert do_lech_chuan_goc([179.5, -179.5, 179.5, -179.5]) == pytest.approx(0.5, abs=1e-3)
