"""Xanh khi: thiếu dấu định vị ⇒ luôn ok = False, không đo (roi None), dù ảnh trước đó tốt; ảnh tốt vẫn đo đúng."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from chung import anh, tao_do_ranh   # noqa: E402
from do_ranh_mini import DoRanh      # noqa: E402


@pytest.fixture
def d():
    return tao_do_ranh(DoRanh)


def test_anh_tot_do_dung(d):
    kq = d.chay(anh("tot_xoay_12"))
    assert kq["ok"] and kq["width"] == pytest.approx(24.0, abs=0.1)


@pytest.mark.parametrize("ten", ["thieu_dau_F_cung_tu_the", "thieu_dau_F_xoay_30"])
def test_thieu_dau_ngay_anh_dau_tien(d, ten):
    kq = d.chay(anh(ten))
    assert kq["ok"] is False and kq["width"] is None and kq["roi"] is None
    assert kq["ly_do"]                      # phải nói vì sao


@pytest.mark.parametrize("ten", ["thieu_dau_F_cung_tu_the", "thieu_dau_F_xoay_30"])
def test_thieu_dau_sau_mot_anh_tot(d, ten):
    assert d.chay(anh("tot_xoay_12"))["ok"]
    kq = d.chay(anh(ten))
    assert kq["ok"] is False and kq["width"] is None and kq["roi"] is None


def test_anh_tot_sau_anh_loi_van_dung(d):
    d.chay(anh("thieu_dau_F_xoay_30"))
    kq = d.chay(anh("tot_xoay_12"))
    assert kq["ok"] and kq["width"] == pytest.approx(24.0, abs=0.1)
