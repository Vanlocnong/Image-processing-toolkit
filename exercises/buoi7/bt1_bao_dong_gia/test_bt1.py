"""Xanh khi diem_khop() là NCC đúng nghĩa: bất biến a·I + b và phân biệt được vùng không liên quan."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from diem_khop import diem_khop                          # noqa: E402
from vision_toolkit.io.image_source import load_gray     # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CAM = load_gray(ROOT / "samples" / "public" / "camera.png").astype(np.float64)
MAU = CAM[300:360, 260:320]                              # chân máy ảnh


def test_giong_het_la_1():
    assert diem_khop(MAU, MAU) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("a, b", [(1, 60), (0.5, 0), (0.6, 80), (1.3, -30)])
def test_bat_bien_do_sang(a, b):
    assert diem_khop(a * MAU + b, MAU) == pytest.approx(1.0, abs=1e-9)


def test_vung_co_khong_lien_quan_diem_thap():
    co = CAM[420:480, 420:480]                           # bãi cỏ, không có chân máy
    assert diem_khop(co, MAU) < 0.5


def test_vung_phang_diem_0():
    assert diem_khop(np.full((60, 60), 128.0), MAU) == 0.0
