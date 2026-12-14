"""Xanh khi dien_tich_mem() đo đĩa đúng ở mọi kích thước.

Dung sai quy về biên: |A đo − πr²| < 0.03 px × chu vi 2πr, tức biên trung bình lệch dưới 0.03 px.
(Diện tích sai do biên thì tỉ lệ với chu vi; sai do lõi vật thì tỉ lệ với diện tích, nên vật to lộ rõ.)"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # thư mục dự án: để import tests.synthetic
from dien_tich_mem import dien_tich_mem          # noqa: E402
from tests.synthetic import make_blobs            # noqa: E402


@pytest.mark.parametrize("r", [10.3, 25.7, 45.2])
def test_dia_moi_kich_thuoc(r):
    img = make_blobs([{"kind": "disc", "cx": 100.4, "cy": 100.7, "r": r}], width=200, height=200, seed=3)
    A = math.pi * r * r
    assert dien_tich_mem(img, 120, 160) == pytest.approx(A, abs=0.03 * 2 * math.pi * r)


def test_khong_nhieu_thi_van_dung():
    r = 30.2
    img = make_blobs([{"kind": "disc", "cx": 100.4, "cy": 100.7, "r": r}], width=200, height=200, noise=0)
    assert dien_tich_mem(img, 120, 160) == pytest.approx(math.pi * r * r, rel=1e-3)
