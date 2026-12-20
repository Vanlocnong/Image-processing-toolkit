"""Xanh khi nghich_dao(T) đúng với mọi góc, không chỉ góc 0."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from bien_doi import ap_dung, nghich_dao   # noqa: E402


@pytest.mark.parametrize("T", [(30, -12, 0), (30, -12, 5), (-7.5, 40, 90), (12, 3, -135)])
@pytest.mark.parametrize("p", [(0, 0), (200, 150), (-35.5, 12.25)])
def test_nguoc_roi_xuoi_ve_cho_cu(T, p):
    q = ap_dung(nghich_dao(T), *ap_dung(T, *p))
    assert q == pytest.approx(p, abs=1e-9)
    q = ap_dung(T, *ap_dung(nghich_dao(T), *p))      # cả chiều kia
    assert q == pytest.approx(p, abs=1e-9)
