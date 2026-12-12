"""Xanh khi keo_tay_nam đúng ở mọi góc xoay."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from keo_roi import keo_tay_nam                                # noqa: E402
from vision_toolkit.gui.roi_edit import ROTATED, RoiShape      # noqa: E402


@pytest.mark.parametrize("angle", [0, 30, 90, -135])
@pytest.mark.parametrize("handle", [(1, 0), (0, -1), (1, 1)])
def test_keo_dung_moi_goc(angle, handle):
    s = RoiShape(ROTATED, 100, 80, 60, 20, angle)
    su, sv = handle
    grab = s.to_image(su * 30, sv * 10)                       # bấm đúng tay nắm
    target = s.to_image(su * 45, sv * 14)                     # kéo ra thêm 15 px theo u, 4 px theo v
    fixed = s.to_image(-su * 30, -sv * 10)                    # điểm đối diện, phải đứng yên
    new = keo_tay_nam(s, handle, grab, target)
    assert new.width == pytest.approx(75 if su else 60)
    assert new.height == pytest.approx(24 if sv else 20)
    assert new.to_image(-su * new.width / 2, -sv * new.height / 2) == pytest.approx(fixed)
