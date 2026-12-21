"""Xanh khi tinh_T đưa mọi điểm trên vật từ ảnh train tới đúng chỗ ở ảnh mới, với mọi tư thế."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixture_mini import tinh_T            # noqa: E402
from vision_toolkit.core import Transform2D   # noqa: E402

rng = np.random.default_rng(111)
CASES = [(Transform2D(*rng.uniform(20, 600, 2), rng.uniform(-180, 180)),
          Transform2D(*rng.uniform(20, 600, 2), rng.uniform(-180, 180))) for _ in range(6)]


@pytest.mark.parametrize("pose_train,pose_now", CASES)
@pytest.mark.parametrize("uv", [(0, 0), (170, 15), (-50, 130)])
def test_diem_tren_vat_di_theo_vat(pose_train, pose_now, uv):
    p_train = pose_train.apply(*uv)
    p_now = pose_now.apply(*uv)
    assert tinh_T(pose_train, pose_now).apply(*p_train) == pytest.approx(p_now, abs=1e-9)


def test_anh_train_cho_T_bang_I():
    p = Transform2D(190, 170, 12)
    T = tinh_T(p, p)
    assert (T.tx, T.ty, T.angle_deg) == pytest.approx((0, 0, 0), abs=1e-9)
