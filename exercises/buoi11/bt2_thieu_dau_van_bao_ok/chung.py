"""Phần chung của bài 2 (KHÔNG có lỗi): dựng DoRanh từ ảnh train của tấm chi tiết."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from tests.synthetic import PLATE, make_plate, plate_to_image   # noqa: E402
from vision_toolkit.core import RectROI, RotatedRectROI, Transform2D   # noqa: E402
from vision_toolkit.tools.pattern_match import PatternMatchTool, train_template   # noqa: E402

TRAIN = (320.0, 240.0, 0.0)


def tao_do_ranh(cls):
    anh = make_plate(TRAIN, seed=1)
    tpl = train_template(anh, RectROI(168, 144, 45, 53))                 # quanh dấu F
    dinh_vi = PatternMatchTool(tpl, min_score=0.8, angle_min=-180, angle_max=180)
    pose_train = dinh_vi.run(anh).pose
    su, sv = PLATE["slot"][:2]
    roi = RotatedRectROI(*map(float, plate_to_image(TRAIN, su, sv)), 60, 30, 0)
    return cls(dinh_vi, pose_train, roi)


ANH = {   # tên: (tư thế tấm, tham số make_plate)
    "tot_xoay_12": ((331.0, 236.0, 12.0), {}),
    "thieu_dau_F_cung_tu_the": ((331.5, 236.3, 12.1), {"mark": False}),
    "thieu_dau_F_xoay_30": ((312.0, 245.0, -30.0), {"mark": False}),
}


def anh(ten, seed=5):
    pose, kw = ANH[ten]
    return make_plate(pose, seed=seed, **kw)
