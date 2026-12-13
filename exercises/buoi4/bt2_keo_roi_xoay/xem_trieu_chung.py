"""In bảng: kéo tay nắm cuối trục quét (+u) ra thêm 15 px DỌC TRỤC u, width mới là bao nhiêu?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from keo_roi import keo_tay_nam                                # noqa: E402
from vision_toolkit.gui.roi_edit import ROTATED, RoiShape      # noqa: E402

print("góc     width cũ   kéo dọc u   width mới (đúng: 75)   cạnh đối diện trôi (đúng: 0)")
for angle in (0, 30, 60, 90, 180):
    s = RoiShape(ROTATED, 100, 80, 60, 20, angle)
    fixed = s.to_image(-30, 0)
    new = keo_tay_nam(s, (1, 0), s.to_image(30, 0), s.to_image(45, 0))
    fx, fy = new.to_image(-new.width / 2, 0)
    troi = ((fx - fixed[0]) ** 2 + (fy - fixed[1]) ** 2) ** 0.5
    print(f"{angle:4d}°   {s.width:8.1f}   {15:9d}   {new.width:12.2f}            {troi:8.2f} px")
