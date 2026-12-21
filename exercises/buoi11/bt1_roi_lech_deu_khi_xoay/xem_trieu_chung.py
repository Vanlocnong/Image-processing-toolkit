"""Dấu F lúc train ở (190, 170). Một điểm trên vật (tâm rãnh) lúc train ở (360, 185).
Vật dời/xoay đi; dùng tinh_T để đưa tâm rãnh sang ảnh mới, so với vị trí thật."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fixture_mini import tinh_T            # noqa: E402
from vision_toolkit.core import Transform2D   # noqa: E402

for mx, my in [(190.0, 170.0), (20.0, 15.0)]:
    print(f"--- dấu F lúc train ở ({mx:.0f}, {my:.0f}) ---")
    pose_train = Transform2D(mx, my, 0.0)
    diem_train = (360.0, 185.0)
    u, v = pose_train.inverse().apply(*diem_train)          # tọa độ tâm rãnh trên vật (không đổi)
    for dx, dy, goc in [(25.0, -10.0, 0.0), (25.0, -10.0, 5.0), (0.0, 0.0, 20.0), (25.0, -10.0, 38.0)]:
        pose_now = Transform2D(mx + dx, my + dy, goc)
        that = pose_now.apply(u, v)                         # tâm rãnh thật trên ảnh mới
        x, y = tinh_T(pose_train, pose_now).apply(*diem_train)
        lech = ((x - that[0]) ** 2 + (y - that[1]) ** 2) ** 0.5
        print(f"dấu F dời ({dx:+.0f}, {dy:+.0f}) xoay {goc:4.0f}°  →  ROI đặt ở ({float(x):7.2f}, {float(y):7.2f}),"
              f" thật ({float(that[0]):7.2f}, {float(that[1]):7.2f})  lệch {float(lech):6.2f} px  {'OK' if lech < 1e-6 else 'SAI'}")
