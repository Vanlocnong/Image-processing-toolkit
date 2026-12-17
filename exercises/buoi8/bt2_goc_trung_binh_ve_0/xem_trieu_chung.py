"""Chụp 5 lần cùng một vật nằm gần 180° (rung nhẹ ±0.4°), PatternMatch đo góc, rồi tính độ lặp lại."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from goc_trung_binh import do_lech_chuan_goc, goc_trung_binh   # noqa: E402
from tests.synthetic import rotate_about, to_uint8             # noqa: E402
from vision_toolkit.core import RectROI                        # noqa: E402
from vision_toolkit.io.image_source import load_gray           # noqa: E402
from vision_toolkit.tools import PatternMatchTool              # noqa: E402
from vision_toolkit.tools.pattern_match import train_template  # noqa: E402

cam = load_gray(ROOT / "samples" / "public" / "camera.png")
tool = PatternMatchTool(train_template(cam, RectROI(240, 100, 80, 64)), angle_min=-180, angle_max=180)
rng = np.random.default_rng(0)
do = []
for k in range(5):
    that = 180 + rng.uniform(-0.4, 0.4)
    m = tool.run(to_uint8(rotate_about(cam, that, (279.5, 131.5)), noise=2, seed=k))["matches"][0]
    do.append(m["angle"])
    print(f"lần {k + 1}: góc thật {(that + 180) % 360 - 180:+8.3f}°   đo được {m['angle']:+8.3f}°")
print(f"\nGóc trung bình: {goc_trung_binh(do):+.3f}°    độ lệch chuẩn: {do_lech_chuan_goc(do):.3f}°")
print("Vật nằm quanh 180° và chỉ rung ±0.4°. Hai con số trên có hợp lý không?")
