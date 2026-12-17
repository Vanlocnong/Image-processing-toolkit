"""Xoay ảnh camera.png 25° THUẬN chiều kim đồng hồ, rồi quét góc với mẫu do xoay_mau() tạo ra."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from xoay_mau import xoay_mau                              # noqa: E402
from tests.synthetic import rotate_about, to_uint8         # noqa: E402
from vision_toolkit.io.image_source import load_gray       # noqa: E402
from vision_toolkit.tools.pattern_match import ncc_map     # noqa: E402

cam = load_gray(ROOT / "samples" / "public" / "camera.png")
mau = cam[100:180, 240:320]                                 # 80×80, tâm (279.5, 139.5)
anh = to_uint8(rotate_about(cam, 25.0, (279.5, 139.5)), noise=2)
vung = anh[60:220, 200:360]
ket_qua = []
for g in np.arange(-40, 41, 5.0):
    t = xoay_mau(mau, g)
    trong = t[20:60, 20:60]                                # lõi 40×40: luôn nằm trong mẫu gốc
    ket_qua.append((float(ncc_map(vung, trong).max()), g))
    print(f"thử góc {g:+5.0f}°   điểm NCC tốt nhất {ket_qua[-1][0]:.3f}")
diem, goc = max(ket_qua)
print(f"\nVật thật xoay +25° (thuận kim đồng hồ). Tool báo: {goc:+.0f}° (điểm {diem:.3f})")
