"""Dịch ảnh camera.png SANG PHẢI 0.3 px (không dịch dọc), tìm lại chân máy bằng NCC + dinh_subpixel()."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from dinh_subpixel import dinh_subpixel                   # noqa: E402
from tests.synthetic import fourier_shift, to_uint8       # noqa: E402
from vision_toolkit.io.image_source import load_gray      # noqa: E402
from vision_toolkit.tools.pattern_match import ncc_map    # noqa: E402

cam = load_gray(ROOT / "samples" / "public" / "camera.png")
mau = cam[300:360, 260:320]
for dx, dy in [(0.0, 0.0), (0.3, 0.0), (0.0, 0.3), (0.3, 0.3)]:
    S = ncc_map(to_uint8(fourier_shift(cam, dx, dy)), mau)
    v, u = np.unravel_index(np.argmax(S), S.shape)
    du, dv = dinh_subpixel(S, v, u)
    print(f"dịch thật (dx, dy) = ({dx:.1f}, {dy:.1f})   →   đo được ({u + du - 260:+.3f}, {v + dv - 300:+.3f})")
