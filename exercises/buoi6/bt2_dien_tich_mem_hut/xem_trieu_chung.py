"""So diện tích mềm với πr² cho đĩa nhiều kích thước, có và không có nhiễu."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # thư mục dự án: để import tests.synthetic
from dien_tich_mem import dien_tich_mem    # noqa: E402
from tests.synthetic import make_blobs      # noqa: E402

for noise in (0, 3):
    print(f"\nnhiễu σ = {noise}")
    for r in (10.3, 25.7, 45.2, 70.0):
        img = make_blobs([{"kind": "disc", "cx": 100.4, "cy": 100.7, "r": r}], width=200, height=200,
                         noise=noise, seed=3)
        A = math.pi * r * r
        a = dien_tich_mem(img, 120, 160)
        print(f"  r = {r:5.1f}   πr² = {A:8.1f}   đo = {a:8.1f}   sai = {a - A:+7.1f} px²  ({(a - A) / A * 100:+.2f} %)")
