"""Tìm chân máy (mẫu 60×60) trong vùng 200×160 quanh nó bằng diem_khop(), in 5 vị trí điểm cao nhất."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from diem_khop import diem_khop                          # noqa: E402
from vision_toolkit.io.image_source import load_gray     # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
cam = load_gray(ROOT / "samples" / "public" / "camera.png").astype(np.float64)
mau = cam[300:360, 260:320].copy()
x0, y0 = 200, 280
vung = cam[y0:y0 + 160, x0:x0 + 200] + 40                # đèn sáng hơn lúc train một chút
S = np.array([[diem_khop(vung[v:v + 60, u:u + 60], mau) for u in range(0, 141, 2)] for v in range(0, 101, 2)])
print(f"Vị trí đúng (u, v) = (260, 300). Bước quét 2 px.")
print(f"Điểm tại vị trí đúng: {S[10, 30]:.4f}")
print(f"Điểm trung bình cả vùng: {S.mean():.4f}   ·   điểm thấp nhất: {S.min():.4f}")
print(f"Số vị trí có điểm ≥ 0.8 (min_score hay dùng): {(S >= 0.8).sum()} / {S.size}")
