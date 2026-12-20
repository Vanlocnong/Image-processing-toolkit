"""Job có 2 Blob tool: một tìm vết bẩn nhỏ (≥ 5 px²), một đếm linh kiện lớn (≥ 500 px²)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tool_mini import BlobMini   # noqa: E402

dien_tich = [3, 8, 12, 40, 620, 650, 700]       # 3 vết bẩn (8, 12, 40) + 3 linh kiện + 1 nhiễu (3)
vet_ban = BlobMini(min_area=5)
linh_kien = BlobMini(min_area=500)
print(f"Vết bẩn (mong đợi 6 vùng ≥ 5 px²):     {len(vet_ban.run(dien_tich))} vùng   min_area = {vet_ban.get_param('min_area')}")
print(f"Linh kiện (mong đợi 3 vùng ≥ 500 px²): {len(linh_kien.run(dien_tich))} vùng   min_area = {linh_kien.get_param('min_area')}")
