"""Một điểm đo trên vật (vd tâm lỗ) lúc train ở (200, 150). Vật dời rồi xoay; đổi điểm đo được về hệ train."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bien_doi import ap_dung, nghich_dao   # noqa: E402

diem_train = (200.0, 150.0)
for T in [(30.0, -12.0, 0.0), (30.0, -12.0, 5.0), (30.0, -12.0, 30.0)]:
    x1, y1 = ap_dung(T, *diem_train)                  # vị trí trên ảnh mới
    x0, y0 = ap_dung(nghich_dao(T), x1, y1)          # đổi ngược về hệ train
    lech = ((x0 - diem_train[0]) ** 2 + (y0 - diem_train[1]) ** 2) ** 0.5
    print(f"T = dời ({T[0]:+.0f}, {T[1]:+.0f}) px, xoay {T[2]:4.0f}°  →  về hệ train: ({x0:8.3f}, {y0:8.3f})"
          f"   lệch {lech:7.3f} px   {'OK' if lech < 1e-6 else 'SAI'}")
