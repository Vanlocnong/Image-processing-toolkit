"""Lưu ảnh hiển thị của bản lỗi ra output/thu_thach/bt1_*.png để nhìn tận mắt."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from hien_thi import gray_to_qimage                      # noqa: E402
from vision_toolkit.gui.qt_image import qimage_to_gray   # noqa: E402

out = Path(__file__).resolve().parents[3] / "output" / "thu_thach"
out.mkdir(parents=True, exist_ok=True)
for w in (320, 321):
    img = np.full((240, w), 40, np.uint8)
    img[:, 150:160] = 220                                # vạch sáng thẳng đứng
    shown = qimage_to_gray(gray_to_qimage(img))
    path = out / f"bt1_rong_{w}.png"
    cv2.imencode(".png", np.hstack([img, np.full((240, 8), 128, np.uint8), shown]))[1].tofile(str(path))
    lech = np.argmax(shown[200] > 128) - 150
    print(f"rộng {w}: hàng 200 vạch lệch {lech:+d} px  →  {path}  (trái: mảng NumPy, phải: QImage)")
