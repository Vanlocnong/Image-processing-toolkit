"""Diện tích "mềm" (subpixel) của blob lớn nhất trong ảnh — phiên bản rút gọn của BlobTool.

THỬ THÁCH buổi 6 — bài 2: file này CỐ Ý có lỗi. Đọc README.md cùng thư mục.
"""
import cv2
import numpy as np

from vision_toolkit.tools.blob import binarize, label_components


def dien_tich_mem(image: np.ndarray, threshold: float, softness: float, polarity: str = "light") -> float:
    """Ba bước:
        1. ảnh nhị phân cứng → nhãn → chọn blob lớn nhất
        2. nới blob thêm 2 px để lấy cả pixel biên nằm dưới ngưỡng
        3. cộng trọng số mềm w = tỉ lệ pixel bị vật che (0..1) trên vùng đã nới
    """
    n, labels, _ = label_components(binarize(image, threshold, polarity))
    if n == 0:
        return 0.0
    sizes = np.bincount(labels.ravel())[1:]
    blob = labels == (1 + int(sizes.argmax()))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    vung = cv2.dilate(blob.astype(np.uint8), kernel).astype(bool)

    lo = threshold - softness / 2
    w = (image.astype(np.float64) - lo) / softness
    if polarity == "dark":
        w = 1 - w
    w = np.clip(w, 0.0, 1.0)
    return float(w[vung].sum())
