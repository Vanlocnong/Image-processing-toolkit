"""Xanh khi gray_to_qimage trong hien_thi.py hiển thị đúng mọi bề rộng ảnh."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pytest

from hien_thi import gray_to_qimage                      # noqa: E402
from vision_toolkit.gui.qt_image import qimage_to_gray   # noqa: E402


@pytest.mark.parametrize("width", [320, 321, 322, 323, 324, 7])
def test_hien_thi_dung_moi_be_rong(width):
    img = np.random.default_rng(1).integers(0, 256, (50, width), dtype=np.uint8)
    assert np.array_equal(qimage_to_gray(gray_to_qimage(img)), img), f"ảnh rộng {width} px hiển thị sai"
