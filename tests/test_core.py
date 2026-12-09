import numpy as np
import pytest

from vision_toolkit.core.roi import CircleROI, RectROI
from vision_toolkit.core.tool import Tool, ToolResult
from vision_toolkit.tools.histogram import HistogramTool


@pytest.fixture
def two_tone():
    """Ảnh 100x200: nửa trái = 50, nửa phải = 200."""
    img = np.full((100, 200), 50, np.uint8)
    img[:, 100:] = 200
    return img


def test_rect_roi_mask_and_crop(two_tone):
    roi = RectROI(10, 20, 30, 40)
    assert roi.mask(two_tone.shape).sum() == 30 * 40
    assert roi.crop(two_tone).shape == (40, 30)


def test_rect_roi_clipped_at_border(two_tone):
    roi = RectROI(180, 90, 50, 50)  # tràn ra ngoài ảnh
    assert roi.crop(two_tone).shape == (10, 20)


def test_roi_outside_image_raises(two_tone):
    with pytest.raises(ValueError):
        RectROI(500, 500, 10, 10).crop(two_tone)


def test_circle_roi_area(two_tone):
    roi = CircleROI(50, 50, 20)
    area = roi.mask(two_tone.shape).sum()
    assert abs(area - np.pi * 20 ** 2) / (np.pi * 20 ** 2) < 0.02


def test_histogram_whole_image(two_tone):
    r = HistogramTool().run(two_tone)
    assert r.success
    assert r["mean"] == pytest.approx(125.0)
    assert r["min"] == 50 and r["max"] == 200
    assert r["histogram"][50] == 100 * 100


def test_histogram_in_roi(two_tone):
    left = HistogramTool().run(two_tone, RectROI(0, 0, 100, 100))
    right = HistogramTool().run(two_tone, CircleROI(150, 50, 30))
    assert left["mean"] == pytest.approx(50.0) and left["std"] == pytest.approx(0.0)
    assert right["mean"] == pytest.approx(200.0)


def test_tool_rejects_color_image_without_crashing():
    color = np.zeros((10, 10, 3), np.uint8)
    r = HistogramTool().run(color)
    assert not r.success and "2D" in r.message


def test_custom_tool_subclass():
    class Dummy(Tool):
        name = "Dummy"
        def _process(self, image, roi):
            return ToolResult(self.name, values={"sum": int(image.sum())})

    r = Dummy().run(np.ones((4, 4), np.uint8))
    assert r["sum"] == 16 and r.elapsed_ms >= 0


def test_sample_images_exist_and_are_grayscale():
    """Ảnh mẫu tổng hợp phải tạo được và đúng định dạng."""
    import cv2
    from pathlib import Path
    import subprocess, sys

    root = Path(__file__).resolve().parents[1]
    img_dir = root / "samples" / "images"
    if not (img_dir / "edge_vertical.png").exists():
        subprocess.run([sys.executable, str(root / "samples" / "generate_samples.py")], check=True)
    img = cv2.imread(str(img_dir / "edge_vertical.png"), cv2.IMREAD_UNCHANGED)
    assert img.ndim == 2 and img.dtype == np.uint8
    # cột 140 phải tối, cột 160 phải sáng (cạnh ở x = 150.3)
    assert img[:, 140].mean() < 60 and img[:, 160].mean() > 180
