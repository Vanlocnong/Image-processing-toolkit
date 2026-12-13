"""Chạy LineFinder trên edge_slanted.png với ROI vẽ trái→phải và phải→trái, in góc do goc_duong() báo."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from goc_duong import goc_duong                                  # noqa: E402
from vision_toolkit.core import RotatedRectROI                   # noqa: E402
from vision_toolkit.io.image_source import load_gray             # noqa: E402
from vision_toolkit.tools import LineFinderTool                  # noqa: E402

img = load_gray(Path(__file__).resolve().parents[3] / "samples" / "images" / "edge_slanted.png")
for ten, goc_roi in (("trái → phải", -5), ("phải → trái", 175)):
    roi = RotatedRectROI(160, 120, 60, 200, goc_roi)
    r = LineFinderTool().run(img, roi)
    pts = [(p["x"], p["y"]) for p in r["points"] if p and p["inlier"]]
    print(f"ROI vẽ {ten:12s} (angle ROI = {goc_roi:4d}°): điểm trên đường ({r['point'][0]:.3f}, "
          f"{r['point'][1]:.3f})   góc goc_duong() báo = {goc_duong(pts, roi):9.3f}°")
print("Ground truth: cạnh nghiêng 5° so với phương đứng, đi xuống lệch phải.")
