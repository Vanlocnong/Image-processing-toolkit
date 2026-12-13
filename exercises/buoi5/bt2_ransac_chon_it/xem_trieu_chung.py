"""Lấy 24 điểm caliper trên circle_defect.png rồi chạy tim_tron_ransac() với vài seed và vài inlier_tol."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ransac_tron import tim_tron_ransac                          # noqa: E402
from vision_toolkit.core import AnnulusROI                       # noqa: E402
from vision_toolkit.io.image_source import load_gray             # noqa: E402
from vision_toolkit.tools import CircleFinderTool                # noqa: E402

img = load_gray(Path(__file__).resolve().parents[3] / "samples" / "images" / "circle_defect.png")
r = CircleFinderTool(outliers="none").run(img, AnnulusROI(160, 120, 55, 90))
pts = np.array([(p["x"], p["y"]) for p in r["points"] if p])
print(f"{len(pts)} điểm caliper. Ground truth: tâm (160.25, 120.75), r = 70.5; 3 điểm nằm trên bụi/ba-via.\n")
for tol in (0.5, 5, 50):
    for seed in (0, 1, 2):
        m, mask = tim_tron_ransac(pts, inlier_tol=tol, seed=seed)
        print(f"inlier_tol = {tol:4}  seed = {seed}:  giữ {mask.sum():2d}/{len(pts)} điểm   "
              f"tâm ({m.cx:8.3f}, {m.cy:8.3f})   r = {m.r:7.3f}")
    print()
