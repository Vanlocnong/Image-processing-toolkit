"""Đo góc 5 vật trên parts.png bằng goc_truc_chinh() và so với ground truth."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from goc_blob import goc_truc_chinh                   # noqa: E402
from vision_toolkit.io.image_source import load_gray   # noqa: E402
from vision_toolkit.tools.blob import binarize, label_components, weighted_moments  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
gt = json.loads((ROOT / "samples" / "images" / "ground_truth.json").read_text(encoding="utf-8"))["parts"]["items"]
img = load_gray(ROOT / "samples" / "images" / "parts.png")
n, labels, _ = label_components(binarize(img, 120, "dark"))
import numpy as np                                      # noqa: E402
for k in range(1, n + 1):
    ys, xs = np.nonzero(labels == k)
    if len(xs) < 50:
        continue
    m = weighted_moments(xs.astype(float), ys.astype(float), np.ones(len(xs)))
    g = min(gt, key=lambda g: (g["cx"] - m["cx"]) ** 2 + (g["cy"] - m["cy"]) ** 2)
    if g["kind"] != "ellipse":
        continue
    print(f"{g['name']:10s} góc thật = {g['angle']:6.1f}°   goc_truc_chinh() = {goc_truc_chinh(m['mu20'], m['mu02'], m['mu11']):7.2f}°"
          f"   dài/ngắn = {m['elongation']:.2f}")
