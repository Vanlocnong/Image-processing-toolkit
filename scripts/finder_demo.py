"""Demo buổi 5: LineFinder trên cạnh nghiêng 5° và CircleFinder trên vòng tròn có lỗi (LSQ thường so với RANSAC).

Chạy từ thư mục dự án:  python scripts/finder_demo.py
Lưu vào output/finder/:
    linefinder.png       10 caliper trên edge_slanted.png, đường fit, residual từng caliper
    circle_ransac.png    circle_defect.png: LSQ thường (trái) bị bụi + ba-via kéo lệch, RANSAC (phải) loại đúng 3 điểm
In ra bảng số so với ground truth.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vision_toolkit.core import AnnulusROI, RotatedRectROI
from vision_toolkit.io.image_source import load_gray
from vision_toolkit.tools import CircleFinderTool, LineFinderTool

SAMPLES = ROOT / "samples" / "images"
OUT = ROOT / "output" / "finder"
INK, MUTED, GRID, PAPER = "#121820", "#4A5563", "#D5D9D2", "#F3F4F0"
BLUE, GREEN, RED, GRAY, ORANGE = "#2a78d6", "#2E9E4F", "#C0392B", "#8A8F98", "#B26A00"
plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
})


def draw_result(ax, img, r, title, zoom=None):
    """Vẽ ảnh + graphics của ToolResult bằng matplotlib (tọa độ ảnh: tâm pixel là số nguyên)."""
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, extent=(-0.5, img.shape[1] - 0.5, img.shape[0] - 0.5, -0.5))
    for g in r.graphics:
        pts = np.array(g.points)
        c = np.array(g.color) / 255
        if g.kind in ("polygon", "polyline"):
            if g.kind == "polygon":
                pts = np.vstack([pts, pts[:1]])
            ax.plot(pts[:, 0], pts[:, 1], color=c, lw=1.2 if g.color != (130, 130, 130) else 0.6)
        elif g.kind == "cross":
            ax.plot(pts[:, 0], pts[:, 1], "+", color=c, ms=9, mew=1.6)
        elif g.kind == "xmark":
            ax.plot(pts[:, 0], pts[:, 1], "x", color=c, ms=9, mew=2)
    if zoom:
        ax.set_xlim(zoom[0], zoom[1])
        ax.set_ylim(zoom[3], zoom[2])
    ax.set_title(title, fontsize=12)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = json.loads((SAMPLES / "ground_truth.json").read_text(encoding="utf-8"))

    # ---- LineFinder
    g = gt["edge_slanted"]
    img = load_gray(SAMPLES / "edge_slanted.png")
    roi = RotatedRectROI(160, 120, 60, 200, g["roi_angle_deg"])
    r = LineFinderTool().run(img, roi)
    (px, py), (dx, dy) = r["point"], r["direction"]
    x120 = px + (g["center_row"] - py) * dx / dy
    print(f"LineFinder edge_slanted: x tại y=120 = {x120:.4f} (đúng 160.0, sai {x120 - 160:+.4f} px), "
          f"góc = {r['angle_deg']:.4f}° (đúng 85°, sai {r['angle_deg'] - 85:+.4f}°), rms = {r['rms']:.4f} px, "
          f"{r.elapsed_ms:.1f} ms")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    draw_result(a1, img, r, "LineFinder: 10 caliper trên edge_slanted.png", zoom=(90, 230, 10, 230))
    res = [p["residual"] for p in r["points"]]
    a2.bar(range(len(res)), res, color=BLUE)
    a2.axhline(0, color=INK, lw=0.8)
    a2.set_xlabel("caliper (dọc cạnh, từ trên xuống)")
    a2.set_ylabel("residual (px)")
    a2.set_title(f"Residual từng điểm: rms = {r['rms']:.3f} px")
    fig.suptitle(f"Góc {r['angle_deg']:.3f}° (đúng 85°) · x tại y = 120: {x120:.3f} (đúng 160.0)",
                 x=0.02, ha="left", color=MUTED, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "linefinder.png", dpi=150)
    plt.close(fig)

    # ---- CircleFinder: LSQ thường vs RANSAC
    g = gt["circle_defect"]
    img = load_gray(SAMPLES / "circle_defect.png")
    ann = AnnulusROI(160, 120, 55, 90)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, mode, label in zip(axes, ("none", "ransac"), ("LSQ thường (outliers='none')", "RANSAC (mặc định)")):
        r = CircleFinderTool(outliers=mode).run(img, ann)
        e = np.hypot(r["cx"] - g["cx"], r["cy"] - g["cy"])
        print(f"CircleFinder {mode:6s}: tâm ({r['cx']:.4f}, {r['cy']:.4f}) lệch {e:.4f} px, "
              f"r = {r['r']:.4f} (sai {r['r'] - g['r']:+.4f}), dùng {r['n_used']}/{r['n_found']}, "
              f"rms = {r['rms']:.3f} px")
        draw_result(ax, img, r, f"{label}\nlệch tâm {e:.3f} px · r sai {r['r'] - g['r']:+.3f} px · "
                                f"dùng {r['n_used']}/{r['n_found']} điểm")
        ax.plot(g["cx"], g["cy"], "o", mfc="none", mec=ORANGE, ms=10, mew=1.5)
    fig.tight_layout()
    fig.savefig(OUT / "circle_ransac.png", dpi=150)
    plt.close(fig)
    print(f"Đã lưu hình vào {OUT}")


if __name__ == "__main__":
    main()
