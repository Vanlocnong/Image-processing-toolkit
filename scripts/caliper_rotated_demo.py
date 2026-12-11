"""Demo buổi 3: Caliper với RotatedRectROI trên thanh sáng nghiêng 5° (ảnh tự sinh).

Chạy từ thư mục dự án:  python scripts/caliper_rotated_demo.py
Lưu vào output/caliper_rotated/:
    compare.png        ROI thẳng trục vs ROI xoay: overlay, profile, gradient
    angle_mismatch.png bề rộng đo được khi góc ROI lệch khỏi góc thật của thanh
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.synthetic import make_slanted_bars
from vision_toolkit.core import RotatedRectROI
from vision_toolkit.tools import CaliperTool

OUT = ROOT / "output" / "caliper_rotated"
INK, MUTED, GRID, PAPER = "#121820", "#4A5563", "#D5D9D2", "#F3F4F0"
BLUE, ORANGE, RED = "#2a78d6", "#B26A00", "#C0392B"
plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
})

WIDTH, ANGLE = 80.3, 5.0
C = ((320 - 1) / 2, (240 - 1) / 2)
BAR = [(-WIDTH / 2, WIDTH / 2)]


def plot_compare(img, path: Path):
    cases = [("ROI thẳng trục (angle 0°, cao 100 px)", RotatedRectROI(*C, 160, 100, 0), RED),
             ("ROI xoay theo thanh (angle 5°, cao 100 px)", RotatedRectROI(*C, 160, 100, ANGLE), BLUE)]
    fig, axes = plt.subplots(3, 2, figsize=(14, 9), layout="constrained", height_ratios=[1.5, 1, 1])
    for col, (title, roi, color) in enumerate(cases):
        r = CaliperTool(mode="pair").run(img, roi)
        print(f"  {title}: bề rộng {r['width']:.3f} px (thật {WIDTH}), sai {r['width'] - WIDTH:+.3f} px")
        xs = r["origin"] + np.arange(len(r["profile"]))
        ax = axes[0, col]
        ax.imshow(cv2.cvtColor(r.overlay, cv2.COLOR_BGR2RGB))
        ax.grid(False)
        ax.set_title(f"{title}\nbề rộng = {r['width']:.3f} px", color=color)
        axes[1, col].plot(xs, r["profile"], color=color, lw=2)
        axes[1, col].set(ylabel="mức xám", title="Profile (trung bình theo v)")
        axes[2, col].plot(xs, r["gradient"], color=color, lw=2)
        axes[2, col].set(ylabel="mức xám / px", xlabel="pos: khoảng cách từ tâm ROI theo u (px)",
                         title="Gradient")
        for e in r["edges"]:
            for ax in axes[1:, col]:
                ax.axvline(e["pos"], color=ORANGE, ls="--", lw=1.2)
    axes[2, 0].annotate("đỉnh bẹt: mỗi hàng thấy cạnh\nở chỗ khác → vị trí đỉnh\nkhông ổn định",
                        xy=(-38, 15), xytext=(-25, 5), color=RED, fontsize=11,
                        arrowprops=dict(arrowstyle="->", color=RED))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_mismatch(path: Path):
    deltas = np.arange(0, 10.01, 0.5)
    seeds = range(8)
    measured = np.array([[CaliperTool(mode="pair").run(make_slanted_bars(BAR, ANGLE, seed=s),
                                                      RotatedRectROI(*C, 160, 30, ANGLE - d))["width"]
                          for s in seeds] for d in deltas])
    theory = WIDTH / np.cos(np.deg2rad(deltas))
    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    ax.plot(deltas, theory - WIDTH, color=MUTED, lw=2, ls="--", label="lý thuyết: w/cos δ − w ≈ w·δ²/2 (δ tính bằng rad)")
    ax.errorbar(deltas, measured.mean(1) - WIDTH, yerr=measured.std(1), color=BLUE, lw=2, marker="o",
                capsize=3, label="Caliper đo (8 ảnh nhiễu, ROI cao 30 px)")
    ax.axhline(0.05, color=ORANGE, lw=1.5)
    ax.text(0.1, 0.07, "mục tiêu 0.05 px", color=ORANGE)
    ax.set(title="Góc ROI lệch δ so với thanh → bề rộng đo dài ra (thanh 80.3 px)",
           xlabel="độ lệch góc δ (độ)", ylabel="đo được − thật (px)")
    ax.legend(frameon=False, labelcolor=INK)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    ok = deltas[measured.mean(1) - WIDTH < 0.05].max()
    print(f"  Lệch góc tối đa còn đạt 0.05 px: khoảng {ok}°")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    img = make_slanted_bars(BAR, ANGLE)
    print(f"Thanh sáng rộng {WIDTH} px nghiêng {ANGLE}°:")
    plot_compare(img, OUT / "compare.png")
    plot_mismatch(OUT / "angle_mismatch.png")
    print(f"Đã lưu ảnh vào {OUT}")


if __name__ == "__main__":
    main()
