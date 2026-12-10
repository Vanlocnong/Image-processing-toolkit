"""Demo Caliper trên ảnh tự sinh: in kết quả đo, lưu overlay và đồ thị vào output/caliper/.

Chạy từ thư mục dự án:  python scripts/caliper_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # chỉ lưu file, không mở cửa sổ
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.synthetic import make_bars, make_edge
from vision_toolkit.core import RectROI
from vision_toolkit.tools import CaliperTool

OUT = ROOT / "output" / "caliper"
INK, MUTED, GRID, PAPER = "#121820", "#4A5563", "#D5D9D2", "#F3F4F0"
BLUE, ORANGE = "#2a78d6", "#B26A00"
plt.rcParams.update({
    "font.size": 13, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
})


def plot_measurement(result, path: Path):
    """Overlay, profile và gradient xếp dọc, chung trục x (chỉ cho direction="x")."""
    p, g = result["profile"], result["gradient"]
    xs = result["origin"] + np.arange(len(p))
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.4), sharex=True, layout="constrained",
                             height_ratios=[1.5, 1, 1])
    axes[0].imshow(cv2.cvtColor(result.overlay, cv2.COLOR_BGR2RGB), aspect="auto")
    axes[0].grid(False)
    axes[0].set(title="Overlay: ROI và cạnh tìm được", ylabel="y (px)")
    axes[1].plot(xs, p, color=BLUE, lw=2)
    axes[1].set(title="Profile: trung bình các hàng trong ROI", ylabel="mức xám")
    axes[2].plot(xs, g, color=BLUE, lw=2)
    axes[2].set(title="Gradient: đỉnh dương = tối→sáng, đỉnh âm = sáng→tối", ylabel="mức xám / px",
                xlabel="x (px)")
    for e in result["edges"]:
        for ax in axes[1:]:
            ax.axvline(e["pos"], color=ORANGE, lw=1.5, ls="--")
        axes[1].annotate(f"{e['pos']:.3f}", (e["pos"], p.mean()), xytext=(7, 0),
                         textcoords="offset points", color=INK, weight="bold")
    axes[0].set_xlim(xs[0] - 10, xs[-1] + 10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sweep(filter_sigma: float, positions, dtype=np.uint16) -> np.ndarray:
    """Sai số hệ thống: cạnh không nhiễu, dời từng bước nhỏ trong một pixel.

    Dùng ảnh 16-bit để tách riêng sai số của parabol: ở ảnh 8-bit không nhiễu, mọi hàng bị
    làm tròn giống hệt nhau nên projection không khử được sai số làm tròn.
    """
    cal = CaliperTool(filter_sigma=filter_sigma, max_edges=1)
    return np.array([cal.run(make_edge(x, noise=0, dtype=dtype), RectROI(100, 70, 100, 100))["edges"][0]["pos"] - x
                     for x in positions])


def plot_sweep(path: Path):
    positions = np.linspace(150, 151, 41)
    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    for sigma, color, style in ((0, ORANGE, "--"), (1, BLUE, "-")):
        err = sweep(sigma, positions)
        err8 = sweep(sigma, positions, np.uint8)
        print(f"  filter_sigma={sigma}: sai số lớn nhất {np.abs(err).max():.4f} px (16-bit), "
              f"{np.abs(err8).max():.4f} px (8-bit, thêm sai số làm tròn)")
        ax.plot(positions, err, color=color, ls=style, lw=2, label=f"filter_sigma = {sigma}")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set(title="Sai số hệ thống của parabol 3 điểm (ảnh 16-bit, không nhiễu)",
           xlabel="vị trí thật của cạnh (px)", ylabel="đo được − thật (px)")
    ax.legend(frameon=False, labelcolor=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(ROOT / "samples" / "images" / "edge_vertical.png"), cv2.IMREAD_GRAYSCALE)
    r = CaliperTool(polarity="dark_to_light").run(img, RectROI(100, 70, 100, 100))
    pos = r["edges"][0]["pos"]
    print(f"edge_vertical.png: {pos:.3f} px, đáp án 150.3, sai số {pos - 150.3:+.3f} px, {r.elapsed_ms:.2f} ms")
    plot_measurement(r, OUT / "edge_vertical.png")

    r = CaliperTool(mode="pair", expected_width=80).run(make_bars([(120.4, 200.7)]), RectROI(80, 20, 160, 200))
    a, b = (e["pos"] for e in r["edges"])
    print(f"thanh sáng: A = {a:.3f} (120.4), B = {b:.3f} (200.7), "
          f"bề rộng {r['width']:.3f} (80.3), sai số {r['width'] - 80.3:+.3f} px")
    plot_measurement(r, OUT / "bar_width.png")

    print("Quét vị trí lẻ 150.0 → 151.0:")
    plot_sweep(OUT / "subpixel_bias.png")
    print(f"Đã lưu ảnh vào {OUT}")


if __name__ == "__main__":
    main()
