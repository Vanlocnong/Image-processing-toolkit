"""Demo buổi 6: BlobTool trên parts.png (vật tối trên nền sáng) và so sánh đo "cứng" với đo "mềm".

Chạy từ thư mục dự án:  python scripts/blob_demo.py
Lưu vào output/blob/:
    parts.png          kết quả Blob trên parts.png: đường bao, trọng tâm, trục chính, blob bị loại (đỏ)
    hard_vs_soft.png   40 đĩa ngẫu nhiên ở vị trí/bán kính lẻ: sai số diện tích và trọng tâm, cứng vs mềm
In ra bảng số so với ground truth.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.finder_demo import BLUE, GRAY, INK, MUTED, draw_result  # noqa: E402  (cùng style)
from tests.synthetic import make_blobs, shape_area                             # noqa: E402
from vision_toolkit.io.image_source import load_gray                           # noqa: E402
from vision_toolkit.tools import BlobTool                                      # noqa: E402

SAMPLES = ROOT / "samples" / "images"
OUT = ROOT / "output" / "blob"


def parts_demo():
    gt = json.loads((SAMPLES / "ground_truth.json").read_text(encoding="utf-8"))["parts"]["items"]
    img = load_gray(SAMPLES / "parts.png")
    otsu = BlobTool(polarity="dark").run(img)["threshold"]
    print(f"Otsu trên parts.png: t = {otsu:g}  (nền 200, vật 40: giữa hai mức là 120)")
    results = {}
    for soft in (0, 160):
        r = BlobTool(polarity="dark", threshold_mode="fixed", threshold=120, softness=soft, min_area=20,
                     exclude_border=True).run(img)
        results[soft] = r
        print(f"\nsoftness = {soft}: {r['count']} blob, loại {[b['reject'] for b in r['rejected']]}  "
              f"({r.elapsed_ms:.1f} ms)")
        print(f"  {'vật':10s} {'A thật':>8s} {'A đo':>9s} {'sai %':>7s} {'lệch tâm px':>11s} {'góc':>7s} lỗ")
        for b in r["blobs"]:
            g = min(gt, key=lambda g: (g["cx"] - b["cx"]) ** 2 + (g["cy"] - b["cy"]) ** 2)
            e = math.hypot(b["cx"] - g["cx"], b["cy"] - g["cy"])
            print(f"  {g['name']:10s} {g['area']:8.1f} {b['area']:9.2f} {(b['area'] - g['area']) / g['area'] * 100:+7.2f}"
                  f" {e:11.4f} {b['angle_deg']:7.2f} {b['holes']}")
    fig, ax = plt.subplots(figsize=(8, 6.2))
    r = results[160]
    draw_result(ax, img, r, "Blob trên parts.png: polarity=dark, ngưỡng 120, softness 160, exclude_border")
    for b in r["blobs"]:
        ax.annotate(f"#{b['id']}  A={b['area']:.1f}", (b["cx"], b["cy"]), xytext=(8, -10),
                    textcoords="offset points", color=INK, fontsize=9,
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    for b in r["rejected"]:
        ax.annotate(b["reject"], (b["cx"], b["cy"]), xytext=(-40, -22), textcoords="offset points",
                    color="#C0392B", fontsize=9, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    fig.tight_layout()
    fig.savefig(OUT / "parts.png", dpi=150)
    plt.close(fig)


def hard_vs_soft(n=40):
    rng = np.random.default_rng(7)
    err = {0: ([], []), 160: ([], [])}
    for i in range(n):
        s = {"kind": "disc", "cx": 100 + rng.random(), "cy": 100 + rng.random(), "r": 12 + 10 * rng.random()}
        img = make_blobs([s], width=200, height=200, seed=i)
        for soft in err:
            b = BlobTool(threshold_mode="fixed", threshold=120, softness=soft).run(img)["blobs"][0]
            err[soft][0].append((b["area"] - shape_area(s)) / (2 * math.pi * s["r"]))   # px² / chu vi = px
            err[soft][1].append(math.hypot(b["cx"] - s["cx"], b["cy"] - s["cy"]))
    print(f"\n{n} đĩa r = 12–22 px, vị trí lẻ, nhiễu σ = 3:")
    for soft, label in ((0, "cứng"), (160, "mềm")):
        ea, ec = np.array(err[soft][0]), np.array(err[soft][1])
        print(f"  {label}: sai diện tích / chu vi = {ea.mean():+.4f} ± {ea.std():.4f} px · "
              f"lệch tâm TB {ec.mean():.4f} px, max {ec.max():.4f} px")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    bins_a = np.linspace(min(err[0][0] + err[160][0]), max(err[0][0] + err[160][0]), 31)   # chung bin để so
    bins_c = np.linspace(0, max(err[0][1] + err[160][1]), 31)
    for soft, color, label in ((0, GRAY, "cứng (softness 0)"), (160, BLUE, "mềm (softness 160)")):
        a1.hist(err[soft][0], bins=bins_a, color=color, alpha=0.8, label=label)
        a2.hist(err[soft][1], bins=bins_c, color=color, alpha=0.8, label=label)
    a1.set_title("Sai diện tích, quy về độ lệch biên (px)")
    a1.set_xlabel("(A đo − πr²) / 2πr   (px)")
    a2.set_title("Lệch trọng tâm (px)")
    a2.set_xlabel("|tâm đo − tâm thật|  (px)")
    a1.axvline(0, color=INK, lw=0.8)
    a1.legend(frameon=False)
    fig.suptitle("40 đĩa ở vị trí và bán kính lẻ: đo mềm hẹp hơn 5–7 lần ở cả hai đại lượng",
                 x=0.02, ha="left", color=MUTED, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "hard_vs_soft.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts_demo()
    hard_vs_soft()
    print(f"\nĐã lưu hình vào {OUT}")


if __name__ == "__main__":
    main()
