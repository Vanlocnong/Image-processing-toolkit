"""Kiểm chứng bù bán kính của CircleFinder (buổi 16).

    1. CỠ LỖ        r = 6 … 70 px
    2. ĐỘ MỜ        ống kính mờ kiểu Gauss, mất nét (đĩa), nhòe chuyển động, ảnh bị làm nét
    3. THAM SỐ      bề dày caliper, lọc σ, cung một phần, ROI lệch tâm, vật sáng / lỗ tối
    4. NHIỄU        bù có làm số đo dao động thêm không
    5. TẤM CHI TIẾT hai lỗ r = 22 trong job buổi 12, tư thế ngẫu nhiên
    6. ẢNH THẬT     đồng xu (coins.png): không biết r thật, nên xem r có đổi khi đổi cách đo hoặc làm mờ thêm không

Chạy: python scripts/validate_radius.py   (dưới 1 phút). Hình: output/validate_radius/validate_radius.png
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from synthetic import PLATE, make_plate, plate_gauge_pipeline                            # noqa: E402

from vision_toolkit.core.roi import AnnulusROI                                           # noqa: E402
from vision_toolkit.io.image_source import load_gray                                     # noqa: E402
from vision_toolkit.tools.blob import BlobTool                                           # noqa: E402
from vision_toolkit.tools.circle_line_fit import R_COMPS, CircleFinderTool                # noqa: E402

OUT = ROOT / "output" / "validate_radius"
SS = 8                                     # pixel con mỗi chiều khi vẽ ảnh giả lập
MODES = ("none", "arc", "arc_blur")
TARGET = 0.05


def disc_image(cx, cy, r, size, blur=1.0, kind="gauss", dark=True, noise=0.0, seed=0) -> np.ndarray:
    """Đĩa có tâm và bán kính biết chính xác. noise = 0: trả uint16 để lượng tử hóa không che mất sai số nhỏ."""
    yy, xx = np.mgrid[0:size * SS, 0:size * SS].astype(np.float64)
    c = np.clip((r - np.hypot((xx + 0.5) / SS - 0.5 - cx, (yy + 0.5) / SS - 0.5 - cy)) * SS + 0.5, 0, 1)
    if kind in ("gauss", "sharpen") and blur > 0:
        c = cv2.GaussianBlur(c, (0, 0), blur * SS, borderType=cv2.BORDER_REPLICATE)
    elif kind == "defocus":                                # blur = bán kính đĩa mất nét (px)
        n = int(blur * SS) + 1
        y, x = np.mgrid[-n:n + 1, -n:n + 1]
        k = np.clip(blur * SS - np.hypot(x, y) + 0.5, 0, 1)
        c = cv2.filter2D(c, -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE)
    elif kind == "motion":                                 # blur = quãng đường nhòe theo x (px), thêm mờ Gauss 0.7
        c = cv2.blur(cv2.GaussianBlur(c, (0, 0), 0.7 * SS), (int(blur * SS) | 1, 1), borderType=cv2.BORDER_REPLICATE)
    c = c.reshape(size, SS, size, SS).mean(axis=(1, 3))
    if kind == "sharpen":                                  # unsharp mask như trong nhiều camera
        c = c + 0.5 * (c - cv2.GaussianBlur(c, (0, 0), 1.0))
    img = 50 + 140 * (1 - c if dark else c)
    if noise > 0:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return np.clip(np.rint(img * 256), 0, 65535).astype(np.uint16)


def measure(task) -> list[float]:
    """Lệch bán kính của ba chế độ trên cùng một ảnh."""
    d = dict(r=22, blur=1.0, kind="gauss", dark=True, noise=0.0, k=0, width=5, sigma=1.0, span=360.0, off=0.0) | task
    r, k = d["r"], d["k"]
    size = int(2 * r + 48)
    cx, cy = size / 2 - 0.5 + 0.13 * (k % 7), size / 2 + 0.3 - 0.21 * (k % 5)
    img = disc_image(cx, cy, r, size, d["blur"], d["kind"], d["dark"], d["noise"], k)
    roi = AnnulusROI(cx + d["off"], cy, max(r - 10, 1.0), r + 12, 20.0, d["span"])
    out = []
    for mode in MODES:
        t = CircleFinderTool(n_calipers=24 if d["noise"] else 72, caliper_width=d["width"], filter_sigma=d["sigma"],
                             inlier_tol=1.0, contrast_threshold=10 if d["noise"] else 2000, r_comp=mode)
        out.append(t.run(img, roi)["r"] - r)
    return out


def plate_task(seed) -> list[list[float]]:
    """Hai lỗ của tấm trong job đầy đủ (Fixture dời ROI): lệch bán kính của ba chế độ."""
    rng = np.random.default_rng(1000 + seed)
    pose = (320 + rng.uniform(-15, 15), 240 + rng.uniform(-15, 15), rng.uniform(-20, 20))
    img = make_plate(pose, seed=seed)
    pipe = plate_gauge_pipeline(make_plate(seed=999))
    out = []
    for mode in MODES:
        for hole in ("lo_trai", "lo_phai"):
            pipe.step(hole).tool.set_params(r_comp=mode)
        res = pipe.run(img)
        out.append([res[h]["r"] - PLATE["hole_r"] for h in ("lo_trai", "lo_phai")])
    return out


def coins() -> dict[str, np.ndarray]:
    """Độ lệch của r (px) khi đổi một điều kiện mà bán kính thật không đổi. Mỗi hàng một đồng xu: (none, arc, arc_blur)."""
    img = load_gray(ROOT / "samples" / "public" / "coins.png")
    blobs = BlobTool(polarity="light", min_area=800, exclude_border=True).run(img).values["blobs"]
    found = [(b["cx"], b["cy"], np.sqrt(b["area"] / np.pi)) for b in blobs if b["circularity"] and b["circularity"] > 0.8]

    def radius(image, scale, coin, mode, width=5):
        cx, cy, r = (coin[0] + 0.5) * scale - 0.5, (coin[1] + 0.5) * scale - 0.5, coin[2] * scale
        t = CircleFinderTool(n_calipers=48, caliper_width=width, inlier_tol=1.0, polarity="light_to_dark",
                             r_comp=mode)
        res = t.run(image, AnnulusROI(cx, cy, max(r - 6 * max(scale, 0.7), 1), r + 6 * max(scale, 0.7)))
        return res["r"] / scale if res.success and res["n_used"] >= 30 else np.nan

    blurred = cv2.GaussianBlur(img, (0, 0), 1.5)
    rows: dict[str, list] = {"caliper dày 9 thay vì 1": [], "làm mờ thêm σ = 1.5 px": []}
    for c in found:
        rows["caliper dày 9 thay vì 1"].append([radius(img, 1, c, m, 9) - radius(img, 1, c, m, 1) for m in MODES])
        rows["làm mờ thêm σ = 1.5 px"].append([radius(blurred, 1, c, m) - radius(img, 1, c, m) for m in MODES])
    return {k: np.array(v) for k, v in rows.items()}


CASES = [
    ("1. Cỡ lỗ (mờ σ = 1, caliper dày 5)", [(f"r = {r}", dict(r=r)) for r in (6, 10, 15, 22, 40, 70)]),
    ("2. Độ mờ (r = 22)",
     [(f"Gauss σ = {b:g}", dict(blur=b)) for b in (0, 0.4, 0.7, 1.0, 1.5, 2.5)]
     + [(f"mất nét, đĩa bán kính {b:g}", dict(blur=b, kind="defocus")) for b in (1.5, 2, 3, 5)]
     + [("nhòe chuyển động 3 px", dict(blur=3, kind="motion")), ("ảnh bị làm nét", dict(kind="sharpen"))]),
    ("3. Tham số (r = 22, mờ σ = 1)",
     [(f"caliper dày {w}", dict(width=w)) for w in (1, 3, 9, 15)]
     + [(f"lọc σ = {s:g}", dict(sigma=s)) for s in (0, 0.5, 2)]
     + [("cung 120°", dict(span=120.0)), ("ROI lệch tâm 4 px", dict(off=4.0)), ("đĩa sáng, nền tối", dict(dark=False))]),
]
NOISES = (1, 3, 8, 15)
N_NOISE, N_PLATE = 40, 24


def plot(results, noise):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"none": "#C0392B", "arc": "#D68910", "arc_blur": "#1F6FB2"}
    names = {"none": "không bù (cũ)", "arc": "bù cung cong", "arc_blur": "bù cung cong + độ mờ"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    sets = [(axes[0], results["1"], [6, 10, 15, 22, 40, 70], "bán kính thật (px)", "Theo cỡ lỗ"),
            (axes[1], results["2"][:6], [0, 0.4, 0.7, 1.0, 1.5, 2.5], "độ mờ σ của ống kính (px)", "Theo độ mờ, r = 22")]
    for ax, rows, x, xlabel, title in sets:
        for j, m in enumerate(MODES):
            ax.plot(x, [row[j] for row in rows], "o-", color=colors[m], label=names[m], lw=2, ms=5)
        ax.set(xlabel=xlabel, ylabel="đo − thật (px)", title=title)
    for j, m in enumerate(MODES):
        axes[2].errorbar(np.array(NOISES) + 0.25 * (j - 1), noise[:, j, 0], yerr=noise[:, j, 1], fmt="o", capsize=4,
                         color=colors[m], label=names[m])
    axes[2].set(xlabel="nhiễu σ (mức xám)", ylabel="đo − thật (px)", title="Theo nhiễu, r = 22 (vạch = ±1σ độ lặp)")
    for ax in axes:
        ax.axhspan(-TARGET, TARGET, color="#2E9E4F", alpha=0.10, lw=0)
        ax.axhline(0, color="#555", lw=0.8)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "validate_radius.png", dpi=110)


def main() -> int:
    assert set(MODES) == set(R_COMPS)
    tasks = [dict(c, k=k) for _, rows in CASES for _, c in rows for k in range(4)]
    tasks += [dict(noise=n, k=k) for n in NOISES for k in range(N_NOISE)]
    with ProcessPoolExecutor() as ex:
        got = iter(ex.map(measure, tasks, chunksize=4))
        plate = np.array(list(ex.map(plate_task, range(N_PLATE))))
        results, worst = {}, 0.0
        head = f"{'':28s}{'không bù':>10s}{'cung':>10s}{'cung + mờ':>11s}"
        for title, rows in CASES:
            print(f"\n{title}: đo − thật (px)\n{head}")
            results[title[0]] = []
            for name, _ in rows:
                e = np.mean([next(got) for _ in range(4)], axis=0)
                results[title[0]].append(e)
                worst = max(worst, abs(e[2]))
                print(f"  {name:26s}{e[0]:+10.4f}{e[1]:+10.4f}{e[2]:+11.4f}")
        print(f"\n4. Nhiễu (r = 22, {N_NOISE} ảnh mỗi mức): lệch trung bình ± độ lặp σ")
        noise = []
        for n in NOISES:
            e = np.array([next(got) for _ in range(N_NOISE)])
            noise.append(np.column_stack([e.mean(0), e.std(0, ddof=1)]))
            print(f"  nhiễu {n:2d}: " + "   ".join(f"{m} {a:+.4f} ± {s:.4f}" for m, (a, s) in zip(MODES, noise[-1])))
    print(f"\n5. Tấm chi tiết, job buổi 12, {N_PLATE} tư thế × 2 lỗ")
    for j, m in enumerate(MODES):
        e = plate[:, j].ravel()
        print(f"  {m:9s} lệch {e.mean():+.4f}  độ lặp σ {e.std(ddof=1):.4f}  |lệch| lớn nhất {np.abs(e).max():.4f}")
    print("\n6. Đồng xu thật: r đổi bao nhiêu khi đổi cách đo (đúng ra phải là 0)")
    for name, d in coins().items():
        d = d[np.isfinite(d).all(axis=1)]
        print(f"  {name}: {len(d)} đồng xu, trung vị " + "   ".join(f"{m} {v:+.4f}" for m, v in zip(MODES, np.median(d, 0)))
              + "   | trung vị |đổi| " + " ".join(f"{v:.4f}" for v in np.median(np.abs(d), 0)))
    plot(results, np.array(noise))
    print(f"\nLệch lớn nhất khi bù đủ (mục 1–3): {worst:.4f} px. Hình: {OUT / 'validate_radius.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
