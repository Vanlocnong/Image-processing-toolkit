"""Buổi 10 — kiểm chứng "ROI đi theo vật" trên ảnh thật công khai (coins.png, camera.png).

Ý tưởng (nền móng của Fixture, Giai đoạn 4):
    1. Đo trên ảnh gốc với ROI gốc  → kết quả A (tâm đồng xu, góc cạnh tòa nhà...)
    2. Dời + xoay CẢ ẢNH bằng một phép T đã biết (nội suy Lanczos) + nhiễu σ = 2
    3. Đo lại với ROI.transformed(T)  → kết quả B
    4. Nếu ROI đi theo vật đúng thì B = T(A): tâm = T.apply(A), góc = A + góc của T, bề rộng/bán kính không đổi.
       Đối chứng: giữ nguyên ROI cũ (không biến đổi) ⇒ đo hụt hoặc sai.

Chạy:  python scripts/validate_transform.py      (ảnh ra output/validate/)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # để import được tests.synthetic (editable install chỉ map vision_toolkit)
from tests.synthetic import rotate_about, to_uint8                                     # noqa: E402
from vision_toolkit.core import AnnulusROI, PolygonROI, RectROI, RotatedRectROI, Transform2D   # noqa: E402
from vision_toolkit.io.image_source import load_gray                                   # noqa: E402
from vision_toolkit.tools import BlobTool, CaliperTool, CircleFinderTool, LineFinderTool  # noqa: E402

PUBLIC = ROOT / "samples" / "public"
OUT = ROOT / "output" / "validate"
N = 24
NOISE = 2.0
BLUE, ORANGE, GREEN, RED, GRAY, INK = "#2563a8", "#B26A00", "#2E9E4F", "#C0392B", "#888888", "#222222"

COIN_ROI = AnnulusROI(213, 193, 14, 32)                               # đồng xu hàng 3, cột 4
BLOB_ROI = PolygonROI([(185, 168), (240, 163), (246, 220), (190, 226)])   # tứ giác lệch quanh đồng xu đó
LINE_ROI = RotatedRectROI(412, 150, 25, 50, 0)                        # cạnh trái tòa nhà cao, camera.png
CAL_ROI = RotatedRectROI(412, 150, 25, 20, 0)


def tools():
    circle = CircleFinderTool(n_calipers=36, inlier_tol=1.0)
    blob = BlobTool(threshold_mode="fixed", threshold=130, softness=60, min_area=300)
    line = LineFinderTool()
    cal = CaliperTool(max_edges=1)

    def m_circle(img, roi):
        r = circle.run(img, roi)
        return (r["cx"], r["cy"], r["r"]) if r.success else None

    def m_blob(img, roi):
        r = blob.run(img, roi)
        if not r.success or not r["blobs"]:
            return None
        b = r["blobs"][0]
        return b["cx"], b["cy"], b["area"]

    def m_line(img, roi):
        r = line.run(img, roi)
        return (*r["point"], r["angle_deg"]) if r.success else None

    def m_cal(img, roi):
        r = cal.run(img, roi)
        return (r["edges"][0]["x"], r["edges"][0]["y"]) if r.success and r["edges"] else None

    return {"CircleFinder (xu)": (m_circle, "coins", COIN_ROI), "Blob mềm, PolygonROI (xu)": (m_blob, "coins", BLOB_ROI),
            "LineFinder (tòa nhà)": (m_line, "cam", LINE_ROI), "Caliper (tòa nhà)": (m_cal, "cam", CAL_ROI)}


def errors(name, before, after, T):
    """Sai số vị trí (px) giữa kết quả sau và T(kết quả trước), cộng sai số đại lượng phụ."""
    if after is None:
        return None
    ex, ey = T.apply(before[0], before[1])
    if name.startswith("LineFinder"):
        # điểm trên đường thẳng có thể trượt dọc đường: đo khoảng cách VUÔNG GÓC tới đường mong đợi
        a = np.deg2rad(before[2] + T.angle_deg)
        n = np.array([-np.sin(a), np.cos(a)])
        pos = abs(np.dot([after[0] - ex, after[1] - ey], n))
        da = (after[2] - before[2] - T.angle_deg + 90) % 180 - 90
        return pos, da
    if name.startswith("Caliper"):
        # điểm cạnh nằm trên đường giữa ROI: cũng có thể trượt dọc cạnh ⇒ chỉ so theo trục quét (trục u của ROI)
        a = np.deg2rad(CAL_ROI.angle_deg + T.angle_deg)
        return abs(np.dot([after[0] - ex, after[1] - ey], [np.cos(a), np.sin(a)])), None
    pos = float(np.hypot(after[0] - ex, after[1] - ey))
    return pos, after[2] - before[2]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    imgs = {"coins": load_gray(PUBLIC / "coins.png"), "cam": load_gray(PUBLIC / "camera.png")}
    rng = np.random.default_rng(10)
    cases = [(rng.uniform(-45, 45), rng.uniform(-15, 15), rng.uniform(-15, 15)) for _ in range(N)]
    meas = tools()
    rows = {}
    for name, (f, key, roi) in meas.items():
        img = imgs[key]
        h, w = img.shape
        center = (w / 2, h / 2)
        before = f(img, roi)
        pos, extra, miss_fixed = [], [], 0
        for ang, dx, dy in cases:
            T = Transform2D(dx, dy) @ Transform2D.rotation_about(*center, ang)
            moved = to_uint8(rotate_about(img.astype(np.float64), ang, center, (dx, dy)), NOISE, seed=int(abs(ang) * 100))
            e = errors(name, before, f(moved, roi.transformed(T)), T)
            if e is None:
                pos.append(np.nan)
                continue
            pos.append(e[0])
            if e[1] is not None:
                extra.append(e[1])
            fixed = f(moved, roi)                        # đối chứng: ROI đứng yên
            ef = errors(name, before, fixed, T) if fixed is not None else None
            if ef is None or ef[0] > 1.0:
                miss_fixed += 1
        pos = np.array(pos)
        rows[name] = (pos, np.array(extra), miss_fixed)
        ex = f"  phụ: rms {np.sqrt(np.mean(np.square(extra))):.4f}" if extra else ""
        print(f"{name:28s} vị trí rms {np.sqrt(np.nanmean(pos ** 2)):.4f} px  max {np.nanmax(pos):.4f} px  "
              f"hụt {np.isnan(pos).sum()}/{N}{ex}   | ROI đứng yên: sai/hụt {miss_fixed}/{N}")

    # --- hình 1: sai số -----------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 4.6), facecolor="white")
    names = list(rows)
    for i, n in enumerate(names):
        p = rows[n][0]
        ax.scatter(np.full(len(p), i) + rng.uniform(-0.12, 0.12, len(p)), p, s=18, color=BLUE, alpha=0.7)
        ax.plot([i - 0.25, i + 0.25], [np.sqrt(np.nanmean(p ** 2))] * 2, color=ORANGE, lw=3)
        ax.text(i, -0.012, f"ROI đứng yên:\nsai/hụt {rows[n][2]}/{N}", ha="center", va="top", fontsize=9, color=RED)
    ax.set_xticks(range(len(names)), names, fontsize=10)
    ax.set_ylabel("|kết quả sau − T(kết quả trước)|  (px)")
    ax.set_ylim(-0.045, max(0.1, max(np.nanmax(r[0]) for r in rows.values()) * 1.15))
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_title(f"{N} phép dời ±15 px + xoay ±45° (Lanczos, nhiễu σ {NOISE:g}): ROI.transformed(T) đo đúng chỗ "
                 f"trên vật  (vạch cam = RMS)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "transform_errors.png", dpi=130)

    # --- hình 2: minh họa một trường hợp ------------------------------------------------------------
    ang, dx, dy = 30.0, 12.0, -8.0
    img = imgs["coins"]
    center = (img.shape[1] / 2, img.shape[0] / 2)
    T = Transform2D(dx, dy) @ Transform2D.rotation_about(*center, ang)
    moved = to_uint8(rotate_about(img.astype(np.float64), ang, center, (dx, dy)), NOISE)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), facecolor="white")
    for a, im, title in ((axs[0], img, "Ảnh gốc: ROI gốc"),
                         (axs[1], moved, f"Ảnh dời ({dx:g}, {dy:g}) px + xoay {ang:g}°: ROI.transformed(T)")):
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a.set_title(title, fontsize=11)
        a.axis("off")
    for a, t, col in ((axs[0], Transform2D(), ORANGE), (axs[1], T, GREEN)):
        c = COIN_ROI.transformed(t)
        for r in (c.r_inner, c.r_outer):
            th = np.linspace(0, 2 * np.pi, 120)
            a.plot(c.cx + r * np.cos(th), c.cy + r * np.sin(th), color=col, lw=1.5)
        p = np.array(BLOB_ROI.transformed(t).points)
        a.fill(p[:, 0], p[:, 1], fill=False, ec=BLUE, lw=1.5, ls="--")
        res = CircleFinderTool(n_calipers=36, inlier_tol=1.0).run(img if t == Transform2D() else moved, c)
        a.plot(res["cx"], res["cy"], "+", color=RED, ms=12, mew=2)
    # ROI cũ (đứng yên) trên ảnh mới: lệch khỏi đồng xu
    for r in (COIN_ROI.r_inner, COIN_ROI.r_outer):
        th = np.linspace(0, 2 * np.pi, 120)
        axs[1].plot(COIN_ROI.cx + r * np.cos(th), COIN_ROI.cy + r * np.sin(th), color=RED, lw=1, ls=":")
    axs[1].text(5, 295, "chấm đỏ: ROI cũ đứng yên (lệch khỏi xu)", color=RED, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "transform_example.png", dpi=130)
    print("Đã ghi", OUT / "transform_errors.png", "và", OUT / "transform_example.png")


if __name__ == "__main__":
    main()
