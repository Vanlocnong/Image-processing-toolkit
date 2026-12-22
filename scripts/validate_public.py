"""Buổi 7: kiểm chứng các tool trên ẢNH THẬT công khai (samples/public), không dùng dữ liệu công ty.

Ảnh thật không có ground truth tuyệt đối (không ai biết tâm đồng xu "thật" ở đâu tới 0.01 px).
Nên đo hai thứ có ground truth:
  1. Độ chính xác dịch chuyển: dịch ảnh thật một lượng (dx, dy) biết trước bằng pha Fourier, thêm nhiễu,
     đo lại ⇒ (vị trí sau − vị trí trước) phải bằng (dx, dy). Sai số = độ chính xác subpixel của tool.
  2. Độ lặp lại (repeatability): cùng ảnh, 20 lần nhiễu khác nhau ⇒ độ lệch chuẩn của số đo
     (giống phần "repeatability" của GR&R ngoài nhà máy).
Cộng thêm hai bài học chỉ ảnh thật mới lộ ra: nền sáng không đều (coins) và độ sáng thay đổi (NCC vs SSD).

Chạy từ thư mục dự án:  python scripts/validate_public.py
Lưu hình vào output/validate/ và in bảng kết quả.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.finder_demo import BLUE, GRAY, INK, MUTED, draw_result      # noqa: E402  (cùng style)
from tests.synthetic import fourier_shift, to_uint8                       # noqa: E402
from vision_toolkit.core import RectROI                                   # noqa: E402
from vision_toolkit.core.roi import AnnulusROI                            # noqa: E402
from vision_toolkit.io.image_source import load_gray                      # noqa: E402
from vision_toolkit.tools import BlobTool, CaliperTool, CircleFinderTool, LineFinderTool, PatternMatchTool  # noqa: E402
from vision_toolkit.tools.pattern_match import ncc_map, train_template   # noqa: E402

PUBLIC = ROOT / "samples" / "public"
OUT = ROOT / "output" / "validate"
ORANGE, GREEN, RED = "#B26A00", "#2E9E4F", "#C0392B"
NOISE = 2.0          # nhiễu Gauss σ (mức xám) thêm vào mỗi ảnh dịch
N_SHIFTS = 20
N_REPEAT = 20

# Vùng dạy mẫu trên camera.png: mặt + máy quay (nhiều chi tiết theo cả hai hướng).
TEMPLATE_ROI = RectROI(240, 100, 80, 64)
SEARCH_ROI = RectROI(180, 50, 200, 170)


# ----------------------------------------------------------------------------------------------------
# Mỗi "phép đo" là một hàm ảnh → (x, y) hoặc (x,) để so dịch chuyển.
# ----------------------------------------------------------------------------------------------------

def measurements(cam: np.ndarray, coins: np.ndarray, fit: str = "gauss") -> dict:
    """fit = cách fit đỉnh của Caliper và hai Finder (buổi 14)."""
    tpl = train_template(cam, TEMPLATE_ROI)
    pm = PatternMatchTool(tpl)
    circle = CircleFinderTool(n_calipers=36, subpixel=fit)                     # inlier_tol mặc định 0.5 px
    circle_tol1 = CircleFinderTool(n_calipers=36, inlier_tol=1.0, subpixel=fit)
    coin_roi = AnnulusROI(213, 193, 14, 32)                       # đồng xu hàng 3, cột 4
    blob_roi = RectROI(180, 160, 66, 66)
    blob_hard = BlobTool(polarity="light", threshold_mode="fixed", threshold=130, min_area=300)
    blob_soft = BlobTool(polarity="light", threshold_mode="fixed", threshold=130, softness=60, min_area=300)
    line = LineFinderTool(subpixel=fit)
    line_roi = RectROI(400, 125, 25, 50)                          # cạnh trái tòa nhà cao, camera.png
    cal = CaliperTool(max_edges=1, subpixel=fit)
    cal_roi = RectROI(400, 140, 25, 20)

    def pm_xy(img):
        m = pm.run(img, SEARCH_ROI)["matches"][0]
        return m["x"], m["y"]

    def circle_xy(tool):
        def f(img):
            r = tool.run(img, coin_roi)
            return r["cx"], r["cy"]
        return f

    def blob_xy(tool):
        def f(img):
            b = tool.run(img, blob_roi)["blobs"][0]
            return b["cx"], b["cy"]
        return f

    def line_x(img):
        r = line.run(img, line_roi)
        (px, py), (dx, dy) = r["point"], r["direction"]
        return (px + (150 - py) * dx / dy,)                       # x của đường tại y = 150

    def cal_x(img):
        return (cal.run(img, cal_roi)["edges"][0]["pos"],)

    return {
        "PatternMatch (camera)": (pm_xy, cam),
        "CircleFinder tol 0.5 (xu)": (circle_xy(circle), coins),
        "CircleFinder tol 1.0 (xu)": (circle_xy(circle_tol1), coins),
        "Blob cứng (đồng xu)": (blob_xy(blob_hard), coins),
        "Blob mềm (đồng xu)": (blob_xy(blob_soft), coins),
        "LineFinder (tòa nhà)": (line_x, cam),
        "Caliper (tòa nhà)": (cal_x, cam),
    }


def shift_errors(f, img, rng) -> np.ndarray:
    """Sai số (đo − đúng) của dịch chuyển, mỗi hàng một lần dịch. Dùng ảnh gốc làm mốc (không nhiễu)."""
    base = np.array(f(img), np.float64)
    errs = []
    for k in range(N_SHIFTS):
        dx, dy = rng.uniform(-1.5, 1.5, 2)
        moved = to_uint8(fourier_shift(img, dx, dy), NOISE, seed=k)
        got = np.array(f(moved), np.float64) - base
        errs.append(got - np.array([dx, dy])[:len(got)])
    return np.array(errs)


def repeatability(f, img) -> np.ndarray:
    """Độ lệch chuẩn của số đo khi chỉ có nhiễu thay đổi (ảnh đứng yên)."""
    vals = np.array([f(to_uint8(img.astype(np.float64), NOISE, seed=100 + k)) for k in range(N_REPEAT)])
    return vals.std(axis=0, ddof=1)


# ----------------------------------------------------------------------------------------------------

def pattern_subpixel_curve(cam: np.ndarray):
    """Sai số PatternMatch theo phần lẻ của dịch chuyển (không nhiễu): lộ ra "pixel locking"."""
    tpl = train_template(cam, TEMPLATE_ROI)
    fr = np.arange(0, 1.0001, 0.05)
    curves = {}
    for mode in ("parabola", "quad2d"):
        tool = PatternMatchTool(tpl, subpixel=mode)
        e = []
        for d in fr:
            img = to_uint8(fourier_shift(cam, d, 0.3))
            m = tool.run(img, SEARCH_ROI)["matches"][0]
            e.append(m["x"] - (TEMPLATE_ROI.x + 39.5) - d)
        curves[mode] = np.array(e)
    return fr, curves


def ncc_vs_ssd(cam: np.ndarray):
    """Ảnh tối đi một nửa (đèn yếu). SSD tìm sai chỗ, NCC vẫn đúng."""
    roi = RectROI(260, 300, 60, 60)                               # khớp chân máy ảnh
    tpl = train_template(cam, roi).astype(np.float32)
    dark = (0.5 * cam.astype(np.float32))
    ssd = cv2.matchTemplate(dark, tpl, cv2.TM_SQDIFF)
    ncc = ncc_map(dark, tpl)
    return roi, dark, ssd, ncc


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cam = load_gray(PUBLIC / "camera.png")
    coins = load_gray(PUBLIC / "coins.png")
    rng = np.random.default_rng(7)

    # ---- 1 + 2: bảng sai số dịch chuyển và độ lặp lại
    rows = []
    print(f"{'Tool':26s} {'RMS sai số dịch (px)':>22s} {'max |sai số|':>13s} {'lặp lại σ (px)':>15s}")
    for name, (f, img) in measurements(cam, coins).items():
        e = shift_errors(f, img, rng)
        rms = float(np.sqrt((e ** 2).mean()))
        mx = float(np.abs(e).max())
        rep = float(repeatability(f, img).max())
        rows.append((name, rms, mx, rep))
        print(f"{name:26s} {rms:22.4f} {mx:13.4f} {rep:15.4f}")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    names = [r[0] for r in rows]
    y = np.arange(len(rows))
    ax.barh(y - 0.2, [r[1] for r in rows], 0.38, color=BLUE, label="RMS sai số dịch chuyển")
    ax.barh(y + 0.2, [r[2] for r in rows], 0.38, color=GRAY, label="max |sai số|")
    for i, r in enumerate(rows):
        ax.text(r[2] + 0.003, i + 0.2, f"{r[2]:.3f}", va="center", fontsize=9, color=MUTED)
        ax.text(r[1] + 0.003, i - 0.2, f"{r[1]:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.axvline(0.05, color=ORANGE, ls="--", lw=1)
    ax.text(0.051, len(rows) - 0.45, "mục tiêu 0.05 px", color=ORANGE, fontsize=9)
    ax.set_xlabel("px")
    ax.set_title(f"Ảnh thật dịch (dx, dy) ∈ [−1.5, 1.5] px biết trước, nhiễu σ = {NOISE:g}, {N_SHIFTS} lần",
                 fontsize=11)
    ax.legend(loc="lower right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "shift_errors.png", dpi=130)
    plt.close(fig)

    # ---- PatternMatch: sai số theo phần lẻ (pixel locking)
    fr, curves = pattern_subpixel_curve(cam)
    for mode, e in curves.items():
        print(f"PatternMatch {mode:8s}: sai số theo phần lẻ, max |e| = {np.abs(e).max():.4f} px")
    tpl = train_template(cam, TEMPLATE_ROI)
    r = PatternMatchTool(tpl).run(cam, SEARCH_ROI)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    draw_result(a1, cam, r, f"Mẫu 80×64 (khung) tìm trong ROI 200×170 · score {r['matches'][0]['score']:.3f}",
                zoom=(150, 410, 30, 240))
    a1.plot([SEARCH_ROI.x - .5, SEARCH_ROI.x + SEARCH_ROI.width - .5, SEARCH_ROI.x + SEARCH_ROI.width - .5,
             SEARCH_ROI.x - .5, SEARCH_ROI.x - .5],
            [SEARCH_ROI.y - .5, SEARCH_ROI.y - .5, SEARCH_ROI.y + SEARCH_ROI.height - .5,
             SEARCH_ROI.y + SEARCH_ROI.height - .5, SEARCH_ROI.y - .5], color=ORANGE, lw=1, ls="--")
    a2.axhline(0, color=GRAY, lw=0.8)
    a2.plot(fr, curves["parabola"], "o-", color=GRAY, ms=4, label="parabol 1D theo x, y riêng")
    a2.plot(fr, curves["quad2d"], "o-", color=BLUE, ms=4, label="mặt bậc hai 3×3 (quad2d)")
    a2.set_xlabel("phần lẻ của dịch chuyển dx (px)")
    a2.set_ylabel("sai số x (px)")
    a2.set_title("Sai số subpixel theo phần lẻ: hình chữ S = \"pixel locking\"", fontsize=11)
    a2.legend(frameon=False)
    for s in ("top", "right"):
        a2.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "pattern_subpixel.png", dpi=130)
    plt.close(fig)

    # ---- NCC vs SSD khi ảnh tối đi một nửa
    roi, dark, ssd, ncc = ncc_vs_ssd(cam)
    s_loc = np.unravel_index(np.argmin(ssd), ssd.shape)
    n_loc = np.unravel_index(np.argmax(ncc), ncc.shape)
    print(f"Ảnh tối 50 %: SSD chọn (u, v) = ({s_loc[1]}, {s_loc[0]}), NCC chọn ({n_loc[1]}, {n_loc[0]}), "
          f"đúng ({roi.x:.0f}, {roi.y:.0f}); điểm NCC tại chỗ đúng = {ncc[n_loc]:.4f}")
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.7))
    axs[0].imshow(dark, cmap="gray", vmin=0, vmax=255)
    axs[0].set_title("Ảnh tìm: tối đi 50 % (đèn yếu)", fontsize=11)
    for ax, (v, u), c, lab in ((axs[0], s_loc, RED, "SSD"), (axs[0], n_loc, GREEN, "NCC")):
        ax.add_patch(plt.Rectangle((u - .5, v - .5), 60, 60, fill=False, ec=c, lw=2))
        ax.text(u, v - 6, lab, color=c, fontsize=11, weight="bold")
    axs[1].imshow(-ssd, cmap="magma")
    axs[1].set_title("SSD (đảo dấu: sáng = giống): đỉnh ở vùng tối", fontsize=11)
    axs[2].imshow(ncc, cmap="magma", vmin=-1, vmax=1)
    axs[2].set_title(f"NCC: đỉnh nhọn đúng chỗ, điểm {ncc[n_loc]:.3f}", fontsize=11)
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "ncc_vs_ssd.png", dpi=130)
    plt.close(fig)

    # ---- Blob trên coins: Otsu toàn ảnh vs nền được làm phẳng
    otsu = BlobTool(polarity="light", min_area=300).run(coins)
    bg = cv2.morphologyEx(coins, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
    flat = cv2.subtract(coins, bg)
    fixed = BlobTool(polarity="light", min_area=300).run(flat)
    big = max(b["area"] for b in otsu["blobs"])
    print(f"coins Otsu toàn ảnh: t = {otsu['threshold']:g}, {otsu['count']} blob (blob lớn nhất {big:.0f} px² "
          f"= nền sáng góc trên dính đồng xu) · sau làm phẳng nền: t = {fixed['threshold']:g}, {fixed['count']} blob")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    draw_result(a1, coins, otsu, f"Otsu toàn ảnh: đếm {otsu['count']} (= 24!) nhưng sai: 1 blob là nền",
                zoom=(-0.5, 383.5, -0.5, 302.5))
    draw_result(a2, flat, fixed, f"Trừ nền (opening 61×61) rồi Otsu: {fixed['count']} đồng xu, tách đúng",
                zoom=(-0.5, 383.5, -0.5, 302.5))
    fig.tight_layout()
    fig.savefig(OUT / "coins_background.png", dpi=130)
    plt.close(fig)
    print(f"Đã lưu hình vào {OUT}")


if __name__ == "__main__":
    main()
