"""Kiểm chứng tool MTF/SFR (buổi 17) bằng cạnh giả lập biết trước MTF thật.

    1. GÓC NGHIÊNG   1° … 45°, bốn hướng, không nhiễu: sai số do chính thuật toán
    2. ĐỘ MỜ         ba kiểu cửa sổ LSF
    3. NHIỄU × ROI   độ lệch và độ lặp của MTF50 theo nhiễu và chiều dài cạnh
    4. ĐIỀU KIỆN SAI gamma, bão hòa, sáng không đều, nội suy ROI, méo hình: lệch bao nhiêu
    5. ẢNH THẬT      camera.png: làm mờ thêm σ biết trước, tỉ số hai SFR phải là Gauss đó

Chạy: python scripts/validate_mtf.py   (dưới 1 phút). Hình: output/validate_mtf/validate_mtf.png
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from synthetic import DARK, LIGHT, make_slanted_edge, slanted_edge_mtf               # noqa: E402

from vision_toolkit.core.roi import RectROI, RotatedRectROI                          # noqa: E402
from vision_toolkit.io.image_source import load_gray                                 # noqa: E402
from vision_toolkit.tools.mtf_sfr import FREQS, MtfSfrTool, crossing                 # noqa: E402

OUT = ROOT / "output" / "validate_mtf"
W, H = 160, 140
ROI80 = RectROI(40, 30, 80, 80)
BAND = FREQS <= 0.5


def clean(angle, blur) -> np.ndarray:
    return make_slanted_edge(angle, blur=blur, noise=0, width=W, height=H, dtype=np.uint16)


def err(img, angle, blur, roi=ROI80, **kw):
    """(MTF50 đo − thật, sai số lớn nhất của SFR tới Nyquist), hoặc None nếu tool từ chối đo."""
    r = MtfSfrTool(**kw).run(img, roi)
    if not r.success:
        return None
    t = slanted_edge_mtf(FREQS, blur, angle)
    m = np.nan if r["mtf50"] is None else r["mtf50"]
    return m - crossing(FREQS, t), float(np.abs(r["sfr"] - t)[BAND].max())


def angle_task(a):
    return a, err(clean(a, 1.0), a, 1.0)


def blur_task(s):
    img = clean(5, s)
    return s, crossing(FREQS, slanted_edge_mtf(FREQS, s, 5)), [err(img, 5, s, window=w) for w in ("tukey", "hamming")]


def noise_task(task):
    noise, length, n = task
    base = clean(5, 1.0) / 256.0
    rng = np.random.default_rng(int(noise * 100) + length)
    roi = RectROI(40, 70 - length // 2, 80, length)
    e, fail = [], 0
    for _ in range(n):
        x = err(np.clip(np.rint(base + rng.normal(0, noise, base.shape)), 0, 255).astype(np.uint8), 5, 1.0, roi)
        if x is None or np.isnan(x[0]):
            fail += 1
        else:
            e.append(x[0])
    return noise, length, float(np.mean(e)), float(np.std(e, ddof=1)), fail


def wrong_conditions():
    """Mỗi dòng: (tên, MTF50 lệch %, lệch SFR lớn nhất). Cạnh 5°, σ = 1."""
    img = clean(5, 1.0)
    t50 = crossing(FREQS, slanted_edge_mtf(FREQS, 1.0, 5))
    lin = (img / 256.0 - DARK) / (LIGHT - DARK)                  # 0..1
    u16 = lambda x: np.clip(np.rint(x * 256), 0, 65535).astype(np.uint16)
    xx = np.arange(W)[None, :] - W / 2
    rot = RotatedRectROI((W - 1) / 2, (H - 1) / 2, 60, 60, 5)
    # so với cách nội suy ảnh: lấy mẫu ROI nghiêng 0° đặt lệch nửa pixel (trường hợp nội suy làm mờ nhiều nhất)
    half = RotatedRectROI(80.0, 70.0, 81, 81, 0).sample(img[:, :])
    shifted = RotatedRectROI(80.5, 70.5, 81, 81, 0).sample(img)
    curved = _curved_edge()
    rows = [("đúng điều kiện", err(img, 5, 1.0)),
            ("ROI xoay 5°, pixel gốc", err(img, 5, 1.0, rot)),
            ("ảnh nội suy, không lệch pixel", err(u16(half / 256), 5, 1.0, RectROI(0, 0, 81, 81))),
            ("ảnh nội suy, lệch nửa pixel", err(u16(shifted / 256), 5, 1.0, RectROI(0, 0, 81, 81))),
            ("ảnh đã qua gamma 1/2.2", err(u16(255 * (0.05 + 0.9 * lin) ** (1 / 2.2)), 5, 1.0)),
            ("bão hòa vùng sáng 10 %", err(u16(np.minimum(img / 256.0, 184) * 255 / 184), 5, 1.0)),
            ("sáng thay đổi 10 % ngang ROI", err(u16(img / 256.0 * (1 + 0.1 * xx / 80)), 5, 1.0)),
            ("cạnh cong 1 px, bậc 1", err(curved, 5, 1.0)),
            ("cạnh cong 1 px, bậc 2", err(curved, 5, 1.0, edge_order=2))]
    return t50, [(n, None if e is None else e[0] / t50 * 100, None if e is None else e[1]) for n, e in rows]


def _curved_edge() -> np.ndarray:
    """Cạnh 5° bị ống kính méo cong đi 1 px ở giữa ROI 80 hàng."""
    ss = 8
    yy, xx = np.mgrid[0:H * ss, 0:W * ss].astype(np.float64)
    x, y = (xx + .5) / ss - .5 - (W - 1) / 2, (yy + .5) / ss - .5 - (H - 1) / 2
    t = np.deg2rad(5)
    d = x * np.cos(t) + y * np.sin(t) - (y / 40) ** 2
    c = cv2.GaussianBlur(np.clip(d * ss + .5, 0, 1), (0, 0), ss, borderType=cv2.BORDER_REPLICATE)
    c = c.reshape(H, ss, W, ss).mean(axis=(1, 3))
    return np.rint((DARK + (LIGHT - DARK) * c) * 256).astype(np.uint16)


def real_image():
    """Các cạnh áo khoác trong camera.png chọn vì hai bên khá phẳng và SFR không có đuôi nhiễu.

    Đây là phép thử gián tiếp: không ai biết MTF thật của ảnh này, chỉ biết phần mờ do ta thêm vào."""
    img = load_gray(ROOT / "samples/public/camera.png")
    rois = [RectROI(*r) for r in ((48, 112, 40, 40), (64, 112, 40, 40), (80, 96, 40, 40), (88, 96, 40, 40),
                                  (80, 80, 32, 60))]
    out = []
    for roi in rois:
        a = MtfSfrTool().run(img, roi)
        for s in (0.7, 1.0, 1.5):
            b = np.rint(cv2.GaussianBlur(img.astype(np.float64), (0, 0), s)).astype(np.uint8)
            b = MtfSfrTool().run(b, roi)
            m = (FREQS > 0) & (FREQS <= 0.25)
            out.append((roi, s, a["mtf50"], b["mtf50"], FREQS[m], (b["sfr"] / a["sfr"])[m],
                        np.exp(-2 * (np.pi * s * FREQS[m]) ** 2)))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    angles = [1, 2, 3, 5, 7, 10, 14.036, 18.435, 20, 26.565, 30, 40, 45, 95, 185, 275]
    blurs = [0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0]
    noises, lengths = [1, 2, 4, 8], [20, 40, 80, 120]
    with ProcessPoolExecutor() as ex:
        fa, fb = [ex.submit(angle_task, a) for a in angles], [ex.submit(blur_task, s) for s in blurs]
        fn = [ex.submit(noise_task, (n, ln, 60)) for n in noises for ln in lengths]
        fw, fr = ex.submit(wrong_conditions), ex.submit(real_image)
        A, B, N = ([f.result() for f in fs] for fs in (fa, fb, fn))
        (t50, wrong), real = fw.result(), fr.result()

    print("1. GÓC NGHIÊNG (σ = 1, không nhiễu)")
    for a, e in A:
        print(f"   {a:7.3f}°  " + ("tool từ chối đo" if e is None else f"MTF50 {e[0]:+.5f}   SFR lệch tối đa {e[1]:.4f}"))
    print("2. ĐỘ MỜ (5°)          tukey      hamming")
    for s, t, es in B:
        print(f"   σ {s:3.1f}  thật {t:.4f}  " + "  ".join(f"{e[0]:+.5f}" for e in es))
    print("3. NHIỄU × CHIỀU DÀI CẠNH (60 ảnh mỗi ô): lệch / σ lặp của MTF50, thật", f"{t50:.4f}")
    for n, ln, m, sd, fail in N:
        print(f"   nhiễu {n}  dài {ln:3d} px  {m:+.5f} / {sd:.5f}" + (f"   ({fail} ảnh không đo được)" if fail else ""))
    print("4. ĐIỀU KIỆN")
    for name, p, e in wrong:
        print(f"   {name:32s} " + ("tool từ chối đo" if p is None else f"MTF50 {p:+6.2f} %   SFR lệch tối đa {e:.4f}"))
    print("5. ẢNH THẬT: tỉ số SFR sau/trước khi làm mờ thêm σ, so với Gauss (f ≤ 0.25)")
    for roi, s, a, b, f, got, want in real:
        print(f"   ({roi.x:.0f},{roi.y:.0f}) σ {s}: MTF50 {a:.3f} → {b:.3f}, lệch tỉ số: TB {np.mean(np.abs(got - want)):.3f}"
              f"  tối đa {np.max(np.abs(got - want)):.3f}")
    try:
        plot(B, N, wrong, lengths, noises)
    except ImportError:
        print("(chưa cài matplotlib: bỏ qua hình)")


def plot(B, N, wrong, lengths, noises):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    s = [b[0] for b in B]
    for j, (n, c) in enumerate((("tukey (mặc định)", "#1F6FB2"), ("hamming", "#C0392B"))):
        ax[0].plot(s, [b[2][j][0] / b[1] * 100 for b in B], "o-", color=c, label=n)
    ax[0].axhline(0, color="#888", lw=1)
    ax[0].set(title="Không nhiễu: cửa sổ LSF ảnh hưởng ra sao", xlabel="độ mờ σ (px)", ylabel="MTF50 lệch (%)")
    ax[0].legend(frameon=False)
    for n, c in zip(noises, ("#9CC4E4", "#5B9BD0", "#1F6FB2", "#0B3C66")):
        ax[1].plot(lengths, [r[3] for r in N if r[0] == n], "o-", color=c, label=f"nhiễu {n} mức xám")
    ax[1].set(title="Độ lặp: cạnh dài hơn thì ổn định hơn", xlabel="chiều dài cạnh trong ROI (px)",
              ylabel="σ của MTF50 (cy/px)", xscale="log", yscale="log")
    ax[1].set_xticks(lengths, [str(x) for x in lengths])
    ax[1].minorticks_off()
    lo, hi = ax[1].get_ylim()
    ax[1].set_ylim(lo, hi * 2.2)                       # chừa chỗ phía trên cho chú thích, không đè lên đường
    ax[1].legend(frameon=False, ncols=2, loc="upper center", fontsize=9.5)
    rows = [w for w in wrong if w[1] is not None][::-1]
    ax[2].barh([w[0] for w in rows], [w[1] for w in rows], color=["#C0392B" if abs(w[1]) > 1 else "#2E9E4F" for w in rows])
    ax[2].axvline(0, color="#888", lw=1)
    span = max(abs(w[1]) for w in rows)
    for i, w in enumerate(rows):
        ax[2].text(w[1] + (0.03 if w[1] >= 0 else -0.03) * span, i, f"{w[1]:+.1f}", va="center",
                   ha="left" if w[1] >= 0 else "right")
    ax[2].set(title="Chụp hoặc xử lý sai điều kiện", xlabel="MTF50 lệch (%)", xlim=(-1.35 * span, 1.35 * span))
    fig.savefig(OUT / "validate_mtf.png", dpi=110)
    print("Đã lưu", OUT / "validate_mtf.png")


if __name__ == "__main__":
    main()
