"""Buổi 14 — fit đỉnh gradient bằng "gauss" (parabol trên ln|g|) có thật sự tốt hơn "parabola" không?

Bảy phép thử, luôn chạy CẢ HAI cách trên cùng dữ liệu:
    1. ĐỘ NÉT      cạnh mờ Gauss, không nhiễu, σ mờ 0 … 2.5 px: sai số lớn nhất theo phần lẻ của vị trí cạnh
    2. HÌNH DẠNG   cạnh KHÔNG giống Gauss: nhòe chuyển động, mất nét, vệt một phía, ảnh bị làm nét (sharpen)
    3. NHIỄU       RMS khi nhiễu tăng dần (ln có khuếch đại nhiễu không?)
    4. ẢNH THẬT    samples/public dịch một lượng biết trước (như scripts/validate_public.py)
    5. CẠNH THẬT   hàng trăm cạnh tự chọn trên hai ảnh đó: ở độ nét gốc, và khi ép nét hơn bằng gộp pixel
    6. RÃNH + LỖ   bề rộng rãnh 23.5 … 24.5 px và tâm / bán kính lỗ, đo như job của buổi 12
    7. BÁN KÍNH    vì sao CircleFinder đo lỗ nhỏ hơn thật: tách phần do cung cong, do độ mờ, do cách fit

Chạy:  python scripts/validate_subpixel.py       (khoảng 1 phút; ảnh ra output/validate/)
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_gauge, validate_public                                   # noqa: E402
from tests.synthetic import PLATE, _right_of, fourier_shift, make_blobs, make_plate, plate_to_image                # noqa: E402
from vision_toolkit.core.roi import AnnulusROI                                        # noqa: E402
from vision_toolkit.io.image_source import load_gray                                  # noqa: E402
from vision_toolkit.tools.caliper import DARK_TO_LIGHT, PEAK_FITS, edge_contrast, find_peaks, gradient  # noqa: E402
from vision_toolkit.tools.circle_line_fit import CircleFinderTool                     # noqa: E402

OUT = ROOT / "output" / "validate"
FITS = ("parabola", "gauss")
AMP, BASE, N = 160.0, 40.0, 61
FRACS = np.linspace(-0.5, 0.5, 41)
BLURS = (0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0, 2.5)
WIDTHS = np.round(np.arange(23.5, 24.501, 0.1), 3)
N_EACH = 40


def mtf50(blur: float) -> float:
    """Tần số (chu kỳ/pixel) mà MTF = 0.5, gồm mờ Gauss của ống kính × khẩu độ pixel (sinc)."""
    f = np.linspace(0, 2, 20001)
    m = np.exp(-2 * (np.pi * blur * f) ** 2) * np.sinc(f)
    return float(f[np.argmax(m < 0.5)])


def locate(profile: np.ndarray, sigma: float, fit: str) -> float:
    """Đúng các bước của CaliperTool trên một profile có sẵn; lấy cạnh tối→sáng mạnh nhất."""
    g = gradient(profile, sigma)
    i = max(find_peaks(g, DARK_TO_LIGHT, 10.0), key=lambda k: g[k])
    return i + PEAK_FITS[fit](g[i - 1], g[i], g[i + 1])


# --- 1 + 3: cạnh mờ Gauss ---------------------------------------------------------------------------

def blur_errors(blur: float, sigma: float) -> dict:
    out = {f: [] for f in FITS}
    for d in FRACS:
        p = BASE + AMP * _right_of(30 + d, N, blur)
        for f in FITS:
            out[f].append(locate(p, sigma, f) - 30 - d)
    return {f: np.array(v) for f, v in out.items()}


def noise_rms(blur: float, noise: float, n: int = 1500) -> dict:
    """noise = σ của PROFILE (đã trung bình các hàng), không phải của ảnh. Hai cách fit nhận cùng một nhiễu."""
    rng = np.random.default_rng(14)
    out = {f: [] for f in FITS}
    for _ in range(n):
        x = 30 + rng.uniform(-0.5, 0.5)
        p = BASE + AMP * _right_of(x, N, blur) + rng.normal(0, noise, N)
        for f in FITS:
            out[f].append(locate(p, 1.0, f) - x)
    return {f: float(np.sqrt(np.mean(np.square(v)))) for f, v in out.items()}


# --- 2: cạnh không giống Gauss ------------------------------------------------------------------------

SS = 200                                                 # điểm con mỗi pixel


def _kernels() -> dict:
    """Đáp ứng đường (LSF) trên lưới mịn, đã gồm khẩu độ pixel."""
    t = np.arange(-10 * SS, 10 * SS + 1) / SS
    gauss = lambda s: np.exp(-t ** 2 / (2 * s * s))
    box = lambda w: (np.abs(t) <= w / 2).astype(float)
    disc = np.sqrt(np.maximum(1 - (t / 2.0) ** 2, 0))      # đĩa mất nét bán kính 2 px chiếu xuống một chiều
    tail = np.where(t >= 0, np.exp(-np.maximum(t, 0) / 1.0), 0.0)

    def conv(*ks):
        out = ks[0] / ks[0].sum()
        for k in ks[1:]:
            out = np.convolve(out, k / k.sum(), mode="same")
        return out
    k = {"Gauss σ 0.7 (mốc)": conv(gauss(0.7), box(1)),
         "Nhòe chuyển động 3 px": conv(gauss(0.5), box(3), box(1)),
         "Mất nét, đĩa r = 2 px": conv(gauss(0.5), disc, box(1)),
         "Vệt sáng một phía": conv(gauss(0.6), tail, box(1))}
    base = conv(gauss(0.7), box(1))
    k["Bị làm nét (sharpen)"] = 2.0 * base - conv(base, gauss(1.0))
    return k


def shape_errors(kernel: np.ndarray, sigma: float = 1.0) -> dict:
    """Sai số theo phần lẻ, đã trừ trung bình: vệt một phía dời đỉnh thật một lượng CỐ ĐỊNH ở cả hai cách,
    đó là đặc điểm của cạnh, không phải lỗi fit. Phần đổi theo phần lẻ mới là lỗi fit."""
    edge = np.cumsum(kernel)
    t = np.arange(-10 * SS, 10 * SS + 1) / SS
    out = {f: [] for f in FITS}
    for d in FRACS:
        p = BASE + AMP * np.interp(np.arange(N) - 30 - d, t, edge, left=0, right=edge[-1])
        for f in FITS:
            out[f].append(locate(p, sigma, f) - 30 - d)
    return {f: np.array(v) - np.mean(v) for f, v in out.items()}


# --- 4: ảnh thật ---------------------------------------------------------------------------------------

def public_row(task):
    name, fit = task
    cv2.setNumThreads(1)
    cam, coins = (load_gray(validate_public.PUBLIC / f) for f in ("camera.png", "coins.png"))
    f, img = validate_public.measurements(cam, coins, fit)[name]
    e = validate_public.shift_errors(f, img, np.random.default_rng(7))
    return float(np.sqrt((e ** 2).mean())), float(np.abs(e).max()), float(validate_public.repeatability(f, img).max())


# --- 5: nhiều cạnh thật ------------------------------------------------------------------------------------
#
# Một ROI duy nhất (cạnh tòa nhà ở phép thử 4) không đủ để kết luận: cạnh đó có một đường tối rộng 1 px, không phải
# bậc thang. Nên lấy MỌI cửa sổ có đúng một cạnh mạnh, dịch ảnh, đo độ lệch chuẩn của (vị trí đo − lượng dịch).
# Dùng độ lệch chuẩn để vị trí mốc (không ai biết chính xác) không lẫn vào kết quả.

WIN_H, WIN_W = 8, 21


def frames_fourier(img):
    """Độ nét gốc của ảnh. Dịch Fourier làm cạnh quá nét nổi gợn, nên cần thêm frames_bin để đối chứng."""
    d = np.arange(0, 1, 0.1)
    return [fourier_shift(img, k, 0) for k in d], d


def frames_bin(img, k):
    """Dịch NGUYÊN j px rồi gộp k×k pixel thành 1: lượng dịch đúng j/k px, không nội suy, không gợn.
    Đổi lại ảnh nét gấp k lần ảnh gốc (thường quá nét so với ống kính thật)."""
    out = []
    for j in range(k):
        m = np.roll(img, j, axis=1)
        h, w = (n - n % k for n in m.shape)
        out.append(m[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3)))
    return out, np.arange(k) / k


def real_edge_spread(frames, shifts, rows: int) -> np.ndarray:
    """(số cạnh, 2): độ lệch chuẩn của sai số khi cạnh trôi qua các phần lẻ, cột theo FITS."""
    frames = [np.clip(np.rint(f), 0, 255) for f in frames]
    h, w = frames[0].shape
    out = []
    for y in range(4, h - rows - 4, rows):
        for x in range(4, w - WIN_W - 4, WIN_W // 2):
            g = gradient(frames[0][y:y + rows, x:x + WIN_W].mean(axis=0), 1.0)
            peaks = find_peaks(g, "any", 8.0)
            if not peaks:
                continue
            i = max(peaks, key=lambda k: abs(g[k]))
            if (abs(i - WIN_W // 2) > WIN_W // 4 or edge_contrast(g, i) < 30
                    or any(abs(g[k]) > 0.25 * abs(g[i]) for k in peaks if k != i)):
                continue                                        # không có đúng một cạnh mạnh ở giữa cửa sổ
            err = {f: [] for f in FITS}
            for im, d in zip(frames, shifts):
                g = gradient(im[y:y + rows, x:x + WIN_W].mean(axis=0), 1.0)
                near = [k for k in find_peaks(g, "any", 8.0) if abs(k - i - d) <= 1.2]
                if not near:
                    break
                k = max(near, key=lambda k: abs(g[k]))
                for f in FITS:
                    err[f].append(k + PEAK_FITS[f](g[k - 1], g[k], g[k + 1]) - d)
            else:
                out.append([np.std(err[f]) for f in FITS])
    return np.array(out).reshape(-1, 2)


def real_edges():
    imgs = [load_gray(validate_public.PUBLIC / f).astype(np.float64) for f in ("camera.png", "coins.png")]
    imgs = [im for a in imgs for im in (a, a.T)]                 # cạnh dọc và cạnh ngang
    yield "độ nét gốc (dịch Fourier)", np.vstack([real_edge_spread(*frames_fourier(im), WIN_H) for im in imgs])
    for k in (2, 3, 4):
        yield f"ép nét {k} lần (gộp {k}×{k})", np.vstack([real_edge_spread(*frames_bin(im, k), 4) for im in imgs])


# --- 6: rãnh + lỗ --------------------------------------------------------------------------------------

def slot(task):
    w, seed, fit = task
    validate_gauge._pipe.step("be_rong_ranh").tool.set_params(subpixel=fit)
    return validate_gauge.measure_width((w, seed))


def hole(task):
    """Lỗ trái của tấm, tâm lẻ ngẫu nhiên. Trả về (lệch tâm x, lệch tâm y, lệch bán kính)."""
    seed, fit = task
    rng = np.random.default_rng(seed)
    x, y = 60 + rng.uniform(-0.5, 0.5, 2)
    dx, dy = plate_to_image((0, 0, 0), *PLATE["holes"][0])
    img = make_plate((x - dx, y - dy, 0), width=120, height=120, seed=seed)
    r = PLATE["hole_r"]
    res = CircleFinderTool(polarity=DARK_TO_LIGHT, inlier_tol=1.0, subpixel=fit, r_comp="none").run(img, AnnulusROI(x, y, r - 10, r + 12))
    return res["cx"] - x, res["cy"] - y, res["r"] - r


# --- 7: vì sao bán kính lệch ------------------------------------------------------------------------------

def radius_bias(r: float, width: int, fit: str) -> float:
    """Lỗ tối bán kính r, không nhiễu (uint16), trung bình 4 vị trí lẻ."""
    e = []
    for k in range(4):
        x, y = 60 + 0.13 * k, 60 - 0.21 * k
        img = make_blobs([{"kind": "disc", "cx": x, "cy": y, "r": r}], width=120, height=120, noise=0,
                         dark_on_light=True, dtype=np.uint16)
        t = CircleFinderTool(n_calipers=72, caliper_width=width, inlier_tol=1.0, contrast_threshold=2000, subpixel=fit,
                             r_comp="none")
        e.append(t.run(img, AnnulusROI(x, y, r - 10, r + 12))["r"] - r)
    return float(np.mean(e))


def radius_model(r: float, width: int, blur: float = 1.0) -> tuple[float, float]:
    """Dự đoán: (phần do trung bình `width` hàng trên cung cong, phần do mờ 2D trên cạnh cong).

    Hàng cách tia t px gặp cung tròn ở r − t²/2r ⇒ trung bình lùi vào mean(t²)/2r.
    Mờ 2D σ kéo điểm dốc nhất của cạnh cong vào σ²/2r; σ² gồm ống kính + pixel (1/12) + nội suy (1/12).
    """
    t = np.arange(width) - (width - 1) / 2
    return -float(np.mean(t ** 2)) / (2 * r), -(blur ** 2 + 1 / 6) / (2 * r)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    peak = lambda e: float(np.abs(e).max())

    print("1. Độ nét, không nhiễu: |sai số| lớn nhất (px)")
    print(f"{'σ mờ':>6s} {'MTF50':>7s} | {'lọc σ=1: parabola':>18s} {'gauss':>8s} | {'tắt lọc: parabola':>18s} {'gauss':>8s}")
    sharp = {s: {f: [] for f in FITS} for s in (1.0, 0.0)}
    for b in BLURS:
        for s in sharp:
            e = blur_errors(b, s)
            for f in FITS:
                sharp[s][f].append(peak(e[f]))
        print(f"{b:6.2f} {mtf50(b):7.3f} | {sharp[1.0]['parabola'][-1]:18.4f} {sharp[1.0]['gauss'][-1]:8.4f} | "
              f"{sharp[0.0]['parabola'][-1]:18.4f} {sharp[0.0]['gauss'][-1]:8.4f}")

    print("\n2. Cạnh không giống Gauss, lọc σ=1: |sai số đổi theo phần lẻ| lớn nhất (px)")
    shapes = {k: shape_errors(v) for k, v in _kernels().items()}
    for k, e in shapes.items():
        print(f"  {k:26s} parabola {peak(e['parabola']):.4f}   gauss {peak(e['gauss']):.4f}")

    print("\n3. Nhiễu trên profile (cạnh σ mờ 0.7, chênh 160 mức): RMS (px)")
    noises = (0.1, 0.3, 1.0, 3.0, 6.0, 10.0)
    noise = [noise_rms(0.7, s) for s in noises]
    for s, r in zip(noises, noise):
        print(f"  σ {s:4.1f}   parabola {r['parabola']:.4f}   gauss {r['gauss']:.4f}")

    names = [n for n in validate_public.measurements(*(load_gray(validate_public.PUBLIC / f)
                                                       for f in ("camera.png", "coins.png"))) if "Finder" in n or "Caliper" in n]
    with ProcessPoolExecutor(max_workers=os.cpu_count(), initializer=validate_gauge._init) as ex:
        pub_tasks = [(n, f) for n in names for f in FITS]
        pub = dict(zip(pub_tasks, ex.map(public_row, pub_tasks)))
        sw = [(float(w), 10000 + 1000 * j + i, f) for f in FITS for j, w in enumerate(WIDTHS) for i in range(N_EACH)]
        widths = np.array(list(ex.map(slot, sw, chunksize=20))).reshape(2, len(WIDTHS), N_EACH)
        holes = np.array(list(ex.map(hole, [(s, f) for f in FITS for s in range(60)], chunksize=10))).reshape(2, 60, 3)

    print("\n4. Ảnh thật dịch biết trước (px)")
    for n in names:
        print(f"  {n:26s}" + "".join(f"  {f}: RMS {pub[n, f][0]:.4f} max {pub[n, f][1]:.4f} σ lặp {pub[n, f][2]:.4f}" for f in FITS))

    print("\n5. Mọi cạnh thật tìm được: độ lệch chuẩn của sai số theo phần lẻ (px)")
    for label, e in real_edges():
        med, p90 = np.median(e, axis=0), np.percentile(e, 90, axis=0)
        print(f"  {label:28s} {len(e):4d} cạnh" + "".join(f"   {f}: trung vị {med[k]:.4f} p90 {p90[k]:.4f}" for k, f in enumerate(FITS))
              + f"   gauss tốt hơn ở {np.mean(e[:, 1] < e[:, 0]) * 100:.0f} % số cạnh")

    print("\n6. Rãnh: lệch trung bình, σ, số lần ĐẠT với dung sai 24 ± 0.10")
    for j, w in enumerate(WIDTHS):
        print(f"  thật {w:5.2f}" + "".join(f"   {f}: {widths[k, j].mean() - w:+.4f} σ {widths[k, j].std(ddof=1):.4f} "
                                          f"ĐẠT {(np.abs(widths[k, j] - 24) <= 0.1).sum():2d}/{N_EACH}" for k, f in enumerate(FITS)))
    for k, f in enumerate(FITS):
        h = holes[k]
        print(f"  Lỗ r = 22, {f:8s}: tâm RMS {np.sqrt((h[:, :2] ** 2).mean()):.4f}, bán kính lệch {h[:, 2].mean():+.4f} σ {h[:, 2].std(ddof=1):.4f}")
    print("\n7. Bán kính lỗ, không nhiễu: đo − thật (px)")
    for r in (15, 22, 40):
        for width in (5, 1):
            chord, blur2d = radius_model(r, width)
            print(f"  r {r}, bề dày caliper {width}: parabola {radius_bias(r, width, 'parabola'):+.4f}   gauss "
                  f"{radius_bias(r, width, 'gauss'):+.4f}   dự đoán {chord + blur2d:+.4f} (cung cong {chord:+.4f}, mờ {blur2d:+.4f})")
    print(f"\n{time.perf_counter() - t0:.0f} s")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"parabola": "#B26A00", "gauss": "#2563a8"}
    lab = {"parabola": "parabol trên gradient (cũ)", "gauss": "parabol trên ln(gradient) (mới)"}
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for k, f in enumerate(FITS):
        axs[0].plot(BLURS, sharp[1.0][f], "o-", color=col[f], ms=4, label=lab[f])
        axs[1].plot(noises, [r[f] for r in noise], "o-", color=col[f], ms=4, label=lab[f])
        m, s = widths[k].mean(axis=1) - WIDTHS, widths[k].std(axis=1, ddof=1)
        axs[2].fill_between(WIDTHS, m - 3 * s, m + 3 * s, color=col[f], alpha=0.15, lw=0)
        axs[2].plot(WIDTHS, m, "o-", color=col[f], ms=4, label=lab[f])
    axs[0].set(title="1. Độ nét: sai số lớn nhất, không nhiễu, lọc σ = 1", xlabel="σ mờ của ống kính (px)", ylabel="px", ylim=(0, None))
    axs[1].set(title="3. Nhiễu: RMS, cạnh σ mờ 0.7", xlabel="σ nhiễu trên profile (mức xám, chênh cạnh 160)", ylabel="px",
               xscale="log", yscale="log")
    axs[2].set(title="6. Rãnh: đo − thật, dải mờ = ±3σ", xlabel="bề rộng rãnh thật (px); vạch đỏ = giới hạn", ylabel="px")
    axs[2].axhline(0, color="#999", lw=1)
    for v in (23.9, 24.1):
        axs[2].axvline(v, color="#C0392B", lw=1.2)
    for a in axs:
        a.grid(alpha=0.25)
        a.legend(frameon=False, fontsize=9)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "buoi14_subpixel.png", dpi=130)
    print(f"Đã lưu {OUT / 'buoi14_subpixel.png'}")


if __name__ == "__main__":
    main()
