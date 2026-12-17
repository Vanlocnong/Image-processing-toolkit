"""Buổi 8: kiểm chứng PatternMatch có XOAY + PYRAMID trên ảnh thật công khai (samples/public/camera.png).

Ground truth tương đối như buổi 7: xoay + dịch ảnh thật một lượng BIẾT TRƯỚC (Lanczos), thêm nhiễu σ 2,
đo lại ⇒ sai số góc và vị trí. Bốn phần:
  1. Độ chính xác theo góc: 72 góc từ −180 đến 180°, dịch lẻ ngẫu nhiên ⇒ sai số góc / vị trí.
  2. Vì sao cần làm mờ (smooth_sigma): sai số góc với σ = 0, 0.5, 1, 1.5.
  3. Tốc độ: 1 cấp (không pyramid) so với 2, 3 cấp, cho khoảng góc 0°, ±20°, ±180°.
  4. Đường cong điểm theo góc ở cấp 0 và cấp 2: vì sao cấp đỉnh được phép bước góc thô.

Chạy từ thư mục dự án:  python scripts/validate_rotation.py
Lưu hình vào output/validate/ và in bảng kết quả.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.finder_demo import BLUE, GRAY, GREEN, INK, MUTED, ORANGE, RED   # noqa: E402  (cùng style)
from tests.synthetic import rotate_about, to_uint8                           # noqa: E402
from vision_toolkit.core import RectROI                                      # noqa: E402
from vision_toolkit.io.image_source import load_gray                         # noqa: E402
from vision_toolkit.tools import PatternMatchTool                            # noqa: E402
from vision_toolkit.tools.pattern_match import (build_pyramid, canvas_for, ncc_map,  # noqa: E402
                                                rotate_template, train_template)

OUT = ROOT / "output" / "validate"
TEMPLATE_ROI = RectROI(240, 100, 80, 64)
C0 = (279.5, 131.5)                  # tâm mẫu lúc train
NOISE = 2.0


def wrap(a):
    return (np.asarray(a) + 180) % 360 - 180


def accuracy(cam, tpl, angles, rng, sigma=1.0):
    """Sai số (góc, dx, dy) cho từng góc thật, mỗi góc một dịch lẻ ngẫu nhiên trong ±10 px."""
    errs, times = [], []
    for k, ang in enumerate(angles):
        sh = rng.uniform(-10, 10, 2)
        img = to_uint8(rotate_about(cam, ang, C0, sh), noise=NOISE, seed=k)
        t0 = time.perf_counter()
        r = PatternMatchTool(tpl, angle_min=-180, angle_max=180, smooth_sigma=sigma).run(img)
        times.append(time.perf_counter() - t0)
        if not r["matches"]:
            errs.append((np.nan, np.nan, np.nan))
            continue
        m = r["matches"][0]
        errs.append((float(wrap(m["angle"] - ang)), m["x"] - C0[0] - sh[0], m["y"] - C0[1] - sh[1]))
    return np.array(errs), np.array(times)


def speed_table(cam, tpl):
    img = to_uint8(rotate_about(cam, 37.3, C0, (5.4, -3.2)), noise=NOISE, seed=1)
    rows = []
    for rng_ in ((0, 0), (-20, 45), (-180, 180)):
        for L in (1, 2, 3):
            best = np.inf
            for _ in range(2 if L > 1 else 1):
                t0 = time.perf_counter()
                r = PatternMatchTool(tpl, angle_min=rng_[0], angle_max=rng_[1], levels=L).run(img)
                best = min(best, time.perf_counter() - t0)
            m = r["matches"][0] if r["matches"] else None
            rows.append((rng_, L, r["n_angles_top"], best * 1000, m["angle"] if m else np.nan,
                         m["score"] if m else np.nan))
    return rows


def score_vs_angle(cam, tpl):
    """Điểm NCC tốt nhất (trong cửa sổ ±3 px quanh tâm thật) theo góc thử, ở cấp 0 và cấp 2, vật thật xoay 30°."""
    img = rotate_about(cam, 30.0, C0)
    out = {}
    for L in (0, 2):
        pi = build_pyramid(img, L + 1)[-1]
        pt = build_pyramid(tpl, L + 1)[-1]
        c = ((tpl.shape[1] - 1) / 2 / 2 ** L, (tpl.shape[0] - 1) / 2 / 2 ** L)
        X, Y = C0[0] / 2 ** L, C0[1] / 2 ** L
        A = np.arange(0, 60.01, 0.5)
        S = []
        for a in A:
            t, m = rotate_template(pt, a, c, margin=1.0 if L else 0.0)
            W, H, cx, cy = canvas_for(pt.shape, c, [a])
            u0, v0 = int(round(X - cx)) - 3, int(round(Y - cy)) - 3
            sub = pi[v0:v0 + H + 6, u0:u0 + W + 6]
            S.append(ncc_map(sub, t, m).max())
        out[L] = (A, np.array(S))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cam = load_gray(ROOT / "samples" / "public" / "camera.png")
    tpl = train_template(cam, TEMPLATE_ROI)
    rng = np.random.default_rng(8)
    angles = np.arange(-180, 180, 5.0) + rng.uniform(-2, 2, 72)

    # ---- 1. độ chính xác
    e, t = accuracy(cam, tpl, angles, np.random.default_rng(1))
    found = ~np.isnan(e[:, 0])
    print(f"1) {found.sum()}/{len(angles)} góc tìm thấy. Sai số góc rms {np.sqrt(np.nanmean(e[:, 0]**2)):.3f}° "
          f"max {np.nanmax(np.abs(e[:, 0])):.3f}°; vị trí rms {np.sqrt(np.nanmean(e[:, 1]**2 + e[:, 2]**2)):.3f} px "
          f"max {np.nanmax(np.hypot(e[:, 1], e[:, 2])):.3f} px; thời gian TB {t.mean()*1000:.0f} ms")

    # ---- 2. làm mờ
    sig_rows = []
    sub = angles[::3]
    for s in (0.0, 0.5, 1.0, 1.5):
        es, _ = accuracy(cam, tpl, sub, np.random.default_rng(1), sigma=s)
        sig_rows.append((s, np.sqrt(np.nanmean(es[:, 0] ** 2)), np.nanmax(np.abs(es[:, 0])),
                         np.sqrt(np.nanmean(es[:, 1] ** 2 + es[:, 2] ** 2))))
    print("2) smooth_sigma: σ | góc rms | góc max | vị trí rms")
    for s, ar, am, pr in sig_rows:
        print(f"   {s:.1f} | {ar:.3f}° | {am:.3f}° | {pr:.3f} px")

    # ---- 3. tốc độ
    rows = speed_table(cam, tpl)
    print("3) tốc độ (vật xoay 37.3°): khoảng góc | cấp | số góc ở cấp đỉnh | ms | góc tìm được | điểm")
    for r_, L, n, ms, a, s in rows:
        print(f"   {str(r_):12s} | {L} | {n:4d} | {ms:7.0f} | {a:8.3f} | {s:.3f}")

    # ---- 4. điểm theo góc
    sva = score_vs_angle(cam, tpl)

    # ---- hình
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.0))
    ax = axs[0]
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.plot(angles, e[:, 0], "o", color=BLUE, ms=4, label="sai số góc (°)")
    ax.plot(angles, np.hypot(e[:, 1], e[:, 2]), "s", color=ORANGE, ms=3.5, label="sai số vị trí (px)")
    ax.set_xlabel("góc thật (°)")
    ax.set_ylim(-0.12, 0.12)
    ax.set_title("① 72 góc, dịch lẻ ±10 px, nhiễu σ 2", color=INK, loc="left")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.3)

    ax = axs[1]
    s_ = [r[0] for r in sig_rows]
    ax.bar(np.arange(4) - 0.18, [r[1] for r in sig_rows], 0.36, color=BLUE, label="góc rms (°)")
    ax.bar(np.arange(4) + 0.18, [r[2] for r in sig_rows], 0.36, color=RED, alpha=0.8, label="góc max (°)")
    ax.set_xticks(range(4), [f"σ = {s:g}" for s in s_])
    ax.set_title("② Làm mờ cả ảnh lẫn mẫu: lệch góc giảm mạnh", color=INK, loc="left")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3, axis="y")

    ax = axs[2]
    for L, col in ((0, BLUE), (2, GREEN)):
        A, S = sva[L]
        ax.plot(A, S, color=col, lw=2, label=f"cấp {L} ({'ảnh gốc' if L == 0 else '¼ cỡ'})")
    ax.axvline(30, color=GRAY, ls="--", lw=1)
    ax.set_xlabel("góc thử (°)  — vật thật xoay 30°")
    ax.set_ylabel("điểm NCC tốt nhất")
    ax.set_title("③ Cấp thô: đỉnh theo góc rộng hơn", color=INK, loc="left")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "rotation_accuracy.png", dpi=130)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels = {(0, 0): "0° (không xoay)", (-20, 45): "−20..45°", (-180, 180): "−180..180°"}
    x = np.arange(3)
    for k, L in enumerate((1, 2, 3)):
        ms = [r[3] for r in rows if r[1] == L]
        b = ax.bar(x + (k - 1) * 0.27, ms, 0.27, color=(RED, ORANGE, GREEN)[k], label=f"{L} cấp")
        ax.bar_label(b, fmt="%.0f", fontsize=8, color=MUTED)
    ax.set_yscale("log")
    ax.set_xticks(x, [labels[r] for r in ((0, 0), (-20, 45), (-180, 180))])
    ax.set_ylabel("ms (thang log)")
    ax.set_title("Thời gian tìm trên ảnh 512×512, mẫu 80×64", color=INK, loc="left")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "rotation_speed.png", dpi=130)
    print(f"Đã lưu hình vào {OUT}")


if __name__ == "__main__":
    main()
