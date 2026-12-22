"""Buổi 12 — phép đo có đủ tốt để so với dung sai không? Hai câu hỏi khác nhau:

1. ĐỘ LẶP: đo cùng một loại tấm TỐT ở 60 tư thế ngẫu nhiên, mỗi ảnh một nhiễu: lệch trung bình, σ và
   P/T = 6σ / (bề rộng khoảng dung sai).
2. ĐỘ TUYẾN TÍNH: rãnh thật rộng 23.5 … 24.5 px thì sai số đo có đổi theo bề rộng không? Độ lặp KHÔNG trả lời được câu
   này: Fixture đặt ROI vào cùng một chỗ trên vật nên sai số subpixel lặp lại y hệt, σ vẫn nhỏ mà số vẫn lệch.

Ảnh giả lập, chỉ đổi tư thế + nhiễu: KHÔNG phải GR&R đầy đủ (chưa có người vận hành, ánh sáng, gá đặt, tiêu cự).

Chạy:  python scripts/validate_gauge.py          (khoảng 1 phút; ảnh ra output/validate/buoi12_gauge.png)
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
from tests.synthetic import PLATE, PLATE_GAUGES, make_plate, plate_to_image                   # noqa: E402
from vision_toolkit.core import RotatedRectROI                       # noqa: E402
from vision_toolkit.io.pipeline_file import load_pipeline              # noqa: E402

OUT = ROOT / "output" / "validate"
JOB = ROOT / "vision_toolkit" / "jobs" / "buoi12_do_luong.json"
N_GOOD = 60
WIDTHS = np.round(np.arange(23.5, 24.501, 0.05), 3)
N_EACH = 40
NAMES = [g[0] for g in PLATE_GAUGES]
BLUE, RED, INK = "#2563a8", "#C0392B", "#222222"
_pipe = None


def _init():
    """Chạy một lần ở mỗi tiến trình con."""
    global _pipe
    cv2.setNumThreads(1)                            # mỗi tiến trình một lõi, không tranh nhau
    _pipe, _ = load_pipeline(JOB)


def measure_plate(task):
    """Vẽ một tấm tốt, chạy cả Pipeline: {tên: (giá trị, đạt)}, hoặc None nếu Pipeline lỗi."""
    pose, seed = task
    res = _pipe.run(make_plate(pose, seed=seed))
    return {n: (res[n]["measured"], res[n].passed) for n in NAMES} if res.success else None


def measure_width(task):
    """Chỉ vẽ 120×120 px quanh rãnh (nhanh hơn ~25×) rồi đo bằng ĐÚNG Caliper của job, ROI đặt giữa rãnh như Fixture."""
    w, seed = task
    rng = np.random.default_rng(seed)
    ang = rng.uniform(-180, 180)
    x, y = 60 + rng.uniform(-0.5, 0.5, 2)
    dx, dy = plate_to_image((0, 0, ang), *PLATE["slot"][:2])
    img = make_plate((x - dx, y - dy, ang), width=120, height=120, slot_width=w, seed=seed)
    step = _pipe.step("be_rong_ranh")
    return step.tool.run(img, RotatedRectROI(x, y, step.roi.width, step.roi.height, ang))["width"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12)
    good = [((320 + rng.uniform(-40, 40), 240 + rng.uniform(-12, 12), rng.uniform(-180, 180)), 1000 + i)
            for i in range(N_GOOD)]
    sweep = [(float(w), 10000 + 1000 * j + i) for j, w in enumerate(WIDTHS) for i in range(N_EACH)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=os.cpu_count(), initializer=_init) as ex:
        plates = list(ex.map(measure_plate, good, chunksize=2))
        widths = np.array(list(ex.map(measure_width, sweep, chunksize=20))).reshape(len(WIDTHS), N_EACH)
    print(f"{len(good)} tấm + {len(sweep)} rãnh, {time.perf_counter() - t0:.0f} s")
    good_m = [m for m in plates if m]
    n = len(good_m)
    print(f"\nTấm tốt: {n}/{N_GOOD} ảnh đo được, {sum(all(ok for _, ok in m.values()) for m in good_m)} ảnh ĐẠT cả 7 phép đo")
    print(f"{'phép đo':16s} {'danh nghĩa':>10s} {'lệch TB':>9s} {'σ':>8s} {'dung sai':>9s} {'P/T':>6s} {'|lệch|/ds':>9s}")
    stats = {}
    for name, _, _, _, nominal, tm, tp in PLATE_GAUGES:
        x = np.array([m[name][0] for m in good_m]) - nominal
        s = float(x.std(ddof=1))
        stats[name] = (float(x.mean()), s, tm, tp)
        print(f"{name:16s} {nominal:10.2f} {x.mean():+9.4f} {s:8.4f} {'±' + format(tp, '.2f'):>9s} "
              f"{6 * s / (tm + tp) * 100:5.0f}% {abs(x.mean()) / tp * 100:8.0f}%")

    tol = stats["g_rong_ranh"][3]
    err = widths - WIDTHS[:, None]
    mean, sd = err.mean(axis=1), err.std(axis=1, ddof=1)
    passed = np.abs(widths - 24.0) <= tol
    print(f"\nBề rộng rãnh thay đổi ({N_EACH} ảnh mỗi mức), dung sai ±{tol:.2f}:")
    for w, m, s, ok in zip(WIDTHS, mean, sd, passed):
        print(f"  thật {w:6.2f}: lệch {m:+.4f}, σ {s:.4f}, báo ĐẠT {ok.sum()}/{N_EACH}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    y = np.arange(len(NAMES))[::-1]
    for yi, name in zip(y, NAMES):
        b, s, tm, tp = stats[name]
        ax.plot([(b - 3 * s) / tp * 100, (b + 3 * s) / tp * 100], [yi, yi], color=BLUE, lw=7, solid_capstyle="butt")
        ax.plot(b / tp * 100, yi, "o", color=INK, ms=5)
    ax.axvline(0, color="#999", lw=1)
    for v in (-100, 100):
        ax.axvline(v, color=RED, lw=1.5)
    ax.set_yticks(y, NAMES)
    ax.set_xlim(-115, 115)
    ax.set_xlabel("% của dung sai (vạch đỏ = giới hạn)")
    ax.set_title(f"Tấm tốt, {n} tư thế: chấm = lệch trung bình, thanh = ±3σ", fontsize=11)
    bx.fill_between(WIDTHS, mean - 3 * sd, mean + 3 * sd, color=BLUE, alpha=0.18, lw=0, label="±3σ")
    bx.plot(WIDTHS, mean, "o-", color=BLUE, ms=4, label=f"lệch trung bình ({N_EACH} ảnh mỗi mức)")
    bx.axhline(0, color="#999", lw=1)
    for v in (24 - tol, 24 + tol):
        bx.axvline(v, color=RED, lw=1.5)
    bx.set_xlabel("bề rộng rãnh THẬT (px); vạch đỏ = giới hạn dung sai")
    bx.set_ylabel("đo − thật (px)")
    bx.set_title("Sai số đổi theo bề rộng: độ lặp không thấy được", fontsize=11)
    bx.legend(frameon=False, fontsize=9, loc="upper left")
    for a in (ax, bx):
        a.grid(alpha=0.25)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "buoi12_gauge.png", dpi=130)
    print(f"\nĐã lưu {OUT / 'buoi12_gauge.png'}")


if __name__ == "__main__":
    main()
