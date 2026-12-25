"""Kiểm chứng hiệu chuẩn pixel → mm trên ảnh giả lập biết trước đáp án (buổi 18). Khoảng 1 phút.

Chạy:  python scripts/validate_calibration.py        → bảng trên màn hình + output/validate/validate_calibration.png

1. Một tỷ lệ chung và homography khi camera nghiêng 0–20°
2. Homography khi điều kiện chụp xấu đi (nhiễu, mờ, sáng lệch, méo ống kính, mặt đo cao hơn tấm mẫu, bước chấm nhập sai)
3. Cả chuỗi: hiệu chuẩn bằng ảnh → job 6 phép đo → 24 vị trí ngẫu nhiên của cùng một chi tiết
"""
from __future__ import annotations

import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.synthetic import (PART_GAUGES, part_pipeline, part_scene, plane_camera, render_plane,      # noqa: E402
                             target_scene)
from vision_toolkit.calibration.pixel_to_mm import HOMOGRAPHY, SCALE, apply_h, calibrate              # noqa: E402
from vision_toolkit.calibration.target import calibrate_from_image, detect_target                     # noqa: E402

OUT = ROOT / "output" / "validate"
CAM = dict(tilt=10.0, pitch=3.0)
CENTER = (-10.0, -10.0)                    # dời để tâm lưới chấm nằm giữa ảnh
TILTS = (0, 1, 2, 3, 5, 7, 10, 15, 20)
CASES = {
    "chuẩn: nhiễu 2, mờ σ = 1": {},
    "nhiễu 8 mức xám": {"noise": 8.0},
    "mờ σ = 3 px": {"blur": 3.0},
    "sáng lệch 40 %": {"shade": 0.4},
    "méo ống kính 0.1 % ở góc ảnh": {"k1": 0.001},
    "méo ống kính 1 % ở góc ảnh": {"k1": 0.01},
    "mặt đo cao hơn tấm mẫu 1 mm": {"height": 1.0},
    "bước chấm nhập sai 0.5 %": {"pitch": 1.005},
}


def segment_errors(calib, G, k1=0.0, size=(1280, 960)) -> np.ndarray:
    """Sai số (mm) khi đo các đoạn dài đúng 60 mm, ngang và dọc, đặt khắp vùng tấm mẫu. Điểm lấy từ G nên không có sai số tìm cạnh."""
    xs, ys = np.meshgrid(np.linspace(-65, 85, 7), np.linspace(-35, 55, 5))
    p = np.column_stack([xs.ravel(), ys.ravel()])
    out = []
    for d in ((60.0, 0.0), (0.0, 60.0)):
        q = p + d
        ok = (q[:, 0] <= 90) & (q[:, 1] <= 60)
        a, b = (distort(apply_h(G, v[ok]), k1, size) for v in (p, q))
        out.append(np.hypot(*(calib.to_mm(b) - calib.to_mm(a)).T) - 60)
    return np.concatenate(out)


def distort(px, k1, size):
    c = (np.array(size) - 1) / 2
    d = px - c
    return c + d * (1 + k1 * (d ** 2).sum(axis=1, keepdims=True) / (np.hypot(*size) / 2) ** 2)


def run_tilt(tilt):
    cv2.setNumThreads(1)
    G = plane_camera(tilt=tilt, shift=CENTER)
    det = detect_target(render_plane(G, target_scene(), seed=int(tilt)))
    return tilt, {m: float(np.abs(segment_errors(calibrate(det.px, det.mm, m), G)).max()) for m in (SCALE, HOMOGRAPHY)}


def run_case(name):
    cv2.setNumThreads(1)
    kw = dict(CASES[name])
    height, wrong = kw.pop("height", 0.0), kw.pop("pitch", 1.0)
    G = plane_camera(shift=CENTER, **CAM)
    calib, det = calibrate_from_image(render_plane(G, target_scene(), seed=9, **kw), pitch=(10 * wrong, 10 * wrong))
    e = segment_errors(calib, plane_camera(shift=CENTER, height=height, **CAM), kw.get("k1", 0.0))
    return name, calib.rms_mm, float(np.abs(e).max()), len(det.px)


def run_part(args):
    cv2.setNumThreads(1)
    seed, job = args
    rng = np.random.default_rng(seed)
    shift, roll = rng.uniform((-26, -14), (26, 14)), rng.uniform(-14, 14)
    res = job.run(render_plane(plane_camera(shift=tuple(shift), roll=roll, **CAM), part_scene(), seed=seed))
    return [res[n]["measured"] - nom if res[n].success else np.nan for n, _, _, _, nom, _ in PART_GAUGES], res.verdict


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")      # console Windows đời cũ không in được dấu tiếng Việt
    OUT.mkdir(parents=True, exist_ok=True)
    G = plane_camera(**CAM)
    calib, _ = calibrate_from_image(render_plane(plane_camera(shift=CENTER, **CAM), target_scene(), seed=1))
    job = part_pipeline(render_plane(G, part_scene(), seed=2), G, calib)
    # spawn: tiến trình con khởi động sạch. fork (mặc định cũ trên Linux) chép cả luồng đang dở của OpenCV và có thể treo.
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1), mp_context=multiprocessing.get_context("spawn")) as ex:
        a, b = [ex.submit(run_tilt, t) for t in TILTS], [ex.submit(run_case, n) for n in CASES]
        c = list(ex.map(run_part, [(1000 + k, job) for k in range(24)]))
        tilts, cases = [f.result() for f in a], [f.result() for f in b]

    print("1. Sai số lớn nhất khi đo đoạn 60 mm (mm)\n   nghiêng   một tỷ lệ   homography")
    for t, e in tilts:
        print(f"   {t:5d}°   {e[SCALE]:9.4f}   {e[HOMOGRAPHY]:9.4f}")
    print("\n2. Homography, camera nghiêng 10°\n   " + f"{'điều kiện':34s} {'RMS chấm':>9s} {'sai số 60 mm':>13s}")
    for n, rms, e, k in cases:
        print(f"   {n:34s} {rms:9.4f} {e:13.4f}   ({k} chấm)")
    err = np.array([r for r, _ in c])
    print(f"\n3. Cùng một chi tiết ở 24 vị trí: {sum(v == 'ĐẠT' for _, v in c)}/24 ĐẠT\n   phép đo           lệch TB      σ      lớn nhất")
    for k, g in enumerate(PART_GAUGES):
        x = err[:, k]
        print(f"   {g[0]:16s} {x.mean():+8.4f} {x.std(ddof=1):8.4f} {np.abs(x).max():9.4f} {'°' if g[1] == 'angle' else 'mm'}")
    plot(tilts, cases, err)


def plot(tilts, cases, err):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    red, blue, gray = "#C0392B", "#1F6FB2", "#8A8F98"
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.4), layout="constrained", width_ratios=(1, 1.25, 1))
    t = [x for x, _ in tilts]
    a = ax[0]
    for m, col, name, dy in ((SCALE, red, "một tỷ lệ chung", 9), (HOMOGRAPHY, blue, "homography", 20)):
        y = [e[m] for _, e in tilts]
        a.semilogy(t, y, "o-", color=col, lw=2, ms=5)
        a.annotate(name, (t[-4], y[-4]), xytext=(0, dy), textcoords="offset points", color=col, ha="right", weight="bold")
    a.axhline(0.05, color=gray, lw=1, ls="--")
    a.text(20, 0.056, "dung sai ví dụ 0.05 mm", color="#555", ha="right")
    a.set(title="Camera nghiêng", xlabel="góc nghiêng (°)", ylabel="sai số lớn nhất khi đo 60 mm (mm)", ylim=(4e-5, 20))
    a = ax[1]
    names, vals = [n for n, *_ in cases][::-1], [e for *_, e, _ in cases][::-1]
    a.barh(names, vals, color=[red if v > 0.05 else blue for v in vals], height=0.62)
    for i, v in enumerate(vals):
        a.text(v * 1.15, i, f"{v:.4f}", va="center")
    a.set_xscale("log")
    a.set(title="Homography, nghiêng 10°: điều kiện chụp", xlabel="sai số lớn nhất khi đo 60 mm (mm)", xlim=(1e-4, 3))
    a = ax[2]
    keep = [k for k, g in enumerate(PART_GAUGES) if g[1] != "angle"]
    label = {"g_rong_ranh": "rãnh 10", "g_r_trai": "r lỗ trái 6", "g_r_phai": "r lỗ phải 6", "g_kc_2lo": "hai lỗ 60",
             "g_lo_canh_duoi": "lỗ tới cạnh 18"}
    rng = np.random.default_rng(0)
    for i, k in enumerate(keep[::-1]):
        a.plot(err[:, k] * 1000, i + rng.uniform(-.16, .16, len(err)), "o", color=blue, alpha=.55, ms=5)
    a.axvline(0, color=gray, lw=1)
    a.set_yticks(range(len(keep)), [label[PART_GAUGES[k][0]] for k in keep[::-1]])
    a.set(title="Cùng chi tiết ở 24 vị trí", xlabel="đo − thật (µm)", xlim=(-20, 20))
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="x" if a is not ax[0] else "y", color="#DDD", lw=.6)
        a.set_axisbelow(True)
    fig.savefig(OUT / "validate_calibration.png", dpi=100)
    print(f"\nĐồ thị: {OUT / 'validate_calibration.png'}")


if __name__ == "__main__":
    main()
