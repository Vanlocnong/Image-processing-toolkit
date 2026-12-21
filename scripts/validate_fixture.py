"""Buổi 11 — kiểm chứng Pipeline + Fixture trên 24 ảnh tấm chi tiết ở tư thế ngẫu nhiên (biết trước).

Câu hỏi:
    1. Fixture đặt ROI chính xác tới đâu? So T ước lượng với T thật tại nhiều điểm trên tấm.
       Fixture thô (mẫu F, PatternMatch) vs Fixture tinh (hai lỗ cách 240 px): sai số góc × cánh tay đòn.
    2. Phép đo có lặp lại không khi vật dời/xoay đủ kiểu? (bề rộng rãnh, bán kính lỗ, khoảng cách 2 lỗ)
    3. Đối chứng: cùng ROI nhưng không gắn Fixture thì sao?

Chạy:  python scripts/validate_fixture.py          (ảnh ra output/validate/buoi11_fixture.png)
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
sys.path.insert(0, str(ROOT))          # để import được tests.synthetic (editable install chỉ map vision_toolkit)
from tests.synthetic import PLATE, make_plate, plate_pipeline, plate_to_image   # noqa: E402
from vision_toolkit.core import Pipeline, Transform2D                          # noqa: E402

OUT = ROOT / "output" / "validate"
N = 24
TRAIN_POSE = (320.0, 240.0, 0.0)
BLUE, ORANGE, GREEN, RED, GRAY, INK = "#2563a8", "#B26A00", "#2E9E4F", "#C0392B", "#888888", "#222222"


def gt_T(pose):
    """T thật: tư thế tấm bây giờ @ tư thế lúc train⁻¹ (điểm mốc nào trên tấm cũng cho cùng một T)."""
    return Transform2D(*pose) @ Transform2D(*TRAIN_POSE).inverse()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = make_plate(TRAIN_POSE, seed=1)
    pipe = plate_pipeline(train, TRAIN_POSE)
    fixed = Pipeline("khong_fixture")                       # đối chứng: cùng tool + ROI, KHÔNG fixture
    for name in ("lo_trai", "lo_phai", "be_rong_ranh"):
        st = pipe.step(name)
        fixed.add_tool(name, st.tool, st.roi)

    rng = np.random.default_rng(11)
    poses = [(320 + rng.uniform(-40, 40), 240 + rng.uniform(-12, 12), rng.uniform(-180, 180)) for _ in range(N)]
    # điểm thử trên tấm (hệ u, v) và khoảng cách của chúng tới gốc từng fixture (cánh tay đòn)
    probes = {"dấu F": PLATE["mark"], "lỗ trái": PLATE["holes"][0], "rãnh": PLATE["slot"][:2],
              "lỗ phải": PLATE["holes"][1], "góc phải dưới": (190.0, 120.0)}
    err = {"fx_mau": {k: [] for k in probes}, "fx_2lo": {k: [] for k in probes}}
    ang = {"fx_mau": [], "fx_2lo": []}
    width, radius, dist, fixed_ok, times = [], [], [], 0, []
    for i, pose in enumerate(poses):
        img = make_plate(pose, seed=200 + i)
        t0 = time.perf_counter()
        res = pipe.run(img)
        times.append((time.perf_counter() - t0) * 1000)
        if not res.passed:
            print(f"  ảnh {i}: KHÔNG ĐẠT", {n: s.result.message for n, s in res.steps.items() if s.result.message})
            continue
        Tg = gt_T(pose)
        for fx in err:
            T = res.steps[fx].transform
            ang[fx].append((T.angle_deg - Tg.angle_deg + 180) % 360 - 180)
            for k, (u, v) in probes.items():
                p_train = plate_to_image(TRAIN_POSE, u, v)
                err[fx][k].append(float(np.hypot(*(np.subtract(T.apply(*p_train), Tg.apply(*p_train))))))
        width.append(res["be_rong_ranh"]["width"])
        radius += [res["lo_trai"]["r"], res["lo_phai"]["r"]]
        dist.append(np.hypot(res["lo_phai"]["cx"] - res["lo_trai"]["cx"], res["lo_phai"]["cy"] - res["lo_trai"]["cy"]))
        w = fixed.run(img)["be_rong_ranh"].values.get("width")
        fixed_ok += w is not None and abs(w - PLATE["slot"][2]) < 0.5

    n_ok = len(width)
    print(f"{n_ok}/{N} ảnh ĐẠT, pipeline {np.mean(times):.0f} ms/ảnh (8 bước)")
    for fx in err:
        a = np.array(ang[fx])
        print(f"{fx}: sai số góc RMS {np.sqrt(np.mean(a ** 2)):.4f}°, max {np.abs(a).max():.4f}°")
        for k in probes:
            e = np.array(err[fx][k])
            print(f"   {k:14s} sai vị trí ROI: RMS {np.sqrt(np.mean(e ** 2)):.3f} px, max {e.max():.3f} px")
    print(f"bề rộng rãnh: {np.mean(width):.3f} ± {np.std(width):.4f} px (thật {PLATE['slot'][2]})")
    print(f"bán kính lỗ: {np.mean(radius):.3f} ± {np.std(radius):.4f} px (thật {PLATE['hole_r']}, lệch hệ thống)")
    print(f"khoảng cách 2 lỗ: {np.mean(dist):.3f} ± {np.std(dist):.4f} px (thật 240)")
    print(f"không fixture: đo đúng bề rộng {fixed_ok}/{N} ảnh")

    # ---- hình -----------------------------------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axs[0]
    x = np.arange(len(probes))
    for j, (fx, color, label) in enumerate((("fx_mau", ORANGE, "Fixture thô: mẫu F (PatternMatch)"),
                                            ("fx_2lo", BLUE, "Fixture tinh: 2 lỗ cách 240 px"))):
        rms = [np.sqrt(np.mean(np.square(err[fx][k]))) for k in probes]
        mx = [np.max(err[fx][k]) for k in probes]
        ax.bar(x + (j - 0.5) * 0.38, rms, 0.36, color=color, label=label)
        ax.scatter(x + (j - 0.5) * 0.38, mx, color=INK, marker="_", s=120, zorder=3)
    mu, mv = PLATE["mark"]
    ax.set_xticks(x, [f"{k}\n(cách F {np.hypot(u - mu, v - mv):.0f} px)" for k, (u, v) in probes.items()], fontsize=9)
    ax.set_ylabel("sai lệch vị trí ROI so với thật (px)")
    ax.set_title(f"Fixture đặt ROI chính xác tới đâu? ({n_ok} ảnh, góc −180..180°)\ncột = RMS, vạch đen = max",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axs[1]
    ax.hist(np.array(width) - PLATE["slot"][2], bins=12, color=BLUE)
    ax.set_xlabel("bề rộng rãnh đo − thật (px)")
    ax.set_ylabel("số ảnh")
    ax.set_title(f"Có Fixture: {n_ok}/{N} ảnh đo được, σ = {np.std(width):.3f} px\n"
                 f"Không Fixture: chỉ {fixed_ok}/{N} ảnh đo đúng", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "buoi11_fixture.png", dpi=130)
    print(f"Đã lưu {OUT / 'buoi11_fixture.png'}")


if __name__ == "__main__":
    main()
