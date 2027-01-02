"""Kiểm chứng ImageConvert (buổi 26): bốn cách đổi Bayer → xám ảnh hưởng thế nào tới số đo. Dưới 1 phút.

    python scripts/validate_bayer.py

A. Kích thước: tấm CÓ MÀU, đáp án biết trước. Sai số lớn nhất của từng nhóm số đo trên 6 tư thế.
B. Độ nét: cạnh nghiêng KHÔNG MÀU, MTF50 so với công thức.
C. Chọn sai: kiểu Bayer, cân bằng trắng.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.synthetic import BAYER_GAINS, bayer_pipeline, make_bayer, make_plate, make_slanted_edge, slanted_edge_mtf        # noqa: E402
from vision_toolkit.core import RotatedRectROI                                                 # noqa: E402
from vision_toolkit.tools import ImageConvertTool, MtfSfrTool                                  # noqa: E402
from vision_toolkit.tools.image_convert import METHODS, PATTERNS                              # noqa: E402

POSES = [(320, 240, 0), (311.8, 252.4, 6.5), (333.1, 236.9, -17.3), (318.6, 243.2, 38), (324.4, 238.1, 176), (300.5, 248.8, -41.2)]
GROUPS = {"bề rộng rãnh": ("g_rong_ranh",), "bán kính lỗ": ("g_r_trai", "g_r_phai"),
          "khoảng cách": ("g_kc_2lo", "g_lo_trai_canh", "g_lo_phai_canh")}
TRUE = {"g_rong_ranh": 24, "g_r_trai": 22, "g_r_phai": 22, "g_kc_2lo": 240, "g_lo_trai_canh": 180, "g_lo_phai_canh": 180}
GAINS = dict(gain_r=BAYER_GAINS[0], gain_b=BAYER_GAINS[1])


def sizes() -> dict:
    clean = [make_plate(p, noise=0) for p in POSES]
    print("\nA. Tấm có màu: sai số lớn nhất (px) trên 6 tư thế")
    print(f"{'cách đổi':14s}" + "".join(f"{g:>16s}" for g in GROUPS) + f"{'ĐẠT':>8s}")
    out = {}
    for method in METHODS:
        shots = [make_bayer(c, seed=i) for i, c in enumerate(clean)]
        try:
            job = bayer_pipeline(shots[0], method=method)
        except Exception as exc:
            print(f"{method:14s} job không train được: {exc}")
            continue
        res = [job.run(s) for s in shots]
        err = {g: max((abs(r[n]["measured"] - TRUE[n]) for r in res for n in names if r.steps[n].success), default=float("nan"))
               for g, names in GROUPS.items()}
        out[method] = (err, sum(r.verdict == "ĐẠT" for r in res))
        print(f"{method:14s}" + "".join(f"{v:16.3f}" for v in err.values()) + f"{out[method][1]:>6d}/6")
    return out


def mtf50_true(blur: float) -> float:
    f = np.linspace(0.01, 1, 4000)
    return float(f[np.argmax(slanted_edge_mtf(f, blur, 5) < 0.5)])


def sharpness() -> dict:
    print("\nB. Cạnh nghiêng 5° không màu: MTF50 (cy/px), lệch so với công thức")
    out = {}
    blurs = (0.5, 0.7, 1.0)
    print(f"{'cách đổi':14s}" + "".join(f"{f'mờ {b} ({mtf50_true(b):.3f})':>22s}" for b in blurs))
    for method in METHODS:
        row = []
        for b in blurs:
            gray = make_slanted_edge(5, width=320, height=240, blur=b, noise=0)
            shot = make_bayer(gray, "RGGB", 12, 256, noise=0.5, colored=False)
            img = ImageConvertTool(pattern="RGGB", method=method, bits=12, black_level=256, gray_bits=16, **GAINS).run(shot).image
            r = MtfSfrTool().run(img, RotatedRectROI(159.5, 119.5, 80, 120, 0))
            row.append((r["mtf50"] / mtf50_true(b) - 1) * 100 if r.success and r["mtf50"] else float("nan"))
        out[method] = row
        print(f"{method:14s}" + "".join(f"{v:+21.1f}%" for v in row))
    return out


def mistakes() -> dict:
    print("\nC. Ảnh RGGB của tấm có màu, chọn kiểu khác: hai nửa lục lệch nhau bao nhiêu (ngưỡng cảnh báo 8 %)")
    shot, out = make_bayer(make_plate(POSES[0], noise=0)), {}
    for p in PATTERNS:
        r = ImageConvertTool(pattern=p, **GAINS).run(shot)
        out[p] = r["green_mismatch"]
        print(f"  {p}: {out[p]:5.1f} %   {r.message or 'không cảnh báo'}")
    return out


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sizes()
    sharpness()
    mistakes()
