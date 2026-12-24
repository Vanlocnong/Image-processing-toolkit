"""Ảnh mẫu buổi 17: tấm chart 5 ô vuông nghiêng 5° (giữa + 4 góc) + job Pipeline đo MTF50 từng vùng.

Chạy:  python samples/generate_sfr.py
Kết quả: samples/sfr/*.png, samples/sfr/ground_truth.json, vision_toolkit/jobs/buoi17_mtf_5_vung.json

Độ mờ và giới hạn trong job đều là SỐ TỰ ĐẶT để minh họa, không lấy từ sản phẩm nào.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision_toolkit.core import Pipeline, RectROI                    # noqa: E402
from vision_toolkit.io.pipeline_file import save_pipeline             # noqa: E402
from vision_toolkit.tools import GaugeTool, MtfSfrTool                # noqa: E402

OUT = ROOT / "samples" / "sfr"
JOB = ROOT / "vision_toolkit" / "jobs" / "buoi17_mtf_5_vung.json"
W, H, SS, TILT, SIDE = 800, 600, 8, 5.0, 100
DARK, LIGHT, NOISE = 50, 200, 2.0
CENTERS = {"giua": (400, 300), "tren_trai": (110, 100), "tren_phai": (690, 100),
           "duoi_trai": (110, 500), "duoi_phai": (690, 500)}
# σ của ống kính (px) ở từng vùng
IMAGES = {
    "tot": {"giua": 0.8, "tren_trai": 1.1, "tren_phai": 1.1, "duoi_trai": 1.1, "duoi_phai": 1.1},
    "loi_lech_ong_kinh": {"giua": 0.9, "tren_trai": 0.9, "tren_phai": 1.9, "duoi_trai": 0.9, "duoi_phai": 1.9},
    "loi_mat_net": {"giua": 1.8, "tren_trai": 2.2, "tren_phai": 2.2, "duoi_trai": 2.2, "duoi_phai": 2.2},
}
LIMITS = {"giua": 0.18, "goc": 0.14}         # MTF50 tối thiểu (cy/px), số tự đặt


def square_tile(blur: float, size: int = 180) -> np.ndarray:
    """Ô vuông tối xoay TILT độ ở giữa một mảnh nền sáng: vẽ sắc nét ở lưới mịn → làm mờ → gộp pixel."""
    c = (size - 1) / 2
    yy, xx = np.mgrid[0:size * SS, 0:size * SS].astype(np.float64)
    x, y = (xx + 0.5) / SS - 0.5 - c, (yy + 0.5) / SS - 0.5 - c
    t = np.deg2rad(TILT)
    u, v = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
    dark = np.clip((SIDE / 2 - np.abs(u)) * SS + 0.5, 0, 1) * np.clip((SIDE / 2 - np.abs(v)) * SS + 0.5, 0, 1)
    dark = cv2.GaussianBlur(dark, (0, 0), blur * SS)
    return dark.reshape(size, SS, size, SS).mean(axis=(1, 3))


def chart(blurs: dict[str, float], seed: int) -> np.ndarray:
    dark = np.zeros((H, W))
    for name, (cx, cy) in CENTERS.items():
        tile = square_tile(blurs[name])
        x0, y0 = cx - tile.shape[1] // 2, cy - tile.shape[0] // 2
        dark[y0:y0 + tile.shape[0], x0:x0 + tile.shape[1]] = tile
    img = LIGHT + (DARK - LIGHT) * dark + np.random.default_rng(seed).normal(0, NOISE, (H, W))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def true_mtf50(blur: float) -> float:
    """MTF thật = Gauss của ống kính × sinc của pixel (chiếu lên pháp tuyến cạnh). Tìm chỗ bằng 0.5."""
    f = np.linspace(0, 1, 100001)
    t = np.deg2rad(TILT)
    m = np.exp(-2 * (np.pi * blur * f) ** 2) * np.sinc(f * np.cos(t)) * np.sinc(f * np.sin(t))
    return float(f[np.argmax(m < 0.5)])


def pipeline() -> Pipeline:
    """Mỗi vùng đo cạnh TRÁI của ô vuông; ô giữa đo thêm cạnh TRÊN để thấy hai hướng có nét như nhau không."""
    p = Pipeline("mtf_5_vung")
    for name, (cx, cy) in CENTERS.items():
        p.add_tool(f"mtf_{name}", MtfSfrTool(), RectROI(cx - SIDE // 2 - 24, cy - 32, 48, 64))
    cx, cy = CENTERS["giua"]
    p.add_tool("mtf_giua_canh_tren", MtfSfrTool(), RectROI(cx - 32, cy - SIDE // 2 - 24, 64, 48))
    for s in list(p.steps):
        low = LIMITS["giua" if "giua" in s.name else "goc"]
        p.add_gauge("g_" + s.name[4:], GaugeTool(nominal=low, tol_minus=0.0, tol_plus=None), s.name, field="mtf50")
    return p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = {"note": "Số tự đặt để minh họa. mtf50 tính bằng công thức: Gauss × sinc pixel.", "tilt_deg": TILT,
          "noise_sigma": NOISE, "images": {}}
    for seed, (name, blurs) in enumerate(IMAGES.items()):
        cv2.imwrite(str(OUT / f"{name}.png"), chart(blurs, seed))
        gt["images"][name] = {k: {"blur_sigma": b, "mtf50": round(true_mtf50(b), 4)} for k, b in blurs.items()}
    (OUT / "ground_truth.json").write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
    save_pipeline(JOB, pipeline(), "samples/sfr/tot.png")
    print(f"Đã tạo {len(IMAGES)} ảnh trong {OUT} và job {JOB.name}")


if __name__ == "__main__":
    main()
