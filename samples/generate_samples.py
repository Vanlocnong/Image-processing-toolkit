"""Sinh bộ ảnh mẫu tổng hợp (synthetic) có đáp án biết trước (ground truth).

Chạy:  python samples/generate_samples.py
Kết quả: samples/images/*.png  +  samples/images/ground_truth.json

Vì biết chính xác vị trí cạnh/tâm blob/tâm vòng tròn, các ảnh này dùng
để test độ chính xác (kể cả subpixel) của Caliper, Blob, Circle fit ở các ngày sau.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).parent / "images"
H, W = 240, 320
DARK, LIGHT = 40, 200
RNG = np.random.default_rng(42)


def add_noise(img: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    noisy = img.astype(np.float64) + RNG.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def edge_image(angle_deg: float, edge_x: float, blur: float = 1.0) -> np.ndarray:
    """Cạnh tối→sáng: bên trái tối, bên phải sáng. Cạnh đi qua (edge_x, H/2),
    nghiêng angle_deg so với phương thẳng đứng. Render bằng supersampling ×8,
    pixel con bị cạnh cắt ngang lấy giá trị theo tỉ lệ diện tích.

    Không được gán cứng pixel con là tối hoặc sáng: khi đó cạnh chỉ nằm được ở bội số 1/8 px,
    và cạnh "150.3" thật ra nằm ở 150.25 (lỗi của bản Ngày 1, Caliper phát hiện ở buổi 2)."""
    ss = 8
    yy, xx = np.mgrid[0:H * ss, 0:W * ss].astype(np.float64)
    xx = (xx + 0.5) / ss - 0.5  # tâm pixel con, về hệ tọa độ pixel gốc
    yy = (yy + 0.5) / ss - 0.5
    t = np.deg2rad(angle_deg)
    # khoảng cách có dấu tới đường cạnh
    d = (xx - edge_x) * np.cos(t) - (yy - H / 2) * np.sin(t)
    hi = DARK + (LIGHT - DARK) * np.clip(d * ss + 0.5, 0, 1)
    img = hi.reshape(H, ss, W, ss).mean(axis=(1, 3))
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return add_noise(img)


def blobs_image() -> tuple[np.ndarray, list[dict]]:
    img = np.full((H, W), DARK, np.uint8)
    blobs = [
        {"shape": "circle", "cx": 60, "cy": 60, "r": 20},
        {"shape": "circle", "cx": 250, "cy": 70, "r": 12},
        {"shape": "rect", "x": 120, "y": 140, "w": 60, "h": 40},
        {"shape": "circle", "cx": 70, "cy": 180, "r": 30},
    ]
    for b in blobs:
        if b["shape"] == "circle":
            cv2.circle(img, (b["cx"], b["cy"]), b["r"], LIGHT, -1, lineType=cv2.LINE_AA)
            b["area_approx"] = round(np.pi * b["r"] ** 2, 1)
        else:
            cv2.rectangle(img, (b["x"], b["y"]), (b["x"] + b["w"] - 1, b["y"] + b["h"] - 1), LIGHT, -1)
            b["area_approx"] = b["w"] * b["h"]
    return add_noise(img), blobs


def circle_image(cx=160.25, cy=120.75, r=70.5) -> np.ndarray:
    ss = 8
    yy, xx = np.mgrid[0:H * ss, 0:W * ss].astype(np.float64)
    xx = (xx + 0.5) / ss - 0.5
    yy = (yy + 0.5) / ss - 0.5
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    img = np.where(inside, LIGHT, DARK).astype(np.float64).reshape(H, ss, W, ss).mean(axis=(1, 3))
    return add_noise(img)


def gradient_image() -> np.ndarray:
    """Ánh sáng không đều: sáng dần từ trái sang phải, dùng test Histogram/threshold."""
    ramp = np.tile(np.linspace(30, 220, W), (H, 1))
    return add_noise(ramp)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = {"image_size": [W, H], "dark": DARK, "light": LIGHT, "noise_sigma": 3.0}

    cv2.imwrite(str(OUT / "edge_vertical.png"), edge_image(0, 150.3))
    gt["edge_vertical"] = {"polarity": "dark_to_light", "edge_x": 150.3, "angle_deg": 0}

    cv2.imwrite(str(OUT / "edge_slanted.png"), edge_image(5, 160.0))
    gt["edge_slanted"] = {"polarity": "dark_to_light", "edge_x_at_center_row": 160.0, "angle_deg": 5,
                          "note": "slanted-edge 5°, cũng dùng cho MTF/SFR sau này"}

    img, blobs = blobs_image()
    cv2.imwrite(str(OUT / "blobs.png"), img)
    gt["blobs"] = blobs

    cv2.imwrite(str(OUT / "circle.png"), circle_image())
    gt["circle"] = {"cx": 160.25, "cy": 120.75, "r": 70.5}

    cv2.imwrite(str(OUT / "gradient.png"), gradient_image())
    gt["gradient"] = {"left": 30, "right": 220}

    (OUT / "ground_truth.json").write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã tạo {len(list(OUT.glob('*.png')))} ảnh trong {OUT}")


if __name__ == "__main__":
    main()
