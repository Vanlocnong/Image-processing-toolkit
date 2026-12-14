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


def add_noise(img: np.ndarray, sigma: float = 3.0, rint: bool = False) -> np.ndarray:
    """rint=False (mặc định, giữ cho các ảnh cũ không đổi): astype(uint8) CẮT phần lẻ ⇒ mọi pixel tối đi
    trung bình 0.5 mức xám. Vô hại với vị trí cạnh (lệch đều cả hai phía), nhưng làm lệch phép đo diện tích
    mềm của Blob (+2 px² trên đĩa r = 22, phát hiện ở buổi 6). Ảnh mới dùng rint=True: làm tròn đúng."""
    noisy = img.astype(np.float64) + RNG.normal(0, sigma, img.shape)
    if rint:
        noisy = np.rint(noisy)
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


def render(coverage_fn, blur: float = 1.0, ss: int = 8) -> np.ndarray:
    """Vẽ cảnh theo đúng thứ tự vật lý: cảnh sắc nét trên lưới mịn ss×  →  làm mờ PSF ở lưới mịn
    →  gộp ss×ss pixel con thành 1 pixel. (edge_image ở trên làm mờ SAU khi gộp pixel; với cạnh
    thẳng đứng không sao, nhưng sai thứ tự nên các ảnh mới dùng hàm này.)

    coverage_fn(x, y, ss) → phần sáng 0..1 của pixel con tâm (x, y), tọa độ pixel gốc."""
    yy, xx = np.mgrid[0:H * ss, 0:W * ss].astype(np.float64)
    fine = coverage_fn((xx + 0.5) / ss - 0.5, (yy + 0.5) / ss - 0.5, ss)
    if blur > 0:
        fine = cv2.GaussianBlur(fine, (0, 0), blur * ss, borderType=cv2.BORDER_REPLICATE)
    return DARK + (LIGHT - DARK) * fine.reshape(H, ss, W, ss).mean(axis=(1, 3))


def slanted_edge_image(angle_deg: float, edge_x: float, blur: float = 1.0) -> np.ndarray:
    """Cạnh tối→sáng đi qua (edge_x, H/2), nghiêng angle_deg so với phương thẳng đứng
    (đi xuống thì lệch sang phải). Pháp tuyến n = (cos a, −sin a): RotatedRectROI angle = −angle_deg.

    Pixel con bị cạnh cắt lấy phần sáng theo khoảng cách có dấu tới cạnh (dốc rộng 1 pixel con),
    nên cạnh đặt được ở vị trí lẻ bất kỳ, không bị làm tròn về bội số 1/8 px."""
    t = np.deg2rad(angle_deg)

    def coverage(x, y, ss):
        d = (x - edge_x) * np.cos(t) - (y - H / 2) * np.sin(t)
        return np.clip(d * ss + 0.5, 0, 1)
    return add_noise(render(coverage, blur))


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


def circle_image(cx=160.25, cy=120.75, r=70.5, blur=1.0) -> np.ndarray:
    """Hình tròn sáng. Bản Ngày 1 gán cứng pixel con trong/ngoài nên biên chỉ nằm ở bội số 1/8 px
    (cùng lỗi với edge_vertical cũ). Bản này dùng khoảng cách có dấu tới đường tròn như cạnh nghiêng.

    Lưu ý khi làm Circle fit: làm mờ một hình tròn kéo đường 50% vào trong khoảng blur²/(2r)
    ≈ 0.007 px với r = 70.5, nhỏ hơn nhiều so với mục tiêu 0.05 px."""
    def coverage(x, y, ss):
        d = r - np.hypot(x - cx, y - cy)
        return np.clip(d * ss + 0.5, 0, 1)
    return add_noise(render(coverage, blur))


def slanted_bar_image(angle_deg: float, center_x: float, width: float, blur: float = 1.0) -> np.ndarray:
    """Thanh sáng rộng `width` trên nền tối, nghiêng như slanted_edge_image, tâm thanh đi qua (center_x, H/2)."""
    t = np.deg2rad(angle_deg)

    def coverage(x, y, ss):
        d = (x - center_x) * np.cos(t) - (y - H / 2) * np.sin(t)
        return np.clip((d + width / 2) * ss + 0.5, 0, 1) - np.clip((d - width / 2) * ss + 0.5, 0, 1)
    return add_noise(render(coverage, blur))


CIRCLE_DEFECTS = [
    # góc (độ, cùng quy ước RotatedRectROI), loại, bán kính vết (px). Đặt đúng giữa cung của caliper
    # thứ 3, 12, 20 khi CircleFinder dùng 24 caliper (θk = (k + 0.5)·15°).
    {"angle_deg": 52.5, "kind": "dust", "size": 6.0},     # bụi tối đè lên biên: caliper thấy cạnh sớm ~6 px
    {"angle_deg": 187.5, "kind": "dust", "size": 6.0},
    {"angle_deg": 307.5, "kind": "burr", "size": 8.0},    # ba-via sáng lồi ra ngoài: cạnh muộn ~8 px
]


def circle_defect_image(cx=160.25, cy=120.75, r=70.5, blur=1.0, defects=CIRCLE_DEFECTS) -> np.ndarray:
    """Cùng vòng tròn với circle.png, thêm 2 vết bụi tối nằm đè lên biên và 1 ba-via sáng lồi ra ngoài.

    Dùng để chứng minh vì sao CircleFinder cần RANSAC: 3 caliper rơi vào lỗi cho điểm sai vài px,
    LSQ thường bị kéo lệch tâm, RANSAC loại đúng 3 điểm đó."""
    def coverage(x, y, ss):
        d = r - np.hypot(x - cx, y - cy)
        light = np.clip(d * ss + 0.5, 0, 1)
        for f in defects:
            a = np.deg2rad(f["angle_deg"])
            if f["kind"] == "dust":         # đĩa tối tâm nằm trên biên
                fx, fy = cx + r * np.cos(a), cy + r * np.sin(a)
                dd = f["size"] - np.hypot(x - fx, y - fy)
                light = light * (1 - np.clip(dd * ss + 0.5, 0, 1))
            else:                           # đĩa sáng tâm nằm ngoài biên một nửa kích thước
                fx, fy = cx + (r + f["size"] / 2) * np.cos(a), cy + (r + f["size"] / 2) * np.sin(a)
                dd = f["size"] - np.hypot(x - fx, y - fy) * 1.0
                light = np.maximum(light, np.clip(dd * ss + 0.5, 0, 1))
        return light
    return add_noise(render(coverage, blur))


PARTS = [
    # Buổi 6, ảnh cho BlobTool: "khay linh kiện" chụp ngược sáng, vật TỐI trên nền SÁNG (polarity="dark").
    # Tọa độ lẻ để kiểm tra trọng tâm subpixel. Diện tích thật = công thức (πr², πab, π(R² − r²)).
    {"name": "vong_dem", "kind": "ring", "cx": 70.3, "cy": 70.6, "r_in": 12.0, "r_out": 30.0},
    {"name": "chot_oval", "kind": "ellipse", "cx": 170.4, "cy": 65.2, "a": 38.0, "b": 13.0, "angle": 25.0},
    {"name": "dia_lon", "kind": "disc", "cx": 262.7, "cy": 72.1, "r": 22.0},
    {"name": "chot_xien", "kind": "ellipse", "cx": 90.2, "cy": 180.4, "a": 25.0, "b": 10.0, "angle": -60.0},
    {"name": "dia_nho", "kind": "disc", "cx": 190.5, "cy": 175.3, "r": 18.0},
    {"name": "bui", "kind": "disc", "cx": 250.0, "cy": 150.0, "r": 1.8},          # bụi: min_area phải loại
    {"name": "bi_cat", "kind": "disc", "cx": 312.0, "cy": 205.0, "r": 20.0},      # chạm mép ảnh: exclude_border
]


def _part_coverage(s: dict, x, y, ss):
    if s["kind"] == "disc":
        return np.clip((s["r"] - np.hypot(x - s["cx"], y - s["cy"])) * ss + 0.5, 0, 1)
    if s["kind"] == "ring":
        d = np.hypot(x - s["cx"], y - s["cy"])
        return np.clip((d - s["r_in"]) * ss + 0.5, 0, 1) - np.clip((d - s["r_out"]) * ss + 0.5, 0, 1)
    t = np.deg2rad(s["angle"])
    dx, dy = x - s["cx"], y - s["cy"]
    u, v = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
    rho = np.sqrt((u / s["a"]) ** 2 + (v / s["b"]) ** 2)
    phi = np.arctan2(v / s["b"], u / s["a"])
    return np.clip((1 - rho) * np.hypot(s["a"] * np.cos(phi), s["b"] * np.sin(phi)) * ss + 0.5, 0, 1)


def parts_image() -> tuple[np.ndarray, list[dict]]:
    def coverage(x, y, ss):
        part = np.zeros_like(x)
        for s in PARTS:
            part = np.maximum(part, _part_coverage(s, x, y, ss))
        return 1 - part                        # vật tối trên nền sáng
    gt = []
    for s in PARTS:
        g = dict(s)
        g["area"] = round(float(np.pi * (s["r_out"] ** 2 - s["r_in"] ** 2) if s["kind"] == "ring" else
                                np.pi * s["a"] * s["b"] if s["kind"] == "ellipse" else np.pi * s["r"] ** 2), 3)
        g["holes"] = 1 if s["kind"] == "ring" else 0
        gt.append(g)
    return add_noise(render(coverage, 1.0), rint=True), gt


def gradient_image() -> np.ndarray:
    """Ánh sáng không đều: sáng dần từ trái sang phải, dùng test Histogram/threshold."""
    ramp = np.tile(np.linspace(30, 220, W), (H, 1))
    return add_noise(ramp)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = {"image_size": [W, H], "dark": DARK, "light": LIGHT, "noise_sigma": 3.0}

    cv2.imwrite(str(OUT / "edge_vertical.png"), edge_image(0, 150.3))
    gt["edge_vertical"] = {"polarity": "dark_to_light", "edge_x": 150.3, "angle_deg": 0}

    cv2.imwrite(str(OUT / "edge_slanted.png"), slanted_edge_image(5, 160.0))
    gt["edge_slanted"] = {"polarity": "dark_to_light", "edge_x_at_center_row": 160.0, "center_row": H / 2,
                          "angle_deg": 5, "roi_angle_deg": -5, "blur_sigma": 1.0,
                          "note": "slanted-edge 5° (đi xuống lệch sang phải), cũng dùng cho MTF/SFR sau này. "
                                  "RotatedRectROI(160, 120, ..., angle_deg=-5) quét vuông góc cạnh."}

    img, blobs = blobs_image()
    cv2.imwrite(str(OUT / "blobs.png"), img)
    gt["blobs"] = blobs

    cv2.imwrite(str(OUT / "circle.png"), circle_image())
    gt["circle"] = {"cx": 160.25, "cy": 120.75, "r": 70.5, "blur_sigma": 1.0}

    cv2.imwrite(str(OUT / "gradient.png"), gradient_image())
    gt["gradient"] = {"left": 30, "right": 220}

    # Thêm ở buổi 4, đặt cuối để không đổi chuỗi nhiễu ngẫu nhiên (RNG) của các ảnh cũ.
    cv2.imwrite(str(OUT / "bar_slanted.png"), slanted_bar_image(5, 160.0, 80.3))
    gt["bar_slanted"] = {"polarity": "dark_to_light", "center_x_at_center_row": 160.0, "center_row": H / 2,
                         "width": 80.3, "angle_deg": 5, "roi_angle_deg": -5, "blur_sigma": 1.0,
                         "note": "Thanh sáng nghiêng 5° để thử Caliper mode=pair trong viewer."}

    # Thêm ở buổi 5, cũng đặt cuối vì cùng lý do.
    cv2.imwrite(str(OUT / "circle_defect.png"), circle_defect_image())
    gt["circle_defect"] = {"cx": 160.25, "cy": 120.75, "r": 70.5, "blur_sigma": 1.0, "defects": CIRCLE_DEFECTS,
                           "note": "Như circle.png + 2 vết bụi tối trên biên + 1 ba-via sáng. Thử CircleFinder "
                                   "AnnulusROI(160, 120, 55, 90), 24 caliper: RANSAC phải loại đúng 3 điểm."}

    # Thêm ở buổi 6, cũng đặt cuối vì cùng lý do.
    img, parts = parts_image()
    cv2.imwrite(str(OUT / "parts.png"), img)
    gt["parts"] = {"polarity": "dark", "blur_sigma": 1.0, "items": parts,
                   "note": "Vật tối trên nền sáng. Thử Blob polarity=dark, softness=160, ngưỡng fixed 120: "
                           "5 vật đo được, 'bui' bị min_area loại, 'bi_cat' chạm mép ảnh (exclude_border)."}

    (OUT / "ground_truth.json").write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã tạo {len(list(OUT.glob('*.png')))} ảnh trong {OUT}")


if __name__ == "__main__":
    main()
