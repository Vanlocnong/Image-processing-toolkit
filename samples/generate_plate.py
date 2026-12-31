"""Buổi 11 — sinh ảnh "tấm chi tiết" ở nhiều tư thế + file Pipeline mẫu.

Chạy:  python samples/generate_plate.py
Kết quả:
    samples/plate/*.png                  ảnh 640×480: train + 6 ảnh vật lệch + 5 ảnh lỗi
    samples/plate/ground_truth.json      tư thế thật (x, y, góc) của tấm trong từng ảnh + kích thước thật
    vision_toolkit/jobs/buoi12_do_luong.json       như trên + 7 phép đo có dung sai (Gauge)
    vision_toolkit/jobs/buoi25_dung_hinh.json      buổi 11 + ba góc tấm, tâm tấm, trục giữa dựng từ các cạnh
    vision_toolkit/jobs/buoi11_tam_chi_tiet.json   Pipeline đã train trên train.png (mở bằng viewer: Pipeline ▸ Mở)

Tư thế = (x tâm tấm, y tâm tấm, góc°), θ > 0 = quay cùng chiều kim đồng hồ trên màn hình.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))      # import được tests.synthetic (editable install chỉ map vision_toolkit)
from tests.synthetic import PLATE, geometry_pipeline, make_plate, plate_gauge_pipeline, plate_pipeline        # noqa: E402
from vision_toolkit.io.pipeline_file import save_pipeline           # noqa: E402

OUT = ROOT / "samples" / "plate"
JOB = ROOT / "vision_toolkit" / "jobs" / "buoi11_tam_chi_tiet.json"
JOB12 = JOB.with_name("buoi12_do_luong.json")
JOB25 = JOB.with_name("buoi25_dung_hinh.json")
TRAIN_POSE = (320.0, 240.0, 0.0)

IMAGES = {
    "train":            (TRAIN_POSE, {}, "ảnh dạy (train): tấm nằm thẳng giữa ảnh"),
    "lech_1_doi":       ((346.3, 221.7, 0.0), {}, "chỉ dời, không xoay"),
    "lech_2_xoay_nho":  ((311.8, 252.4, 6.5), {}, "dời + xoay 6.5°"),
    "lech_3_xoay_am":   ((333.1, 236.9, -17.3), {}, "xoay −17.3°"),
    "lech_4_xoay_lon":  ((318.6, 243.2, 38.0), {}, "xoay 38°"),
    "lech_5_nguoc":     ((324.4, 238.1, 176.0), {}, "đặt ngược đầu (176°)"),
    "lech_6_xoay_lech": ((300.5, 248.8, -41.2), {}, "xoay −41.2°, lệch trái"),
    "loi_mat_dau_F":    ((329.0, 241.5, 20.0), {"mark": False}, "LỖI: thiếu dấu định vị F ⇒ Fixture phải báo lỗi"),
    "loi_vet_ban":      ((308.2, 247.6, -12.0), {"spot": True}, "LỖI: vết bẩn r = 4 px trong vùng soi"),
    "loi_ranh_27":      ((337.5, 233.0, 9.0), {"slot_width": 27.0}, "LỖI: rãnh rộng 27 px thay vì 24"),
    # buổi 12 (thêm ở CUỐI: seed = 100 + thứ tự, chèn giữa sẽ làm đổi nhiễu của các ảnh cũ)
    "loi_lo_khoan_lech": ((315.2, 244.7, -8.0), {"hole_shift": (0.0, 1.0)},
                          "LỖI: lỗ phải khoan lệch 1 px ra xa cạnh trên (khoảng cách 2 lỗ gần như không đổi)"),
    "loi_lo_nho":       ((327.4, 236.1, 14.0), {"hole_r": 21.5}, "LỖI: lỗ phải r = 21.5 thay vì 22"),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = {"note": "pose = (x tâm tấm, y tâm tấm, góc độ); kích thước trong hệ tọa độ tấm (u, v), gốc ở tâm tấm",
          "plate": {k: v for k, v in PLATE.items()}, "noise_sigma": 2.0, "blur_sigma": 1.0, "images": {}}
    train = None
    for i, (name, (pose, kw, desc)) in enumerate(IMAGES.items()):
        img = make_plate(pose, seed=100 + i, **kw)
        cv2.imwrite(str(OUT / f"{name}.png"), img)
        gt["images"][name] = {"pose": list(pose), "description": desc, **kw}
        if name == "train":
            train = img
        print(f"{name:18s} {pose}  {desc}")
    (OUT / "ground_truth.json").write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
    p = plate_pipeline(train, TRAIN_POSE)
    save_pipeline(JOB, p, "samples/plate/train.png")
    save_pipeline(JOB12, plate_gauge_pipeline(train, TRAIN_POSE), "samples/plate/train.png")
    save_pipeline(JOB25, geometry_pipeline(train, TRAIN_POSE), "samples/plate/train.png")
    print(f"Đã ghi {JOB25.relative_to(ROOT)}")
    print(f"Đã ghi {JOB12.relative_to(ROOT)}")
    print(f"Đã ghi {JOB.relative_to(ROOT)}: {p}")


if __name__ == "__main__":
    main()
