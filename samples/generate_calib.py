"""Ảnh mẫu buổi 18: camera giả lập nghiêng 10°, chụp tấm mẫu rồi chụp chi tiết ở nhiều chỗ + job đo bằng mm.

Chạy:  python samples/generate_calib.py
Kết quả: samples/calib/tam_mau.png, samples/calib/vat/*.png, samples/calib/ground_truth.json,
         vision_toolkit/jobs/buoi18_do_mm.json, vision_toolkit/jobs/buoi19_do_mm_ca_thu_muc.json

Kích thước chi tiết và dung sai đều là SỐ TỰ ĐẶT.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.synthetic import PART, part_pipeline, part_scene, plane_camera, render_plane, target_scene     # noqa: E402
from vision_toolkit.calibration.target import calibrate_from_image                                        # noqa: E402
from vision_toolkit.io.job_config import Job, RunConfig, save_job                              # noqa: E402
from vision_toolkit.io.pipeline_file import save_pipeline                                                 # noqa: E402

OUT = ROOT / "samples" / "calib"
JOB = ROOT / "vision_toolkit" / "jobs" / "buoi18_do_mm.json"
JOB_FULL = JOB.with_name("buoi19_do_mm_ca_thu_muc.json")
CAMERA = dict(tilt=10.0, pitch=3.0, Z=400.0, f=2300.0)
# tên: (dời mm, xoay °, thay đổi so với bản vẽ, mô tả)
PARTS = {
    "vat_giua": ((0.0, 0.0), 0.0, {}, "ảnh train: chi tiết ở giữa"),
    "vat_trai": ((-26.0, 8.0), 4.0, {}, "cùng chi tiết, dời sang trái: số px đổi, số mm không đổi"),
    "vat_phai": ((26.0, -8.0), -5.0, {}, "cùng chi tiết, dời sang phải"),
    "loi_ranh_rong": ((-18.0, -6.0), 3.0, {"slot_width": 10.3}, "LỖI: rãnh 10.3 mm thay vì 10"),
}


def main():
    (OUT / "vat").mkdir(parents=True, exist_ok=True)
    # Lưới 160×100 mm có gốc ở chấm O (cột 7, hàng 4): dời để tâm lưới vào giữa ảnh
    board = render_plane(plane_camera(shift=(-10, -10), **CAMERA), target_scene(), seed=180)
    cv2.imwrite(str(OUT / "tam_mau.png"), board)
    calib, _ = calibrate_from_image(board, source="samples/calib/tam_mau.png")
    print(calib.summary())
    gt = {"note": "mm; số tự đặt", "camera": CAMERA, "part": PART, "images": {}}
    train = None
    for k, (name, (shift, roll, kw, desc)) in enumerate(PARTS.items()):
        img = render_plane(plane_camera(shift=shift, roll=roll, **CAMERA), part_scene(**kw), seed=181 + k)
        cv2.imwrite(str(OUT / "vat" / f"{name}.png"), img)
        gt["images"][name] = {"shift_mm": shift, "roll_deg": roll, "description": desc, **kw}
        train = img if train is None else train
    (OUT / "ground_truth.json").write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
    pipe = part_pipeline(train, plane_camera(**CAMERA), calib)
    save_pipeline(JOB, pipe, "samples/calib/vat/vat_giua.png")
    # Buổi 19: cùng Pipeline đó + cách chạy cả thư mục, mở lên là chạy được ngay
    pipe.name = "do_mm_ca_thu_muc"
    save_job(JOB_FULL, Job(pipe, "samples/calib/vat/vat_giua.png", RunConfig("samples/calib/vat", "viet_nam", "tat_ca")))
    print(f"Đã ghi {len(PARTS) + 1} ảnh vào {OUT} và job {JOB.name}, {JOB_FULL.name}")


if __name__ == "__main__":
    main()
