"""Ảnh mẫu buổi 26: tấm chi tiết buổi 11 có màu, chụp bằng cảm biến Bayer giả lập, và job đo thẳng trên ảnh Bayer.

Chạy:  python samples/generate_bayer.py
Kết quả:
    samples/bayer/*.png              ảnh Bayer RGGB 8 bit cho job vision_toolkit/jobs/buoi26_anh_bayer.json
    samples/bayer/kieu/*.png         cùng một cảnh, đủ bốn kiểu Bayer
    samples/bayer/raw/*.raw + .json  file RAW 10 bit và 12 bit (nén MIPI) kèm cấu hình
    samples/bayer/ground_truth.json  tư thế và kết luận đúng

Cấu hình RAW ở đây là định dạng tự đặt, không lấy từ sản phẩm nào.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.synthetic import BAYER_GAINS, bayer_pipeline, make_bayer, make_plate        # noqa: E402
from vision_toolkit.io.pipeline_file import save_pipeline                             # noqa: E402
from vision_toolkit.io.raw_file import RawConfig, save_raw                            # noqa: E402

OUT = ROOT / "samples" / "bayer"
JOB = ROOT / "vision_toolkit" / "jobs" / "buoi26_anh_bayer.json"
IMAGES = {
    "train":           ((320.0, 240.0, 0.0), {}, "ĐẠT", "ảnh train"),
    "lech_2_xoay_nho": ((311.8, 252.4, 6.5), {}, "ĐẠT", "dời + xoay 6.5°"),
    "lech_4_xoay_lon": ((318.6, 243.2, 38.0), {}, "ĐẠT", "xoay 38°"),
    "loi_ranh_27":     ((337.5, 233.0, 9.0), {"slot_width": 27.0}, "KHÔNG ĐẠT", "rãnh rộng 27 px thay vì 24"),
    "loi_mat_dau_F":   ((329.0, 241.5, 20.0), {"mark": False}, "LỖI", "thiếu dấu định vị F"),
}
RAWS = {"train": RawConfig(640, 480, 10, "RGGB", black_level=64, gain_r=BAYER_GAINS[0], gain_b=BAYER_GAINS[1]),
        "loi_ranh_27": RawConfig(640, 480, 12, "GRBG", "mipi", black_level=256, gain_r=BAYER_GAINS[0], gain_b=BAYER_GAINS[1])}


def main():
    for d in (OUT, OUT / "kieu", OUT / "raw"):
        d.mkdir(parents=True, exist_ok=True)
    gt, clean = {}, {}
    for i, (name, (pose, kw, verdict, desc)) in enumerate(IMAGES.items()):
        clean[name] = make_plate(pose, noise=0, **kw)
        cv2.imwrite(str(OUT / f"{name}.png"), make_bayer(clean[name], seed=260 + i))
        gt[name] = {"pose": list(pose), "verdict": verdict, "description": desc, **kw}
    (OUT / "ground_truth.json").write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
    for i, pattern in enumerate(("RGGB", "BGGR", "GBRG", "GRBG")):
        cv2.imwrite(str(OUT / "kieu" / f"{pattern.lower()}.png"), make_bayer(clean["train"], pattern, seed=270 + i))
    for i, (name, c) in enumerate(RAWS.items()):
        save_raw(OUT / "raw" / f"{name}.raw", make_bayer(clean[name], c.pattern, c.bits, c.black_level, seed=280 + i), c)
    save_pipeline(JOB, bayer_pipeline(make_bayer(clean["train"], seed=260)), "samples/bayer/train.png")
    print(f"Đã ghi {len(IMAGES) + 4} ảnh Bayer, {len(RAWS)} file RAW vào {OUT} và job {JOB.name}")


if __name__ == "__main__":
    main()
