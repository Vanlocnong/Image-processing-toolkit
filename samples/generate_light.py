"""Ảnh mẫu buổi 22: cùng tấm chi tiết buổi 11 nhưng đèn mạnh yếu khác nhau, và job có ngưỡng đi theo độ sáng nền.

Chạy:  python samples/generate_light.py
Kết quả: samples/anh_sang/*.png, samples/anh_sang/ground_truth.json, vision_toolkit/jobs/buoi22_nguong_theo_nen.json

Đèn mạnh gấp k lần: mọi mức xám nhân k rồi cộng nhiễu cảm biến (không nhân theo k) và bão hòa ở 255. Mọi con số là SỐ TỰ ĐẶT.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.synthetic import light_pipeline, make_plate, to_uint8        # noqa: E402
from vision_toolkit.io.pipeline_file import save_pipeline              # noqa: E402

OUT = ROOT / "samples" / "anh_sang"
JOB = ROOT / "vision_toolkit" / "jobs" / "buoi22_nguong_theo_nen.json"
# tên: (tư thế, k, có vết bẩn, kết luận đúng, mô tả)
IMAGES = {
    "tot_den_080":  ((311.8, 252.4, 6.5), 0.80, False, "ĐẠT", "tấm sạch, đèn yếu còn 80 %: ngưỡng cố định 160 báo hỏng oan"),
    "tot_den_100":  ((346.3, 221.7, 0.0), 1.00, False, "ĐẠT", "tấm sạch, đèn như lúc train"),
    "tot_den_120":  ((333.1, 236.9, -17.3), 1.20, False, "ĐẠT", "tấm sạch, đèn mạnh 120 %"),
    "vet_den_080":  ((308.2, 247.6, -12.0), 0.80, True, "KHÔNG ĐẠT", "có vết bẩn, đèn 80 %"),
    "vet_den_135":  ((324.4, 238.1, 9.0), 1.35, True, "KHÔNG ĐẠT", "có vết bẩn, đèn 135 %: vết sáng hơn 160 nên ngưỡng cố định bỏ lọt"),
    "den_hong_040": ((318.6, 243.2, 4.0), 0.40, True, "LỖI", "đèn hỏng, còn 40 %: ngưỡng tính ra nằm ngoài giới hạn"),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = {}
    for i, (name, (pose, k, spot, verdict, desc)) in enumerate(IMAGES.items()):
        clean = make_plate(pose, spot=spot, noise=0).astype(np.float64)
        cv2.imwrite(str(OUT / f"{name}.png"), to_uint8(clean * k, 2.0, 220 + i))
        gt[name] = {"pose": list(pose), "light": k, "spot": spot, "verdict": verdict, "description": desc}
    (OUT / "ground_truth.json").write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
    train = cv2.imread(str(ROOT / "samples" / "plate" / "train.png"), cv2.IMREAD_UNCHANGED)
    save_pipeline(JOB, light_pipeline(train), "samples/plate/train.png")
    print(f"Đã ghi {len(IMAGES)} ảnh vào {OUT} và job {JOB.name}")


if __name__ == "__main__":
    main()
