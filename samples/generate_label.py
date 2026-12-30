"""Ảnh mẫu buổi 24: nhãn dán có Data Matrix, Code 128 và số sê-ri in, kèm bảng chữ để dạy và job đọc cả ba rồi so với nhau.

Chạy:  python samples/generate_label.py
Kết quả: samples/ma_va_chu/*.png, samples/ma_va_chu/ground_truth.json, vision_toolkit/jobs/buoi24_ma_va_chu.json

Mọi số sê-ri là SỐ TỰ ĐẶT ("VT" = Vision Toolkit), không lấy từ sản phẩm nào.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.synthetic import label_pipeline, make_font_sheet, make_label, taught_font        # noqa: E402
from vision_toolkit.io.pipeline_file import save_pipeline                                   # noqa: E402

OUT = ROOT / "samples" / "ma_va_chu"
JOB = ROOT / "vision_toolkit" / "jobs" / "buoi24_ma_va_chu.json"
# tên: (tham số make_label, kết luận đúng, mô tả)
IMAGES = {
    "train": ({}, "ĐẠT", "nhãn tốt, ảnh train"),
    "tot_xoay": ({"pose": (301.4, 251.2, -14.0)}, "ĐẠT", "nhãn dán lệch 14°"),
    "tot_nguoc": ({"pose": (330.7, 233.9, 171.0), "code": "VT24B30562"}, "ĐẠT", "nhãn dán ngược, số sê-ri khác"),
    "tot_sang_lech": ({"pose": (311.3, 243.1, 5.0), "grad": 0.9, "code": "VT25C41903"}, "ĐẠT", "đèn lệch: bên phải sáng gấp 2.6 lần bên trái"),
    "tot_xuoc_nhe": ({"pose": (322.2, 238.8, 2.0), "scratch": 4}, "ĐẠT", "mã 2D xước nhẹ: vẫn đọc được nhờ sửa lỗi, phần sửa lỗi còn dư tụt xuống"),
    "loi_in_nham": ({"pose": (327.9, 236.4, 3.0), "printed": "VT24A00178"}, "KHÔNG ĐẠT", "chữ in ...178, mã ghi ...187"),
    "loi_mat_chu": ({"pose": (316.1, 247.7, -4.0), "skip": (9,)}, "KHÔNG ĐẠT", "mất ký tự cuối"),
    "loi_chu_nhoe": ({"pose": (324.6, 241.3, 1.5), "smudge": 6}, "KHÔNG ĐẠT", "ký tự thứ 7 bị nhòe: phải ghi ?, không được đoán"),
    "loi_ma_hong": ({"pose": (318.5, 235.2, -2.0), "scratch": 17}, "LỖI", "mã 2D xước nặng, không đọc được nên không có gì để so"),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sheets = [make_font_sheet(k) for k in range(3)]
    (OUT / "bang_chu").mkdir(exist_ok=True)                      # thư mục riêng: chạy cả thư mục nhãn thì không vướng bảng chữ
    for k, sheet in enumerate(sheets, 1):
        cv2.imwrite(str(OUT / "bang_chu" / f"bang_chu_{k}.png"), sheet)
    gt = {}
    for i, (name, (kw, verdict, desc)) in enumerate(IMAGES.items()):
        cv2.imwrite(str(OUT / f"{name}.png"), make_label(seed=240 + i, **kw))
        code = kw.get("code", "VT24A00187")
        printed = "".join("" if k in kw.get("skip", ()) else c for k, c in enumerate(kw.get("printed", code)))
        gt[name] = {"pose": list(kw.get("pose", (320.0, 240.0, 0.0))), "code": code, "printed": printed, "verdict": verdict, "description": desc}
    (OUT / "ground_truth.json").write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
    train = cv2.imread(str(OUT / "train.png"), cv2.IMREAD_UNCHANGED)
    save_pipeline(JOB, label_pipeline(train, taught_font(sheets)), "samples/ma_va_chu/train.png")
    print(f"Đã ghi {len(IMAGES)} nhãn, bảng chữ vào {OUT} và job {JOB.name}")


if __name__ == "__main__":
    main()
