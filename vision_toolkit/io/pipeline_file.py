"""Lưu / nạp Pipeline ra file JSON (buổi 11). Cùng cách làm với io/tool_file.py.

    {
      "format": "vision_toolkit.pipeline", "version": 1, "name": "tam_chi_tiet",
      "steps": [
        {"type": "tool", "name": "dinh_vi", "tool": {...}, "roi": null, "fixture": null},
        {"type": "fixture", "name": "fx_mau", "sources": ["dinh_vi"],
         "train_pose": {"tx": 190.0, "ty": 170.0, "angle_deg": 0.01, "scale": 1.0}},
        {"type": "tool", "name": "lo_trai", "tool": {...}, "roi": {"type": "AnnulusROI", ...}, "fixture": "fx_mau"},
        ...
      ],
      "image": "samples/plate/train.png"      (tùy chọn: ảnh train, chỉ để tham khảo / mở lại)
    }

"calibration": {...} (buổi 18, tùy chọn): phép đổi px → mm của camera chạy job này, xem calibration/pixel_to_mm.py.

train_pose được lưu ⇒ mở file là chạy được ngay, không cần ảnh train. ROI trong file là tọa độ ẢNH TRAIN.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..core.pipeline import Pipeline
from .. import tools as _tools  # noqa: F401  nạp mọi Tool vào Tool._registry, nếu không from_dict báo "Không biết Tool"


def save_pipeline(path, pipeline: Pipeline, image_path: str | None = None, extra: dict | None = None) -> Path:
    """extra: ghi chú thêm vào file (vd. nguồn ảnh của lô), khi mở lại nằm trong info."""
    d = {**pipeline.to_dict(), **{k: v for k, v in (extra or {}).items() if v}}
    if image_path:
        d["image"] = str(image_path)
    path = Path(path)
    path.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_pipeline(path) -> tuple[Pipeline, dict]:
    """Trả về (pipeline, info). info = các trường khác (image...)."""
    path = Path(path)
    try:
        d = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"File JSON hỏng ở dòng {exc.lineno}, cột {exc.colno}: {exc.msg}") from None
    info = {k: v for k, v in d.items() if k not in ("format", "version", "name", "steps", "calibration")}
    return Pipeline.from_dict(d), info
