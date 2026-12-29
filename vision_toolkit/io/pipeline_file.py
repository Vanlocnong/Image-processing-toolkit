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

"run": {...} (buổi 19, tùy chọn): cách chạy cả thư mục, xem io/job_config.py.
"calibration": {...} (buổi 18, tùy chọn): phép đổi px → mm của camera chạy job này, xem calibration/pixel_to_mm.py.

"links" trong một bước tool (buổi 22, tùy chọn): tham số lấy giá trị từ số đo của bước trên, xem ParamLink ở core/links.py.
"code" trong một bước tool, và bước {"type": "script", "code": "...", "inputs": [...]} (buổi 23, tùy chọn): xem core/script.py. Đọc file KHÔNG chạy code, và
Pipeline đọc từ file có code_allowed = False: nơi gọi phải tự bật khi tin file đó.
"outputs": [...] (buổi 22, tùy chọn): các số báo ra ngoài, theo thứ tự cột của ket_qua.csv.

train_pose được lưu ⇒ mở file là chạy được ngay, không cần ảnh train. ROI trong file là tọa độ ẢNH TRAIN.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from ..core.pipeline import Pipeline
from .. import tools as _tools  # noqa: F401  nạp mọi Tool vào Tool._registry, nếu không from_dict báo "Không biết Tool"


def write_text_safely(path, text: str) -> Path:
    """Ghi ra file tạm CÙNG thư mục rồi đổi tên đè lên file thật (buổi 19).

    Ghi thẳng thì file cũ bị xóa trắng trước khi ghi: mất điện hoặc đầy đĩa đúng lúc đó là mất cả job. Đổi tên trong cùng một ổ
    đĩa là một thao tác trọn vẹn: hoặc còn file cũ, hoặc đã có file mới, không có trạng thái dở dang.
    """
    path = Path(path)
    if path.exists() and not os.access(path, os.W_OK):      # đổi tên có thể đè được cả file chỉ đọc (Linux): tôn trọng ý người đặt
        raise PermissionError(f"File chỉ đọc: {path}")
    fd, tmp = tempfile.mkstemp(prefix=".luu_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())                            # đẩy hẳn ra đĩa rồi mới đổi tên
        os.chmod(tmp, path.stat().st_mode & 0o777 if path.exists() else 0o644)      # mkstemp tạo file chỉ mình chủ đọc được
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def pipeline_dict(pipeline: Pipeline, image_path: str | None = None, extra: dict | None = None) -> dict:
    """Nội dung file. extra không đè được các trường của Pipeline."""
    d = pipeline.to_dict()
    d.update({k: v for k, v in (extra or {}).items() if v and k not in d})
    if image_path:
        d["image"] = str(image_path)
    return d


def save_pipeline(path, pipeline: Pipeline, image_path: str | None = None, extra: dict | None = None) -> Path:
    """extra: ghi chú thêm vào file (vd. nguồn ảnh của lô), khi mở lại nằm trong info."""
    return write_text_safely(path, json.dumps(pipeline_dict(pipeline, image_path, extra), ensure_ascii=False, indent=2))


def load_pipeline(path) -> tuple[Pipeline, dict]:
    """Trả về (pipeline, info). info = các trường khác (image...)."""
    path = Path(path)
    try:
        d = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"File JSON hỏng ở dòng {exc.lineno}, cột {exc.colno}: {exc.msg}") from None
    info = {k: v for k, v in d.items() if k not in ("format", "version", "name", "steps", "calibration", "outputs")}
    return Pipeline.from_dict(d), info
