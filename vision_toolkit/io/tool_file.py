"""Lưu / nạp một Tool + ROI ra file JSON (buổi 10). Mầm của file Job ở Giai đoạn 5.

Định dạng (đọc được bằng mắt, sửa tay được, git diff được):

    {
      "format": "vision_toolkit.tool",
      "version": 1,
      "tool": {"tool": "Caliper", "params": {"mode": "pair", "filter_sigma": 1.0, ...}},
      "roi":  {"type": "RotatedRectROI", "cx": 120.0, "cy": 80.0, "width": 60.0, "height": 20.0, "angle_deg": 30.0},
      "image": "D:/.../bar_slanted.png"          (tùy chọn: ảnh đang mở lúc lưu, chỉ để tham khảo)
    }

Vì sao JSON mà không phải pickle (cách "lưu đối tượng Python" có sẵn):
    - pickle gắn chặt vào tên lớp/module lúc lưu: đổi tên file .py là không mở được file cũ nữa;
      nạp pickle của người khác còn có thể chạy code lạ (không an toàn).
    - JSON chỉ chứa dữ liệu. Tool.from_dict kiểm tra lại từng tham số qua Param.validate như lúc tạo bằng tay.
    - "version" để sau này đổi định dạng vẫn đọc được file cũ.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..core.roi import ROI
from ..core.tool import Tool
from .. import tools as _tools  # noqa: F401  nạp mọi Tool vào Tool._registry (nếu không: "Không biết Tool")

FORMAT = "vision_toolkit.tool"
VERSION = 1


def tool_to_dict(tool: Tool, roi: ROI | None = None, image_path: str | None = None) -> dict:
    d = {"format": FORMAT, "version": VERSION, "tool": tool.to_dict(), "roi": roi.to_dict() if roi else None}
    if image_path:
        d["image"] = str(image_path)
    return d


def tool_from_dict(d: dict) -> tuple[Tool, ROI | None, dict]:
    """Trả về (tool, roi, info). info = các trường khác (image...)."""
    if d.get("format") != FORMAT:
        raise ValueError(f"Không phải file Tool của Vision Toolkit (format = {d.get('format')!r})")
    if d.get("version", 0) > VERSION:
        raise ValueError(f"File version {d['version']} mới hơn phần mềm (đọc được tới {VERSION})")
    tool = Tool.from_dict(d["tool"])
    roi = ROI.from_dict(d["roi"]) if d.get("roi") else None
    if roi is not None:
        tool.check_roi(roi)           # file sửa tay sai loại ROI: báo ngay lúc mở, không đợi lúc chạy
    info = {k: v for k, v in d.items() if k not in ("format", "version", "tool", "roi")}
    return tool, roi, info


def save_tool(path, tool: Tool, roi: ROI | None = None, image_path: str | None = None) -> Path:
    path = Path(path)
    path.write_text(json.dumps(tool_to_dict(tool, roi, image_path), ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


def load_tool(path) -> tuple[Tool, ROI | None, dict]:
    path = Path(path)
    try:
        d = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"File JSON hỏng ở dòng {exc.lineno}, cột {exc.colno}: {exc.msg}") from None
    return tool_from_dict(d)
