"""Cấu hình job: MỘT file .json giữ đủ thứ để hôm sau mở lên là chạy được ngay (buổi 19).

    file job = Pipeline (đo gì, dung sai, tư thế train, hiệu chuẩn)      ← core/pipeline.py, có từ buổi 11
             + ảnh train ("image")
             + "run": thư mục ảnh, kiểu CSV, lưu overlay nào               ← RunConfig, thêm ở buổi 19

Vì sao thêm một mục vào file Pipeline thay vì đẻ ra loại file mới: một job một file thì không bao giờ có chuyện chép thiếu, và mọi
file job cũ vẫn mở được (không có "run" thì hỏi như trước). Mục "run" không ảnh hưởng tới số đo, nên Pipeline không cần biết nó.

    job = load_job("job.json")
    job.pipeline, job.run.image_folder
    save_job("job.json", job)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from ..core.pipeline import Pipeline
from .pipeline_file import load_pipeline, pipeline_dict, write_text_safely
from .result_logger import CSV_STYLES, OVERLAYS


@dataclass(frozen=True)
class RunConfig:
    """Cách chạy cả thư mục. None = job không quy định, nơi chạy tự chọn mặc định.

    image_folder ghi như đường dẫn ảnh train: ảnh mẫu đi kèm thì tương đối, còn lại là đường dẫn đầy đủ.
    KHÔNG kiểm tra thư mục có tồn tại ở đây: ổ đĩa rời chưa cắm thì vẫn phải mở được job để xem và sửa.
    """
    image_folder: str | None = None
    csv_style: str | None = None
    overlays: str | None = None

    def __post_init__(self):
        if self.image_folder is not None and (not isinstance(self.image_folder, str) or not self.image_folder.strip()):
            raise ValueError(f"run.image_folder phải là đường dẫn thư mục, nhận {self.image_folder!r}")
        for name, value, allowed in (("csv_style", self.csv_style, CSV_STYLES), ("overlays", self.overlays, OVERLAYS)):
            if value is not None and (not isinstance(value, str) or value not in allowed):
                raise ValueError(f"run.{name} = {value!r} không có. Chọn: {list(allowed)}")

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @staticmethod
    def from_dict(d) -> "RunConfig":
        """Gõ nhầm tên mục (sửa file bằng tay) thì báo lỗi: im lặng bỏ qua là chạy với cài đặt khác điều người dùng tưởng."""
        if not isinstance(d, dict):
            raise ValueError(f"Mục \"run\" phải là một nhóm {{...}}, nhận {d!r}")
        known = [f.name for f in fields(RunConfig)]
        extra = [k for k in d if k not in known]
        if extra:
            raise ValueError(f"Mục \"run\" có tên lạ {extra}. Chỉ nhận: {known}")
        return RunConfig(**d)


@dataclass
class Job:
    pipeline: Pipeline
    image: str | None = None                   # ảnh train, dạng ghi trong file
    run: RunConfig = field(default_factory=RunConfig)
    notes: dict = field(default_factory=dict)  # mục khác trong file (ghi chú tự thêm): giữ lại khi lưu

    def to_dict(self) -> dict:
        return pipeline_dict(self.pipeline, self.image, {**self.notes, "run": self.run.to_dict()})


# Tên phần trong file → cách gọi cho người dùng, để hộp thoại "chưa lưu" nói rõ cái gì đã đổi
_PARTS = {"steps": "các bước (dung sai, tham số, code, tư thế train)", "calibration": "hiệu chuẩn px → mm",
          "outputs": "mục [Outputs]", "image": "ảnh train", "run": "cách chạy thư mục (thư mục ảnh, kiểu CSV, overlay)", "name": "tên"}


def changed_parts(old: dict, new: dict) -> list[str]:
    """Phần nào khác nhau giữa hai Job.to_dict(). Rỗng = không có gì phải lưu.

    So nội dung thay vì bật cờ "đã sửa" ở từng nút: quên bật cờ ở một chỗ là mất việc của người dùng; và sửa 24 → 25 → 24
    thì đúng là không có gì để lưu.
    """
    old, new = (json.loads(json.dumps(d)) for d in (old, new))       # tuple / list, int / float về cùng một dạng như trong file
    skip = ("format", "version")
    keys = [k for k in {**old, **new} if k not in skip and old.get(k) != new.get(k)]
    return list(dict.fromkeys(_PARTS.get(k, "ghi chú") for k in keys))


def save_job(path, job: Job) -> Path:
    return write_text_safely(path, json.dumps(job.to_dict(), ensure_ascii=False, indent=2))


def load_job(path) -> Job:
    """File hỏng hoặc sai cấu hình: ValueError nói rõ chỗ sai."""
    pipe, info = load_pipeline(path)
    run = RunConfig.from_dict(info.pop("run", {}))
    info.pop("image_source", None)             # bản sao job trong thư mục kết quả buổi 15: chỉ nói về lần chạy đó
    return Job(pipe, info.pop("image", None), run, info)
