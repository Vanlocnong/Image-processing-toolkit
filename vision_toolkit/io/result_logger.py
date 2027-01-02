"""Ghi kết quả chạy hàng loạt ra CSV + ảnh overlay (buổi 15).

Mỗi lần chạy là MỘT thư mục mới, không bao giờ ghi đè lần trước:

    output/ket_qua/20261223_213000_tam_chi_tiet_do/
        ket_qua.csv     bảng NGANG: mỗi ảnh một dòng, mỗi số trong mục [Outputs] một cột  → người xem, lọc trong Excel
                        (job chưa chọn Outputs: mỗi Gauge một cột)
        chi_tiet.csv    bảng DỌC: mỗi con số một dòng (ảnh, bước, đại lượng, giá trị)     → Pivot, pandas, tìm nguyên nhân
        tong_hop.csv    mỗi phép đo một dòng: số ĐẠT, trung bình, σ, nhỏ nhất, lớn nhất
        job.json        bản sao Pipeline đã dùng: sau này còn biết số đo sinh ra từ dung sai nào
        overlay/        ảnh có vẽ kết quả (mặc định chỉ ảnh không ĐẠT)

Ba nguyên tắc:
    - Không đo được thì để TRỐNG, không ghi 0: số 0 sẽ lẫn vào trung bình mà không ai biết.
    - Cột lấy từ danh sách bước của Pipeline, không lấy từ ảnh đầu tiên: ảnh đầu bị LỖI thì bảng vẫn đủ cột.
    - Mục [Outputs] chỉ chọn cột (buổi 22). Kết luận, lý do và chi_tiet.csv vẫn tính trên MỌI bước: một phép đo không được chọn mà
      KHÔNG ĐẠT thì ảnh đó vẫn KHÔNG ĐẠT.
    - Ghi xong mỗi ảnh là đẩy ra đĩa (flush): chương trình tắt đột ngột vẫn còn mọi ảnh đã chạy.
"""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ..core.batch import BatchItem
from ..core.pipeline import DAT, KHONG_DAT, GaugeStep, Pipeline
from ..core.terminals import job_graph
from ..core.tool import draw_graphics
from .pipeline_file import save_pipeline


@dataclass(frozen=True)
class CsvStyle:
    """Dấu ngăn cột + dấu thập phân. Excel đọc CSV theo cài đặt vùng của Windows, không theo nội dung file."""
    label: str
    delimiter: str
    decimal: str


CSV_STYLES = {
    "quoc_te": CsvStyle("Quốc tế: cột ngăn bằng dấu phẩy, số 24.012", ",", "."),
    "viet_nam": CsvStyle("Windows tiếng Việt: cột ngăn bằng dấu chấm phẩy, số 24,012", ";", ","),
}
OVERLAYS = {"khong_dat": "Chỉ ảnh không ĐẠT", "tat_ca": "Mọi ảnh", "khong": "Không lưu"}
DIGITS = 6                            # số lẻ khi ghi: 1e-6 px, nhỏ hơn sai số đo hàng nghìn lần


@dataclass
class _Stats:
    """Trung bình / σ cộng dồn (Welford): không phải nhớ mọi số đo, và không mất chữ số như cách Σx² − (Σx)²/n."""
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    low: float = math.inf
    high: float = -math.inf
    passed: int = 0
    failed: int = 0
    missing: int = 0

    def add(self, x: float) -> None:
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)
        self.low, self.high = min(self.low, x), max(self.high, x)

    @property
    def sigma(self) -> float | None:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else None


def new_run_dir(parent: str | Path, job_name: str, now: datetime | None = None) -> Path:
    """Tạo thư mục mới cho lần chạy này. Hai lần chạy trong cùng một giây ⇒ thêm _2, _3..."""
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", job_name).strip(" .") or "pipeline"
    base = f"{now or datetime.now():%Y%m%d_%H%M%S}_{safe[:60]}"
    for k in range(1, 1000):
        d = Path(parent) / (base if k == 1 else f"{base}_{k}")
        try:
            d.mkdir(parents=True)           # exist_ok=False: đã có thì ném lỗi, nên không thể ghi đè
            return d
        except FileExistsError:
            continue
    raise FileExistsError(f"Không tạo được thư mục mới trong {parent}")


@dataclass(frozen=True)
class _Column:
    """Một cột số đo của ket_qua.csv, cũng là một dòng của tong_hop.csv. gauge: có thì mới có danh nghĩa, giới hạn, số ĐẠT."""
    name: str
    step: str
    output: str
    unit: str
    gauge: GaugeStep | None = None

    def read(self, result):
        """Số đo trên ảnh này, None = không đo được."""
        st = result.steps.get(self.step) if result is not None else None
        if st is None or not st.success:
            return None
        return st.result["measured"] if self.gauge is not None else result.outputs.get(self.name)


def _columns(pipeline: Pipeline) -> list[_Column]:
    gauges = {s.name: s for s in pipeline.steps if isinstance(s, GaugeStep)}
    graph = job_graph(pipeline)
    if not pipeline.outputs:
        return [_Column(n, n, "measured", graph.node(n).output("measured").unit, g) for n, g in gauges.items()]
    return [_Column(o.name, o.source, o.output, graph.node(o.source).output(o.output).unit,
                    gauges.get(o.source) if o.output == "measured" else None) for o in pipeline.outputs]


@dataclass
class ResultLogger:
    """Dùng như file: `with ResultLogger(thu_muc, pipeline) as log: run_batch(pipeline, nguon, log.add)`.

    folder   thư mục RỖNG hoặc chưa có (lấy từ new_run_dir)
    source   ghi vào job.json: lô ảnh này lấy từ đâu
    run      ghi vào job.json: RunConfig.to_dict() đã dùng, để mở lại bản sao là chạy lại được y như lần đó (buổi 19)
    """
    folder: Path
    pipeline: Pipeline
    style: str = "quoc_te"
    overlays: str = "khong_dat"
    source: str = ""
    run: dict = field(default_factory=dict)
    _stats: dict[str, _Stats] = field(default_factory=dict, init=False)

    def __post_init__(self):
        if self.style not in CSV_STYLES:
            raise ValueError(f"Kiểu CSV {self.style!r} không có. Chọn: {list(CSV_STYLES)}")
        if self.overlays not in OVERLAYS:
            raise ValueError(f"Lựa chọn overlay {self.overlays!r} không có. Chọn: {list(OVERLAYS)}")
        self.folder = Path(self.folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._csv_style = CSV_STYLES[self.style]
        self._cols = _columns(self.pipeline)
        self._stats = {c.name: _Stats() for c in self._cols}
        self._files = []
        try:
            save_pipeline(self.folder / "job.json", self.pipeline, extra={"image_source": self.source, "run": self.run})
            self._wide = self._open("ket_qua.csv", ["stt", "thoi_gian", "anh", "ket_luan", "ly_do", "ms"]
                                    + [c.name for c in self._cols])
            self._long = self._open("chi_tiet.csv", ["stt", "anh", "buoc", "tool", "trang_thai", "dai_luong", "gia_tri",
                                                     "don_vi", "gioi_han_duoi", "gioi_han_tren", "ghi_chu"])
        except BaseException:
            self._close_files()
            raise

    def __enter__(self) -> "ResultLogger":
        return self

    def __exit__(self, *exc) -> None:
        """Ghi tong_hop.csv cả khi dừng giữa chừng: phần đã chạy vẫn có giá trị."""
        self._close_files()
        self._write_summary()

    # --- ghi -------------------------------------------------------------------------------------
    def add(self, item: BatchItem, image: np.ndarray | None = None) -> None:
        """Ghi một ảnh. Gọi trực tiếp từ run_batch(on_item=...)."""
        steps = item.result.steps if item.result is not None else {}
        cells = []
        for c in self._cols:
            x, stats = c.read(item.result), self._stats[c.name]
            cells.append(x)
            if x is None:
                stats.missing += 1
                continue
            ok = x if isinstance(x, bool) else steps[c.step].result.passed if c.gauge is not None else None
            if not isinstance(x, (bool, str)):
                stats.add(x)
            if ok is not None:
                stats.passed += bool(ok)
                stats.failed += not ok
        now = datetime.now().isoformat(sep=" ", timespec="seconds")
        self._row(self._wide, [item.index, now, item.name, item.verdict, " | ".join(item.reasons),
                               round(item.elapsed_ms, 1), *cells])
        if item.result is None:
            self._row(self._long, [item.index, item.name, "", "", item.verdict, "", None, "", None, None, item.error])
        for name, st in steps.items():
            head = [item.index, item.name, name, st.result.tool_name, st.status]
            for quantity, value, unit, lo, hi in _quantities(st):
                self._row(self._long, [*head, quantity, value, unit, lo, hi, st.result.message])
        for f in self._files:
            f.flush()
        if image is not None and item.result is not None and (
                self.overlays == "tat_ca" or (self.overlays == "khong_dat" and item.verdict != DAT)):
            self._save_overlay(item, image)

    def _save_overlay(self, item: BatchItem, image: np.ndarray) -> None:
        """Tên có số thứ tự: a.png và a.bmp trong cùng thư mục không đè lên nhau."""
        d = self.folder / "overlay"
        d.mkdir(exist_ok=True)
        ok, buf = cv2.imencode(".png", draw_graphics(image if item.result.image is None else item.result.image, item.result.graphics()))
        if not ok:
            raise OSError(f"Không mã hóa được overlay của {item.name}")
        (d / f"{item.index:04d}_{Path(item.name).stem}.png").write_bytes(buf.tobytes())   # đường dẫn có dấu vẫn ghi được

    def _write_summary(self) -> None:
        with self._create("tong_hop.csv") as f:
            w = self._writer(f)
            self._row(w, ["phep_do", "don_vi", "danh_nghia", "gioi_han_duoi", "gioi_han_tren", "so_dat", "so_khong_dat",
                          "khong_do_duoc", "trung_binh", "sigma", "nho_nhat", "lon_nhat"])
            for c in self._cols:
                s, g = self._stats[c.name], c.gauge
                nominal, (lo, hi) = (g.tool.nominal, g.tool.limits()) if g else (None, (None, None))
                has = s.n > 0
                judged = g is not None or s.passed + s.failed > 0 or c.output == "passed"       # số thường không có ĐẠT / KHÔNG ĐẠT: để trống, không ghi 0
                self._row(w, [c.name, c.unit, nominal, lo, hi, s.passed if judged else None, s.failed if judged else None, s.missing,
                              s.mean if has else None, s.sigma, s.low if has else None, s.high if has else None])

    # --- file ------------------------------------------------------------------------------------
    def _create(self, name: str):
        # newline="": module csv tự viết \r\n; thiếu nó thì trên Windows cứ một dòng dữ liệu lại xen một dòng trống.
        # utf-8-sig: 3 byte BOM ở đầu file, dấu hiệu để Excel đọc đúng tiếng Việt.
        # "x": file đã có thì báo lỗi, không ghi đè.
        return open(self.folder / name, "x", newline="", encoding="utf-8-sig")

    def _writer(self, f):
        return csv.writer(f, delimiter=self._csv_style.delimiter)

    def _open(self, name: str, header: list[str]):
        f = self._create(name)
        self._files.append(f)
        w = self._writer(f)
        w.writerow(header)
        f.flush()
        return w

    def _row(self, writer, values) -> None:
        writer.writerow([self._cell(v) for v in values])

    def _cell(self, v) -> str:
        if v is None:
            return ""
        if isinstance(v, bool):
            return DAT if v else KHONG_DAT
        if isinstance(v, (float, np.floating)):
            text = f"{v:.{DIGITS}f}".rstrip("0").rstrip(".")
            return ("0" if text == "-0" else text).replace(".", self._csv_style.decimal)
        return str(v)

    def _close_files(self) -> None:
        for f in self._files:
            f.close()


def _quantities(st) -> list[tuple]:
    """(đại lượng, giá trị, đơn vị, giới hạn dưới, trên) của một bước. Bước lỗi vẫn có một dòng, giá trị trống.
    Tham số nhận qua dây ghi trước, tên "nhan:threshold", kèm giới hạn của dây: sau này còn biết ảnh đó đo bằng ngưỡng bao nhiêu."""
    v = st.result.values
    got = [(f"nhan:{n}", r.value, "", r.low, r.high) for n, r in st.received.items()]
    if not st.success:
        return got or [("", None, "", None, None)]
    if st.kind == "gauge":
        return [("measured", v["measured"], v["unit"], v["lower"], v["upper"])]
    rows = [(k, x, st.result.code_units.get(k, ""), None, None) for k, x in v.items()
            if isinstance(x, (int, float, np.number)) and not isinstance(x, bool) and math.isfinite(x)]
    if isinstance(v.get("text"), str):                       # CodeReader, Ocr (buổi 24)
        rows.insert(0, ("text", v["text"], "", None, None))
    return got + rows or [("", None, "", None, None)]

