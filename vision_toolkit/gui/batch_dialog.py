"""Cửa sổ "Chạy cả thư mục" (buổi 15): chọn thư mục, bấm Chạy, xem bảng kết quả hiện dần, bấm đúp để mở ảnh.

Vì sao cần luồng phụ (QThread): mỗi ảnh mất vài trăm ms, cả lô mất nhiều phút. Chạy ngay trong luồng giao diện thì cửa sổ
đứng hình, không bấm Dừng được. Luồng phụ KHÔNG được đụng vào widget: nó chỉ phát tín hiệu (signal), Qt xếp tín hiệu vào
hàng đợi và luồng giao diện nhận lần lượt.

Buổi 19: ba lựa chọn của cửa sổ (thư mục, kiểu CSV, overlay) là RunConfig của job. Cửa sổ điền sẵn từ job, báo lại khi người dùng đổi
(config_changed) và có nút "Lưu vào job"; việc ghi file do viewer làm.

Luồng phụ chạy trên một BẢN SAO của Pipeline: đang chạy lô mà sửa dung sai trong viewer thì lô vẫn dùng dung sai lúc bấm Chạy.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QLocale, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from ..core.batch import BatchItem, BatchSummary, run_batch
from ..core.pipeline import DAT, Pipeline
from ..io.image_source import FolderSource
from ..io.job_config import RunConfig
from ..io.result_logger import CSV_STYLES, OVERLAYS, ResultLogger, new_run_dir
from . import app_paths

GREEN, RED = "#2E9E4F", "#C0392B"


class BatchWorker(QThread):
    item_done = Signal(object)            # (stt, tên, đường dẫn, kết luận, lý do, ms)
    finished_ok = Signal(object)          # BatchSummary
    failed = Signal(str)

    def __init__(self, pipeline: Pipeline, source: FolderSource, folder: Path, config: RunConfig, parent=None):
        super().__init__(parent)
        self.pipeline = Pipeline.from_dict(pipeline.to_dict())
        self.pipeline.code_allowed = pipeline.code_allowed      # bản sao chạy trong lô theo đúng quyền của job đang mở
        self.source, self.folder, self.config = source, folder, config

    def run(self):
        """Chạy trong luồng phụ. Dừng: requestInterruption() từ luồng giao diện, vòng lặp kiểm tra trước mỗi ảnh."""
        def on_item(item, image):
            log.add(item, image)
            # chỉ gửi vài chuỗi sang giao diện, không gửi PipelineResult: lô lớn không giữ RAM
            self.item_done.emit((item.index, item.name, item.path, item.verdict, "\n".join(item.reasons), item.elapsed_ms))
        try:
            with ResultLogger(self.folder, self.pipeline, self.config.csv_style, self.config.overlays,
                              self.source.description, self.config.to_dict()) as log:
                summary = run_batch(self.pipeline, self.source, on_item, self.isInterruptionRequested)
        except Exception as exc:              # đầy đĩa, mất quyền ghi...: báo lên giao diện, không để luồng chết im lặng
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.finished_ok.emit(summary)


class BatchDialog(QDialog):
    open_requested = Signal(object)       # Path ảnh người dùng bấm đúp
    config_changed = Signal(object)       # RunConfig: người dùng đổi lựa chọn, hoặc bấm Chạy
    save_requested = Signal()             # bấm "Lưu vào job"

    def __init__(self, pipeline: Pipeline, folder: Path | None = None, parent=None, config: RunConfig = RunConfig()):
        """folder: gợi ý khi job chưa ghi thư mục ảnh. config: phần "run" của job, được ưu tiên."""
        super().__init__(parent)
        self.setWindowTitle(f"Chạy cả thư mục — {pipeline.name}")
        self.resize(900, 560)
        self.pipeline = pipeline
        self.worker: BatchWorker | None = None
        self.run_dir: Path | None = None
        self.summary: BatchSummary | None = None
        self.paths: list[Path] = []

        lay = QVBoxLayout(self)
        form = QFormLayout()
        row = QHBoxLayout()
        saved = app_paths.resolve_image(config.image_folder)
        folder = saved or folder
        self.folder_edit = QLineEdit(str(folder) if folder else "")
        self.browse_btn = QPushButton("Chọn…")
        self.browse_btn.clicked.connect(self._browse)
        row.addWidget(self.folder_edit, 1)
        row.addWidget(self.browse_btn)
        form.addRow("Thư mục ảnh", row)
        self.style_combo = QComboBox()
        for key, st in CSV_STYLES.items():
            self.style_combo.addItem(st.label, key)
        self.style_combo.setToolTip("Excel đọc CSV theo cài đặt vùng của Windows. Chọn sai thì mọi thứ dồn vào một cột,\n"
                                    "hoặc số bị hiểu thành chữ / sai giá trị.")
        # Đoán theo Windows của máy này; người dùng vẫn đổi được
        comma = QLocale.system().decimalPoint() == ","
        self.style_combo.setCurrentIndex(self.style_combo.findData(config.csv_style or ("viet_nam" if comma else "quoc_te")))
        form.addRow("Kiểu CSV", self.style_combo)
        self.overlay_combo = QComboBox()
        for key, label in OVERLAYS.items():
            self.overlay_combo.addItem(label, key)
        self.overlay_combo.setCurrentIndex(self.overlay_combo.findData(config.overlays or "khong_dat"))
        form.addRow("Lưu ảnh có vẽ kết quả", self.overlay_combo)
        lay.addLayout(form)

        row = QHBoxLayout()
        self.run_btn = QPushButton("Chạy")
        self.run_btn.setStyleSheet("font-weight: bold; padding: 6px 24px")
        self.run_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton("Dừng")
        self.stop_btn.clicked.connect(self.stop)
        self.progress = QProgressBar()
        self.progress.setFormat("%v / %m ảnh")
        self.open_btn = QPushButton("Mở thư mục kết quả")
        self.open_btn.clicked.connect(self._open_run_dir)
        self.save_btn = QPushButton("Lưu vào job")
        self.save_btn.setToolTip("Ghi thư mục ảnh, kiểu CSV và lựa chọn overlay vào file job (cùng với Pipeline).\n"
                                 "Lần sau mở job là các ô này được điền sẵn.")
        self.save_btn.clicked.connect(self._save_to_job)
        for w in (self.run_btn, self.stop_btn):
            row.addWidget(w)
        row.addWidget(self.progress, 1)
        row.addWidget(self.open_btn)
        row.addWidget(self.save_btn)
        lay.addLayout(row)

        self.status = QLabel("Bấm Chạy để bắt đầu.")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.status)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["#", "Ảnh", "Kết luận", "ms", "Lý do"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        for col, width in enumerate((44, 210, 100, 56)):       # cố định: tự co giãn theo từng dòng mới thì lô lớn rất chậm
            self.table.setColumnWidth(col, width)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellDoubleClicked.connect(lambda r, _c: self.open_requested.emit(self.paths[r]))
        lay.addWidget(self.table, 1)
        hint = QLabel("Bấm đúp một dòng: mở ảnh đó trong viewer để xem ROI và số đo từng bước.")
        hint.setStyleSheet("color: gray")
        lay.addWidget(hint)
        self._set_running(False)
        self._shown = self.current_config()           # để phân biệt "người dùng đổi" với "ô chỉ mất focus"
        self.folder_edit.editingFinished.connect(self._edited)
        self.style_combo.currentIndexChanged.connect(self._edited)
        self.overlay_combo.currentIndexChanged.connect(self._edited)
        if saved is not None and not saved.is_dir():
            self._say(f"Không thấy thư mục ảnh ghi trong job: {saved}\nCắm lại ổ đĩa, hoặc bấm Chọn… để lấy thư mục khác.", RED)

    # --- cấu hình của job (buổi 19) ---

    def current_config(self) -> RunConfig:
        text = self.folder_edit.text().strip()
        return RunConfig(app_paths.image_ref(Path(text).absolute()) if text else None,
                         self.style_combo.currentData(), self.overlay_combo.currentData())

    def _edited(self, *_):
        now = self.current_config()
        if now != self._shown:
            self._shown = now
            self.config_changed.emit(now)

    def _save_to_job(self):
        """Lưu là chấp nhận mọi giá trị đang hiện, kể cả giá trị đoán sẵn chưa ai đụng tới."""
        self._shown = self.current_config()
        self.config_changed.emit(self._shown)
        self.save_requested.emit()

    @property
    def running(self) -> bool:
        return self.worker is not None

    def _set_running(self, on: bool):
        for w in (self.run_btn, self.folder_edit, self.browse_btn, self.style_combo, self.overlay_combo):
            w.setEnabled(not on)
        self.stop_btn.setEnabled(on)
        self.open_btn.setEnabled(self.run_dir is not None)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục ảnh", self.folder_edit.text())
        if d:
            self.folder_edit.setText(d)
            self._edited()

    def _say(self, text: str, color: str = ""):
        self.status.setStyleSheet(f"color: {color}; font-weight: bold" if color else "")
        self.status.setText(text)

    def start(self) -> bool:
        if self.running:
            return False
        text = self.folder_edit.text().strip()
        try:
            if not text:                          # Path("") là thư mục hiện tại: không được chạy nhầm ở đó
                raise ValueError("Chưa chọn thư mục ảnh")
            self.pipeline.check_wired()
            if not self.pipeline.trained:
                raise ValueError("Pipeline chưa train: mở ảnh train, bấm Train lại trước")
            source = FolderSource(text)
            self.run_dir = new_run_dir(app_paths.results_dir(), self.pipeline.name)
        except (OSError, ValueError) as exc:
            self._say(f"Không chạy được: {exc}", RED)
            return False
        self.table.setRowCount(0)
        self.paths, self.summary = [], None
        self.progress.setRange(0, source.total)
        self.progress.setValue(0)
        self._say(f"Đang chạy {source.total} ảnh…")
        self._shown = self.current_config()
        self.config_changed.emit(self._shown)         # lần chạy này dùng gì thì job nhớ cái đó (chưa ghi file)
        self.worker = BatchWorker(self.pipeline, source, self.run_dir, self._shown, self)
        self.worker.item_done.connect(self._add_row)
        self.worker.finished_ok.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(self._thread_finished)
        self._set_running(True)
        self.worker.start()
        return True

    def stop(self):
        """Dừng SAU ảnh đang chạy, không giết luồng giữa chừng: file CSV luôn kết thúc ở một dòng trọn vẹn."""
        if self.running:
            self.worker.requestInterruption()
            self.stop_btn.setEnabled(False)
            self._say("Đang dừng, chờ xong ảnh hiện tại…")

    # --- nhận tín hiệu từ luồng phụ (chạy trong luồng giao diện) ---

    def _add_row(self, data):
        index, name, path, verdict, reason, ms = data
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.paths.append(path)
        for c, v in enumerate((index, name, verdict, f"{ms:.0f}", reason.replace("\n", " | "))):
            it = QTableWidgetItem(str(v))
            if c == 2:
                it.setForeground(QColor(GREEN if verdict == DAT else RED))
            if c == 4:
                it.setToolTip(reason)
            self.table.setItem(r, c, it)
        self.table.scrollToBottom()
        self.progress.setValue(r + 1)

    def _done(self, summary: BatchSummary):
        self.summary = summary
        ok = summary.counts[DAT] == summary.done and not summary.stopped
        self._say(f"{summary.text()}\nĐã ghi vào {self.run_dir}", GREEN if ok else RED)

    def _failed(self, msg: str):
        self._say(f"Lô bị dừng vì lỗi: {msg}\nPhần đã chạy nằm trong {self.run_dir}", RED)

    def _thread_finished(self):
        self.worker.deleteLater()
        self.worker = None
        self._set_running(False)

    def _open_run_dir(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.run_dir)))

    def shutdown(self):
        """Đóng cửa sổ khi đang chạy: xin dừng rồi CHỜ. Hủy QThread còn đang chạy thì Qt làm sập cả chương trình."""
        if self.running:
            w = self.worker
            w.requestInterruption()
            w.wait()

    def done(self, code):                     # nút X, phím Esc và close() đều đi qua đây
        self.shutdown()
        super().done(code)

    def closeEvent(self, e):
        self.shutdown()
        super().closeEvent(e)
