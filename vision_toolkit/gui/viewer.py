"""Viewer tối giản: mở ảnh, vẽ ROI bằng chuột, chọn Tool, bấm Run, xem overlay + kết quả.

Chạy:
    python -m vision_toolkit.gui.viewer [đường_dẫn_ảnh | file_job.json]

Luồng dữ liệu (viewer KHÔNG chứa thuật toán):

    chuột ──▶ ImageView ──RoiShape──▶ MainWindow ──roi.to_roi()──▶ ROI của core
                                          │
                         ToolSpec.create(params) ──▶ Tool.run(image, roi) ──▶ ToolResult
                                          │
              ◀── vẽ result.graphics ── ImageView     bảng/tóm tắt ◀── ToolSpec.table / summary

Mọi thứ chạy trên một luồng (GUI thread): Caliper mất vài ms nên không làm đơ giao diện.
Tool chậm (Pattern Match ảnh lớn) sau này sẽ cần chạy ở luồng phụ (QThread).

Tool cần mẫu (PatternMatch, buổi 7): nút "Train mẫu từ ROI" cắt vùng ROI hiện tại thành mẫu (giữ trong
MainWindow.template), sau đó ROI là vùng tìm. Thuật toán cắt mẫu vẫn nằm trong tools/pattern_match.py.

Lưu / mở Tool + ROI (buổi 10): File → "Lưu Tool + ROI…" ghi một file JSON (tham số, ROI, mẫu nếu có) bằng
io/tool_file.py. Mở lại thì viewer chỉ việc chọn tool, điền form, đặt ROI. Định dạng file nằm ở io/, không ở GUI.

Pipeline (buổi 11): menu Pipeline → mở file job (.json), chạy trên ảnh đang mở (F6). Khung "Pipeline" bên trái
liệt kê từng bước + trạng thái; ROI đã dời theo Fixture vẽ màu xanh lơ, trục Fixture đỏ (x) / lục (y).
PgDown / PgUp: ảnh kế tiếp / trước trong cùng thư mục ⇒ duyệt nhanh cả loạt ảnh, pipeline tự chạy lại.
Gauge (buổi 12): bấm đúp dòng Gauge (hoặc nút "Dung sai…") để sửa danh nghĩa / dung sai rồi chạy lại ngay.
Viewer chỉ gọi Pipeline.run(image) và hiển thị; Fixture/Pipeline nằm ở core/.
Chạy cả thư mục (buổi 15): Pipeline ▸ "Chạy cả thư mục…" (Ctrl+F6), cửa sổ riêng ở batch_dialog.py, kết quả ra CSV.
Hiệu chuẩn (buổi 18): menu Hiệu chuẩn → tính phép đổi pixel → mm từ ảnh tấm mẫu (calibration_dialog.py), lưu / mở file, gắn vào
Pipeline. Có hiệu chuẩn thì thanh trạng thái và khung Kết quả hiện thêm mm.
Mở file job (buổi 15): menu nào cũng đi qua open_job_file, tự nhận ra file là Tool + ROI hay Pipeline.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDockWidget,
                               QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHeaderView, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..calibration.pixel_to_mm import Calibration, CalibrationError
from ..calibration.target import target_graphics
from ..core.tool import Graphic, ToolResult
from ..io.image_source import list_images, load_gray
from ..io.calibration_file import load_calibration, save_calibration
from ..io.job_file import CALIBRATION, PIPELINE, job_kind
from ..io.pipeline_file import load_pipeline, save_pipeline
from ..io.tool_file import load_tool, save_tool
from ..core.fixture import FixtureError
from ..core.pipeline import DAT, LOI, GaugeStep, Pipeline, PipelineResult
from ..tools.pattern_match import train_template
from .. import __version__
from . import app_paths, crash_log
from . import roi_edit as re_
from .batch_dialog import BatchDialog
from .calibration_dialog import CalibrationDialog
from .image_view import LABEL_MODES, ImageView
from .qt_image import gray_to_qimage
from .profile_plot import ProfilePlot
from ..core.params import Param
from .tool_registry import GAUGE, PIPELINE_SPECS, TOOLS, ToolSpec, mm_text

ROOT_DIR = app_paths.resource_root()                  # mã nguồn: thư mục dự án; bản .exe: thư mục _internal
SAMPLES_DIR = ROOT_DIR / "samples" / "images"
PLATE_DIR = ROOT_DIR / "samples" / "plate"          # ảnh tấm chi tiết cho Pipeline + Fixture (buổi 11)
SFR_DIR = ROOT_DIR / "samples" / "sfr"              # chart cạnh nghiêng cho MTF/SFR (buổi 17)
CALIB_DIR = ROOT_DIR / "samples" / "calib"          # tấm mẫu + chi tiết đo bằng mm (buổi 18)
CALIB_FILTER = "Hiệu chuẩn (*.json);;Tất cả (*)"
TOOL_FILTER = "Tool + ROI (*.json);;Tất cả (*)"
PIPELINE_FILTER = "Pipeline (*.json);;Tất cả (*)"
IMAGE_FILTER = "Ảnh (*.png *.bmp *.tif *.tiff *.jpg *.jpeg);;Tất cả (*)"
ROI_LABELS = {re_.RECT: "Rect (thẳng trục)", re_.ROTATED: "RotatedRect (xoay)", re_.ANNULUS: "Annulus (vành khuyên)"}


class ParamForm(QWidget):
    """Form tự dựng từ danh sách Param: không viết tay ô nhập cho từng Tool."""

    def __init__(self, params: list[Param], on_change, parent=None):
        super().__init__(parent)
        self.params = params
        self.widgets = {}
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        for p in params:
            if p.kind == "choice":
                w = QComboBox()
                w.addItems([str(c) for c in p.choices])
                w.setCurrentText(str(p.default))
                w.currentTextChanged.connect(on_change)
            elif p.kind == "bool":
                w = QCheckBox()
                w.setChecked(bool(p.default))
                w.toggled.connect(on_change)
            else:
                w = QDoubleSpinBox() if p.kind == "float" else QSpinBox()
                if p.kind == "float":
                    w.setDecimals(p.decimals)
                w.setRange(p.minimum, p.maximum)
                w.setSingleStep(p.step)
                if p.optional:
                    w.setSpecialValueText(p.none_text)   # hiện chữ này khi giá trị = minimum
                w.setValue(p.minimum if p.default is None else p.default)
                w.valueChanged.connect(on_change)
            w.setToolTip(p.tooltip)
            w.setObjectName(p.name)
            form.addRow(p.label, w)
            self.widgets[p.name] = w

    def values(self) -> dict:
        out = {}
        for p in self.params:
            w = self.widgets[p.name]
            if p.kind == "choice":
                out[p.name] = w.currentText()
                continue
            if p.kind == "bool":
                out[p.name] = w.isChecked()
                continue
            v = w.value()
            out[p.name] = None if p.optional and v == p.minimum else v
        return out

    def set_value(self, name: str, value):
        p = next(q for q in self.params if q.name == name)
        w = self.widgets[name]
        if p.kind == "choice":
            w.setCurrentText(str(value))
        elif p.kind == "bool":
            w.setChecked(bool(value))
        else:
            w.setValue(p.minimum if value is None else value)


class RoiEditor(QGroupBox):
    """Loại ROI + các ô số, đồng bộ hai chiều với ROI vẽ bằng chuột.

    Chữ nhật: 5 ô (cx, cy, w, h, góc). Vành khuyên: 6 ô (cx, cy, r trong, r ngoài, góc đầu, độ dài cung).
    Tạo sẵn mọi ô, chỉ hiện những ô của loại ROI đang chọn.
    """

    FIELDS = {
        re_.RECT: (("cx", "Tâm x"), ("cy", "Tâm y"), ("width", "Rộng (u)"), ("height", "Cao (v)"),
                   ("angle", "Góc (°)")),
        re_.ANNULUS: (("cx", "Tâm x"), ("cy", "Tâm y"), ("r_inner", "Bán kính trong"),
                      ("r_outer", "Bán kính ngoài"), ("start", "Góc đầu cung (°)"), ("span", "Độ dài cung (°)")),
    }
    FIELDS[re_.ROTATED] = FIELDS[re_.RECT]
    RANGES = {"angle": (-180, 180, 0.5), "start": (-360, 360, 1), "span": (1, 360, 1),
              "r_inner": (0, 1e5, 1), "r_outer": (0.1, 1e5, 1)}

    def __init__(self, view: ImageView, parent=None):
        super().__init__("ROI", parent)
        self.view = view
        self.form = form = QFormLayout(self)
        self.kind = QComboBox()
        for k, label in ROI_LABELS.items():
            self.kind.addItem(label, k)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        form.addRow("Loại", self.kind)
        self.spins = {}
        for kind in (re_.RECT, re_.ANNULUS):
            for name, label in self.FIELDS[kind]:
                if name in self.spins:
                    continue
                s = QDoubleSpinBox()
                s.setDecimals(3)
                lo, hi, step = self.RANGES.get(name, (-1e5, 1e5, 1))
                s.setRange(lo, hi)
                s.setSingleStep(step)
                s.setObjectName(f"roi_{name}")
                s.valueChanged.connect(self._spin_changed)
                form.addRow(label, s)
                self.spins[name] = s
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color: gray")
        form.addRow(self.hint)
        self._updating = False
        self.show_roi(None)

    def current_kind(self) -> str:
        return self.kind.currentData()

    def _show_rows(self, kind: str):
        names = {n for n, _ in self.FIELDS[kind]}
        for name, s in self.spins.items():
            self.form.setRowVisible(s, name in names)

    def show_roi(self, roi):
        """ROI đổi từ chuột → cập nhật ô số. blockSignals để không kích ngược _spin_changed."""
        self._updating = True
        if roi is not None and roi.kind != self.current_kind():
            self.kind.setCurrentIndex(self.kind.findData(roi.kind))
        kind = roi.kind if roi is not None else self.current_kind()
        self._show_rows(kind)
        for name, s in self.spins.items():
            s.blockSignals(True)
            s.setValue(getattr(roi, name, 0.0) if roi else 0.0)
            s.setEnabled(roi is not None and not (name == "angle" and roi.kind == re_.RECT))
            s.blockSignals(False)
        self._updating = False
        self._update_hint()

    def _update_hint(self):
        kind = self.current_kind()
        if kind == re_.RECT:
            self.hint.setText("Kéo chuột trái trên ảnh: hai góc đối nhau. Biên bắt vào ranh giới pixel.")
        elif kind == re_.ROTATED:
            self.hint.setText("Kéo chuột trái cắt ngang cạnh, theo chiều muốn quét (trục u). "
                              "Tay nắm tròn để xoay.")
        else:
            self.hint.setText("Bấm ở TÂM, kéo tới BIÊN tròn cần đo. Tay nắm vuông: bán kính trong/ngoài. "
                              "Tay nắm tròn: hai đầu cung (kéo quanh tâm để cắt thành cung).")

    def set_kind(self, kind: str):
        self.kind.setCurrentIndex(self.kind.findData(kind))

    def _kind_changed(self):
        kind = self.current_kind()
        self._show_rows(kind)
        self._update_hint()
        if self._updating:
            return
        self.view.roi_kind = kind
        if self.view.roi is not None:
            self.view.set_roi(self.view.roi.as_kind(kind))

    def _spin_changed(self):
        if self._updating or self.view.roi is None:
            return
        kind = self.view.roi.kind
        v = {name: self.spins[name].value() for name, _ in self.FIELDS[kind]}
        if kind == re_.ANNULUS:
            if v["r_outer"] <= v["r_inner"]:
                return
            self.view.set_roi(re_.AnnulusShape(**v))
            return
        if v["width"] <= 0 or v["height"] <= 0:
            return
        shape = re_.RoiShape(kind, **v)
        self.view.set_roi(re_.snap_rect(shape) if shape.kind == re_.RECT else shape)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vision Toolkit — Viewer")
        self.resize(1500, 950)
        self.image: np.ndarray | None = None
        self.path: Path | None = None
        self.last_result: ToolResult | None = None
        self.template: np.ndarray | None = None          # mẫu đã train (PatternMatch)
        self.template_box: tuple[float, float, float, float] | None = None   # (x0, y0, x1, y1) vùng đã train
        self.hidden_params: dict = {}     # tham số không có ô nhập (seed...) đọc từ file: giữ lại khi chạy/lưu
        self._loading = False             # đang điền form từ file: tạm không tự chạy sau từng ô
        self.pipeline: Pipeline | None = None
        self.pipeline_train_image: Path | None = None
        self.pipeline_result: PipelineResult | None = None
        self.batch_dialog: BatchDialog | None = None
        self.calibration: Calibration | None = None      # px → mm của camera đang dùng (buổi 18)

        self.view = ImageView()
        self.setCentralWidget(self.view)
        self.setAcceptDrops(True)
        self._build_panel()
        self._build_pipeline_panel()
        self._build_actions()

        self.view.cursor_moved.connect(self._show_cursor)
        self.view.roi_changed.connect(self._roi_changed)
        self.view.roi_committed.connect(self._roi_committed)
        self._select_tool(self.tool_combo.currentText())
        self.statusBar().showMessage("Mở ảnh (Ctrl+O) hoặc kéo thả file ảnh vào cửa sổ")

    # ------------------------------------------------------------------ dựng giao diện

    def _build_panel(self):
        panel = QWidget()
        lay = QVBoxLayout(panel)

        box = QGroupBox("Tool")
        bl = QVBoxLayout(box)
        self.tool_combo = QComboBox()
        self.tool_combo.addItems(list(TOOLS))
        self.tool_combo.currentTextChanged.connect(self._select_tool)
        bl.addWidget(self.tool_combo)
        self.tool_desc = QLabel()
        self.tool_desc.setWordWrap(True)
        self.tool_desc.setStyleSheet("color: gray")
        bl.addWidget(self.tool_desc)
        lay.addWidget(box)

        self.roi_editor = RoiEditor(self.view)
        lay.addWidget(self.roi_editor)

        self.train_box = QGroupBox("Mẫu (template)")
        tl = QHBoxLayout(self.train_box)
        self.train_btn = QPushButton("Train mẫu từ ROI")
        self.train_btn.clicked.connect(self.train_from_roi)
        tl.addWidget(self.train_btn)
        self.template_thumb = QLabel()
        self.template_thumb.setFixedSize(96, 72)
        self.template_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.template_thumb.setStyleSheet("border: 1px solid #888")
        tl.addWidget(self.template_thumb)
        self.template_info = QLabel("Chưa có mẫu")
        self.template_info.setWordWrap(True)
        tl.addWidget(self.template_info, 1)
        lay.addWidget(self.train_box)

        self.param_box = QGroupBox("Tham số")
        self.param_layout = QVBoxLayout(self.param_box)
        self.form: ParamForm | None = None
        lay.addWidget(self.param_box)

        self.run_btn = QPushButton("Run  (F5)")
        self.run_btn.setStyleSheet("font-weight: bold; padding: 6px")
        self.run_btn.clicked.connect(self.run_tool)
        lay.addWidget(self.run_btn)
        self.auto_run = QCheckBox("Tự chạy lại khi sửa ROI / tham số")
        self.auto_run.setChecked(True)
        lay.addWidget(self.auto_run)

        res = QGroupBox("Kết quả")
        rl = QVBoxLayout(res)
        self.summary = QLabel("—")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        rl.addWidget(self.summary)
        self.table = QTableWidget(0, 0)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumHeight(110)
        rl.addWidget(self.table)
        lay.addWidget(res, 1)
        # Trong QScrollArea, không đặt chiều cao tối thiểu thì các ô bị ép dẹp thay vì hiện thanh cuộn.
        panel.setMinimumHeight(panel.sizeHint().height())

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        dock = QDockWidget("Bảng điều khiển", self)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        dock.setWidget(scroll)
        dock.setMinimumWidth(400)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

        self.plot = ProfilePlot()
        pdock = QDockWidget("Đồ thị: profile (Caliper) / histogram + ngưỡng (Histogram, Blob) / SFR (MtfSfr)", self)
        pdock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        pdock.setWidget(self.plot)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, pdock)
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)

    def _build_pipeline_panel(self):
        """Khung bên trái: danh sách bước của Pipeline + trạng thái lần chạy gần nhất."""
        w = QWidget()
        lay = QVBoxLayout(w)
        self.pipe_name = QLabel("Chưa mở Pipeline (menu Pipeline ▸ Mở, Ctrl+Shift+P)")
        self.pipe_name.setWordWrap(True)
        lay.addWidget(self.pipe_name)
        row = QHBoxLayout()
        for text, slot in (("Mở…", self.load_pipeline_dialog), ("Chạy (F6)", self.run_pipeline),
                           ("Cả thư mục…", self.open_batch_dialog), ("Train lại", self.train_pipeline),
                           ("Dung sai…", self.edit_gauge_dialog)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)
        self.pipe_auto = QCheckBox("Tự chạy Pipeline khi đổi ảnh (PgDown / PgUp)")
        self.pipe_auto.setChecked(True)
        lay.addWidget(self.pipe_auto)
        self.pipe_rois = QCheckBox("Vẽ ROI đã dời theo Fixture (xanh lơ)")
        self.pipe_rois.setChecked(True)
        self.pipe_rois.toggled.connect(lambda _: self._draw_pipeline())
        lay.addWidget(self.pipe_rois)
        self.pipe_verdict = QLabel("—")
        self.pipe_verdict.setStyleSheet("font-size: 16px; font-weight: bold")
        lay.addWidget(self.pipe_verdict)
        self.pipe_table = QTableWidget(0, 5)
        self.pipe_table.setHorizontalHeaderLabels(["Bước", "Trạng thái", "Kết quả", "Tool  [Fixture dùng]", "ms"])
        self.pipe_table.verticalHeader().setVisible(False)
        self.pipe_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.pipe_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.pipe_table.itemSelectionChanged.connect(self._pipeline_row_selected)
        self.pipe_table.cellDoubleClicked.connect(lambda *_: self.edit_gauge_dialog())
        lay.addWidget(self.pipe_table, 1)
        hint = QLabel("Bấm một dòng: nhãn bước đó trên ảnh có viền trắng và hiện đủ chi tiết. "
                      "Bấm đúp dòng Gauge: sửa dung sai. Phím L: đổi kiểu nhãn trên ảnh.")
        hint.setStyleSheet("color: gray")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        dock = QDockWidget("Pipeline", self)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        dock.setWidget(w)
        dock.setMinimumWidth(460)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self.pipe_dock = dock

    def _build_actions(self):
        m = self.menuBar().addMenu("&File")
        self._action(m, "Mở ảnh…", QKeySequence.StandardKey.Open, self.open_dialog)
        if SAMPLES_DIR.is_dir():
            sm = m.addMenu("Ảnh mẫu")
            for f in sorted(SAMPLES_DIR.glob("*.png")):
                sm.addAction(f.name, lambda f=f: self.open_image(f))
            for folder, title in ((PLATE_DIR, "Tấm chi tiết (buổi 11)"), (SFR_DIR, "Chart đo MTF (buổi 17)")):
                if folder.is_dir():
                    pm = sm.addMenu(title)
                    for f in sorted(folder.glob("*.png")):
                        pm.addAction(f.name, lambda f=f: self.open_image(f))
            if CALIB_DIR.is_dir():
                pm = sm.addMenu("Tấm mẫu và chi tiết đo mm (buổi 18)")
                for f in [*sorted(CALIB_DIR.glob("*.png")), *sorted((CALIB_DIR / "vat").glob("*.png"))]:
                    pm.addAction(f.name, lambda f=f: self.open_image(f))
        self._action(m, "Ảnh kế tiếp trong thư mục", "PgDown", lambda: self.step_image(+1))
        self._action(m, "Ảnh trước trong thư mục", "PgUp", lambda: self.step_image(-1))
        m.addSeparator()
        self._action(m, "Lưu Tool + ROI…", QKeySequence.StandardKey.Save, self.save_tool_dialog)
        self._action(m, "Mở Tool + ROI…", "Ctrl+Shift+O", self.load_tool_dialog)
        m.addSeparator()
        self._action(m, "Thoát", QKeySequence.StandardKey.Quit, self.close)

        v = self.menuBar().addMenu("&Xem")
        self._action(v, "Vừa cửa sổ", "F", self.view.fit)
        self._action(v, "100 %", "1", lambda: self.view.set_zoom(1.0))
        self._action(v, "Phóng to ×8 (thấy lưới pixel)", "8", lambda: self.view.set_zoom(8.0))
        self._action(v, "Xóa ROI", "Delete", lambda: self.view.set_roi(None))
        lm = v.addMenu("Nhãn chữ trên ảnh")
        self.label_actions = {}
        group = QActionGroup(self)
        for mode, text in LABEL_MODES.items():
            a = self._action(lm, text, "", lambda _=False, mode=mode: self.view.set_label_mode(mode))
            a.setCheckable(True)
            a.setChecked(mode == self.view.label_mode)
            group.addAction(a)
            self.label_actions[mode] = a
        self._action(v, "Đổi kiểu nhãn (gọn / đầy đủ / tắt)", "L", self.next_label_mode)

        r = self.menuBar().addMenu("&Run")
        self._action(r, "Chạy Tool", "F5", self.run_tool)
        self._action(r, "Chạy Tool ", "Ctrl+R", self.run_tool)

        p = self.menuBar().addMenu("&Pipeline")
        self._action(p, "Mở Pipeline…", "Ctrl+Shift+P", self.load_pipeline_dialog)
        self._action(p, "Chạy Pipeline", "F6", self.run_pipeline)
        self._action(p, "Chạy cả thư mục, ghi CSV…", "Ctrl+F6", self.open_batch_dialog)
        self._action(p, "Train lại Fixture trên ảnh này", "", self.train_pipeline)
        self._action(p, "Sửa dung sai Gauge đang chọn…", "", self.edit_gauge_dialog)
        self._action(p, "Lưu Pipeline…", "", self.save_pipeline_dialog)
        self._action(p, "Đóng Pipeline", "", self.close_pipeline)

        c = self.menuBar().addMenu("&Hiệu chuẩn")
        self._action(c, "Hiệu chuẩn từ ảnh tấm mẫu đang mở…", "Ctrl+K", self.calibrate_dialog)
        c.addSeparator()
        self._action(c, "Mở hiệu chuẩn…", "", self.load_calibration_dialog)
        self._action(c, "Lưu hiệu chuẩn…", "", self.save_calibration_dialog)
        self._action(c, "Gắn vào Pipeline đang mở", "", self.attach_calibration)
        self._action(c, "Bỏ hiệu chuẩn (chỉ hiện px)", "", lambda: self.set_calibration(None))
        self.calib_label = QLabel("Chưa hiệu chuẩn")
        self.statusBar().addPermanentWidget(self.calib_label)

        h = self.menuBar().addMenu("&Trợ giúp")
        self._action(h, "Giới thiệu…", "", self.show_about)

    def next_label_mode(self):
        modes = list(LABEL_MODES)
        mode = modes[(modes.index(self.view.label_mode) + 1) % len(modes)]
        self.label_actions[mode].setChecked(True)
        self.view.set_label_mode(mode)
        self.statusBar().showMessage(f"Nhãn trên ảnh: {LABEL_MODES[mode]}  (phím L để đổi)")

    def about_text(self) -> str:
        """Phiên bản + chỗ để file: thứ đầu tiên cần hỏi khi máy khác báo lỗi."""
        from .self_test import lib_versions
        kind = "bản đóng gói (.exe)" if app_paths.is_frozen() else "chạy từ mã nguồn"
        libs = ", ".join(f"{k} {v}" for k, v in lib_versions().items())
        return (f"Vision Toolkit {__version__}, {kind}\nPython {sys.version.split()[0]}, {libs}\n\n"
                f"Job lưu tại: {app_paths.user_jobs_dir()}\nFile log khi có lỗi: {app_paths.log_file()}\n\n"
                "Giao diện dùng Qt / PySide6 (giấy phép LGPLv3). Xử lý ảnh dùng OpenCV (Apache 2.0) và NumPy (BSD).")

    def show_about(self):
        QMessageBox.about(self, "Giới thiệu", self.about_text())

    def _action(self, menu, text, shortcut, slot):
        a = QAction(text, self)
        a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    # ------------------------------------------------------------------ ảnh

    def open_dialog(self):
        start = str(SAMPLES_DIR) if SAMPLES_DIR.is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(self, "Mở ảnh", start, IMAGE_FILTER)
        if path:
            self.open_image(path)

    def open_image(self, path) -> bool:
        """Mở ảnh; lỗi thì báo bằng hộp thoại, không làm sập viewer. Trả về True nếu mở được.

        Bắt OSError chứ không chỉ FileNotFoundError: OSError là lớp cha của mọi lỗi hệ điều hành khi đọc file
        (không có file, không có quyền đọc, đường dẫn là thư mục...). Bug buổi 6: chỉ bắt ValueError/TypeError
        nên file không tồn tại (vd. gõ sai tên ở dòng lệnh) làm viewer văng traceback và thoát.
        """
        try:
            img = load_gray(path)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Không mở được ảnh", str(exc))
            self.statusBar().showMessage(f"Không mở được ảnh: {exc}")
            return False
        self.set_image(img, Path(path))
        return True

    def set_image(self, image: np.ndarray, path: Path | None = None):
        self.image, self.path = image, path
        self.view.set_image(image)
        h, w = image.shape
        name = path.name if path else "(ảnh trong bộ nhớ)"
        self.setWindowTitle(f"Vision Toolkit — Viewer — {name}  [{w}×{h}, {image.dtype}]")
        self._clear_result()
        if self.pipeline is not None and self.pipe_auto.isChecked():
            self.run_pipeline()
        elif self.view.roi is not None and self.auto_run.isChecked():
            self.run_tool()

    def step_image(self, delta: int) -> bool:
        """Mở ảnh kế tiếp (delta = +1) / trước (−1) trong cùng thư mục, cùng thứ tự với khi chạy cả thư mục, quay vòng."""
        if self.path is None or not self.path.parent.is_dir():
            self.statusBar().showMessage("Chưa mở ảnh từ file nào")
            return False
        files = list_images(self.path.parent)
        if not files:
            return False
        try:
            i = files.index(self.path)
        except ValueError:
            i = -1 if delta > 0 else 0
        return self.open_image(files[(i + delta) % len(files)])

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            self.open_path(urls[0].toLocalFile())

    def open_path(self, path) -> bool:
        """Kéo thả / dòng lệnh: .json là file job, còn lại là ảnh."""
        return self.open_job_file(path) if str(path).lower().endswith(".json") else self.open_image(path)

    def open_job_file(self, path) -> bool:
        """Mở file job bất kỳ. Loại file đọc từ nội dung, nên chọn từ menu nào cũng mở đúng."""
        try:
            kind = job_kind(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Không mở được file", str(exc))
            self.statusBar().showMessage(f"Không mở được file: {exc}")
            return False
        if kind == CALIBRATION:
            return self.load_calibration_file(path)
        return self.load_pipeline_file(path) if kind == PIPELINE else self.load_tool_file(path)

    # ------------------------------------------------------------------ hiệu chuẩn px → mm (buổi 18)

    def calibrate_dialog(self) -> bool:
        if self.image is None:
            self.statusBar().showMessage("Mở ảnh chụp tấm mẫu trước")
            return False
        dlg = CalibrationDialog(self.image, app_paths.image_ref(self.path) or "", self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return False
        self.apply_calibration_dialog(dlg)
        return True

    def apply_calibration_dialog(self, dlg: CalibrationDialog):
        self.set_calibration(dlg.calibration)
        self._clear_result()
        self.view.set_graphics(target_graphics(dlg.calibration, dlg.detection))
        self.summary.setText(f"{dlg.calibration.summary()}\n\nVạch đỏ trên ảnh: sai số từng chấm, phóng đại 100 lần.\n"
                             "Muốn dùng lại: Hiệu chuẩn ▸ Lưu hiệu chuẩn…")

    def set_calibration(self, calib: Calibration | None):
        self.calibration = calib
        lo, hi = calib.scale_range() if calib else (0, 0)
        self.calib_label.setText(f"Đã hiệu chuẩn: {(lo + hi) / 2:.4f} mm/px" + (" (đổi theo vị trí)" if hi / lo > 1.001 else "")
                                 if calib else "Chưa hiệu chuẩn")
        self.calib_label.setToolTip(calib.summary() if calib else "Menu Hiệu chuẩn, Ctrl+K")
        if self.last_result is not None:
            self.show_result(self.last_result)

    def _mm_text(self, r: ToolResult) -> str:
        """Số đo mm của một Tool chạy lẻ. Ảnh khác cỡ lúc hiệu chuẩn thì nói rõ, không hiện số sai."""
        if self.calibration is None or self.image is None:
            return ""
        try:
            self.calibration.check_image(self.image.shape)
        except CalibrationError as exc:
            return str(exc)
        return mm_text(r, self.calibration)

    def load_calibration_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Mở hiệu chuẩn", str(app_paths.open_jobs_dir()), CALIB_FILTER)
        if path:
            self.open_job_file(path)

    def load_calibration_file(self, path) -> bool:
        try:
            calib = load_calibration(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Không mở được hiệu chuẩn", str(exc))
            return False
        self.set_calibration(calib)
        self.statusBar().showMessage(f"Đã mở hiệu chuẩn từ {path}")
        return True

    def save_calibration_dialog(self):
        if self.calibration is None:
            self.statusBar().showMessage("Chưa có hiệu chuẩn để lưu")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Lưu hiệu chuẩn", str(self._save_dir() / "hieu_chuan.json"), CALIB_FILTER)
        if path:
            self.save_calibration_file(path)

    def save_calibration_file(self, path) -> bool:
        try:
            save_calibration(path, self.calibration)
        except OSError as exc:
            QMessageBox.warning(self, "Không lưu được hiệu chuẩn", str(exc))
            return False
        self.statusBar().showMessage(f"Đã lưu hiệu chuẩn vào {path}")
        return True

    def attach_calibration(self) -> bool:
        """Pipeline giữ hiệu chuẩn riêng của nó. Đổi là đổi số đo, nên phải bấm ở đây chứ viewer không tự làm."""
        if self.pipeline is None or self.calibration is None:
            self.statusBar().showMessage("Cần có cả Pipeline đang mở và hiệu chuẩn")
            return False
        self.pipeline.calibration = self.calibration
        if self.image is not None:
            self.run_pipeline()
        self.statusBar().showMessage("Đã gắn hiệu chuẩn vào Pipeline (chỉ trong bộ nhớ, lưu bằng Pipeline ▸ Lưu Pipeline…)")
        return True

    # ------------------------------------------------------------------ tool

    def spec(self) -> ToolSpec:
        return TOOLS[self.tool_combo.currentText()]

    def _select_tool(self, name: str):
        spec = TOOLS[name]
        self.hidden_params = {}
        if self.form is not None:
            self.form.setParent(None)
            self.form.deleteLater()
        self.form = ParamForm(spec.params, self._params_changed)
        self.param_layout.addWidget(self.form)
        self.tool_desc.setText(spec.description)
        self.train_box.setVisible(spec.trainable)
        # Tool không nhận loại ROI đang chọn (vd. CircleFinder cần vành khuyên): tự đổi sang loại đầu tiên nó nhận.
        if self.roi_editor.current_kind() not in spec.roi_kinds:
            self.roi_editor.set_kind(spec.roi_kinds[0])
        self._update_scan_axis()
        self._clear_result()
        self._maybe_run()

    def _update_scan_axis(self):
        params = self.form.values() if self.form else {}
        self.view.scan_axis = params.get("direction") or params.get("scan") or self.spec().scan_axis
        self.view.viewport().update()

    def _params_changed(self, *_):
        self._update_scan_axis()
        self._maybe_run()

    def _roi_changed(self, roi):
        self.roi_editor.show_roi(roi)
        self._maybe_run()

    def _roi_committed(self, roi):
        self.roi_editor.show_roi(roi)
        if roi is None:
            self._clear_result()
        self._maybe_run()

    def _maybe_run(self):
        if not self._loading and self.auto_run.isChecked() and self.image is not None and self.view.roi is not None:
            self.run_tool()

    def run_tool(self) -> ToolResult | None:
        """Nút Run: dựng Tool từ tham số, gọi tool.run(image, roi), hiện kết quả. Không tính toán gì thêm."""
        if self.image is None:
            self.statusBar().showMessage("Chưa có ảnh")
            return None
        spec = self.spec()
        roi = self.view.roi
        if roi is not None and roi.kind not in spec.roi_kinds:
            self._show_error(f"{spec.name} không nhận ROI loại {ROI_LABELS[roi.kind]}")
            return None
        if spec.trainable and self.template is None:
            self._show_error("Chưa có mẫu: vẽ ROI chữ nhật quanh vật mẫu rồi bấm \"Train mẫu từ ROI\"")
            return None
        tool = self._build_tool()
        if tool is None:
            return None
        result = tool.run(self.image, roi.to_roi() if roi else None)
        self.show_result(result)
        return result

    def _build_tool(self):
        """Dựng Tool từ form (+ tham số ẩn đọc từ file). Tham số sai thì báo lỗi, trả None."""
        try:
            return self.spec().create({**self.hidden_params, **self.form.values()}, template=self.template)
        except (ValueError, TypeError) as exc:     # tham số sai: Tool báo ngay ở __init__
            self._show_error(f"Tham số không hợp lệ: {exc}")
            return None

    # ------------------------------------------------------------------ lưu / mở Tool + ROI

    def _save_dir(self) -> Path:
        """Thư mục gợi ý khi lưu job; tạo nếu chưa có. Không tạo được thì vẫn cho người dùng tự chọn chỗ khác."""
        d = app_paths.user_jobs_dir()
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.statusBar().showMessage(f"Không tạo được {d}: {exc}")
        return d

    def save_tool_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Lưu Tool + ROI",
                                              str(self._save_dir() / f"{self.spec().name}.json"), TOOL_FILTER)
        if path:
            self.save_tool_file(path)

    def load_tool_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Mở Tool + ROI", str(app_paths.open_jobs_dir()), TOOL_FILTER)
        if path:
            self.open_job_file(path)

    def save_tool_file(self, path) -> bool:
        if self.spec().trainable and self.template is None:
            self._show_error("Chưa có mẫu để lưu: Train mẫu trước")
            return False
        tool = self._build_tool()
        if tool is None:
            return False
        roi = self.view.roi.to_roi() if self.view.roi is not None else None
        try:
            save_tool(path, tool, roi, app_paths.image_ref(self.path))
        except OSError as exc:
            QMessageBox.warning(self, "Không lưu được", str(exc))
            return False
        self.statusBar().showMessage(f"Đã lưu {tool.name} + ROI vào {path}")
        return True

    def load_tool_file(self, path) -> bool:
        """Mở file: chọn tool, điền form, đặt mẫu + ROI. Mọi kiểm tra (tham số, loại ROI) do io/core làm."""
        try:
            tool, roi, info = load_tool(path)
            if tool.name not in TOOLS:
                raise ValueError(f"Viewer chưa có Tool {tool.name}")
            shape = re_.RoiShape.from_roi(roi) if roi is not None else None
        except (OSError, ValueError, TypeError, KeyError) as exc:
            QMessageBox.warning(self, "Không mở được file Tool", str(exc))
            self.statusBar().showMessage(f"Không mở được file Tool: {exc}")
            return False
        # Hỏi về ảnh TRƯỚC khi đổi bất cứ gì: bấm Hủy thì viewer còn nguyên như cũ.
        img = app_paths.resolve_image(info.get("image"))
        found = img is not None and img.is_file()
        note, use_file_image = "", found and self.image is None
        if img is not None and not found and self.image is None:
            note = f"  ·  Không tìm thấy ảnh ghi trong file: {img}"
        elif img is not None and self.image is not None and not self._is_current(img):
            choice = self._ask_image(img, found)
            if choice == "huy":
                self.statusBar().showMessage("Đã hủy mở file Tool")
                return False
            use_file_image = choice == "file"
            if choice == "giu":
                note = f"  ·  CHÚ Ý: ROI vẽ trên {img.name}, đang chạy trên {self._image_name()}"
        self._loading = True
        try:
            self.tool_combo.setCurrentText(tool.name)          # → _select_tool: form mới, hidden_params = {}
            spec = self.spec()
            shown = {p.name for p in spec.params}
            params = tool.get_params()
            for name in shown:
                self.form.set_value(name, params[name])
            self.hidden_params = {k: v for k, v in params.items() if k not in shown}
            if spec.trainable:
                self._set_template(tool.template, None)
            if use_file_image:
                self.open_image(img)
            if shape is not None:
                self.roi_editor.set_kind(shape.kind)
                self.view.set_roi(shape)
        finally:
            self._loading = False
        self.statusBar().showMessage(f"Đã mở {tool.name} từ {path}{note}")
        self._maybe_run()
        return True

    def _image_name(self) -> str:
        return self.path.name if self.path else "ảnh trong bộ nhớ"

    def _is_current(self, img: Path) -> bool:
        """img có phải ảnh đang mở không. So đường dẫn đầy đủ: hai thư mục khác nhau có thể cùng có "a.png"."""
        return self.path is not None and Path(self.path).resolve() == img.resolve()

    def _ask_image(self, img: Path, found: bool) -> str:
        """File Tool được lưu với ảnh khác ảnh đang mở: ROI có thể nằm sai chỗ. Trả về "file" / "giu" / "huy"."""
        box = QMessageBox(QMessageBox.Icon.Question, "File Tool dùng ảnh khác",
                          f"ROI trong file này vẽ trên ảnh:  {img.name}\nẢnh đang mở:  {self._image_name()}\n\n"
                          "ROI giữ nguyên tọa độ, nên trên ảnh khác nó có thể nằm sai chỗ."
                          + ("" if found else f"\n\nKhông tìm thấy ảnh của file: {img}"), parent=self)
        use = box.addButton(f"Mở {img.name}", QMessageBox.ButtonRole.AcceptRole) if found else None
        keep = box.addButton("Giữ ảnh đang mở", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("Hủy", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(use or cancel)
        box.setEscapeButton(cancel)
        box.exec()
        clicked = box.clickedButton()
        return "file" if use is not None and clicked is use else "giu" if clicked is keep else "huy"

    def train_from_roi(self) -> bool:
        """Cắt vùng ROI chữ nhật hiện tại thành mẫu. Sau đó vẽ ROI mới làm vùng tìm."""
        roi = self.view.roi
        if self.image is None or roi is None:
            self._show_error("Cần mở ảnh và vẽ ROI chữ nhật quanh vật mẫu trước khi Train")
            return False
        if roi.kind != re_.RECT:
            self._show_error("Train mẫu chỉ nhận ROI chữ nhật thẳng trục (Rect)")
            return False
        core_roi = roi.to_roi()
        try:
            self.template = train_template(self.image, core_roi)
        except ValueError as exc:
            self._show_error(str(exc))
            return False
        x, y, w, h = core_roi.clipped_bbox(self.image.shape)
        self._set_template(self.template, (x - 0.5, y - 0.5, x + w - 0.5, y + h - 0.5))
        self.statusBar().showMessage("Đã train mẫu. Vẽ ROI vùng tìm (mẫu phải nằm trọn trong đó) hoặc xóa ROI.")
        self._maybe_run()
        return True

    def _set_template(self, template: np.ndarray, box):
        """Giữ mẫu + hiện ảnh thu nhỏ. box = khung đã train (None khi mẫu đọc từ file)."""
        self.template, self.template_box = template, box
        th, tw = template.shape
        pix = QPixmap.fromImage(gray_to_qimage(template)).scaled(
            self.template_thumb.size(), Qt.AspectRatioMode.KeepAspectRatio)
        self.template_thumb.setPixmap(pix)
        where = f"tại ({box[0] + 0.5:.0f}, {box[1] + 0.5:.0f})" if box else "(từ file)"
        self.template_info.setText(f"{tw}×{th} px {where}. Giờ vẽ ROI vùng tìm rồi Run.")

    def _template_graphic(self) -> list[Graphic]:
        """Khung xám mờ đánh dấu chỗ đã train mẫu (chỉ để nhìn, không phải kết quả)."""
        if not self.spec().trainable or self.template_box is None:
            return []
        x0, y0, x1, y1 = self.template_box
        return [Graphic("polygon", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], (150, 150, 150))]

    def show_result(self, r: ToolResult):
        self.last_result = r
        self.view.set_graphics((r.graphics if r.success else []) + self._template_graphic())
        if not r.success:
            self._show_error(r.message)
            return
        text = self.spec().summary(r)
        if r.message:
            text = f"{text}   ·   {r.message}" if text else r.message
        mm = self._mm_text(r)
        if mm:
            text = f"{text}\n{mm}"
        self.summary.setStyleSheet("")
        self.summary.setText(f"{text}\n({r.elapsed_ms:.1f} ms)")
        cols, rows = self.spec().table(r)
        self.table.clear()
        self.table.setColumnCount(len(cols))
        self.table.setRowCount(len(rows))
        self.table.setHorizontalHeaderLabels(cols)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                item = QTableWidgetItem(str(val))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(i, j, item)
        self.plot.set_data(r.values)

    def _show_error(self, msg: str):
        self.summary.setStyleSheet("color: #e05050")
        self.summary.setText(f"Lỗi: {msg}")
        self.table.setRowCount(0)
        self.plot.set_data(None)
        self.view.set_graphics([])

    def _clear_result(self):
        self.last_result = None
        self.view.set_graphics([])
        self.summary.setStyleSheet("")
        self.summary.setText("—")
        self.table.setRowCount(0)
        self.table.setColumnCount(0)
        self.plot.set_data(None)

    # ------------------------------------------------------------------ Pipeline (buổi 11)

    def load_pipeline_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Mở Pipeline", str(app_paths.open_jobs_dir()), PIPELINE_FILTER)
        if path:
            self.open_job_file(path)

    def save_pipeline_dialog(self):
        if self.pipeline is None:
            self.statusBar().showMessage("Chưa có Pipeline để lưu")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Lưu Pipeline",
                                              str(self._save_dir() / f"{self.pipeline.name}.json"), PIPELINE_FILTER)
        if path:
            self.save_pipeline_file(path)

    def save_pipeline_file(self, path) -> bool:
        """Ảnh ghi trong file job phải là ảnh TRAIN, không phải ảnh đang mở (sửa buổi 12)."""
        try:
            save_pipeline(path, self.pipeline, app_paths.image_ref(self.pipeline_train_image))
        except OSError as exc:                 # hết chỗ, thư mục chỉ đọc...
            QMessageBox.warning(self, "Không lưu được Pipeline", str(exc))
            return False
        self.statusBar().showMessage(f"Đã lưu Pipeline vào {path}")
        return True

    # --- Gauge (buổi 12) ---

    def _selected_gauge(self) -> GaugeStep | None:
        rows = {i.row() for i in self.pipe_table.selectedItems()}
        if self.pipeline is None or not rows:
            return None
        step = self.pipeline.steps[min(rows)]
        return step if isinstance(step, GaugeStep) else None

    def edit_gauge_dialog(self):
        """Hộp thoại sửa dung sai của dòng Gauge đang chọn. "Gì được đo" (mode, nguồn) không đổi ở đây."""
        step = self._selected_gauge()
        if step is None:
            self.statusBar().showMessage("Chọn một dòng Gauge trong bảng Pipeline trước")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Dung sai — {step.name}")
        form = ParamForm([p for p in GAUGE.params if p.name != "mode"], lambda *_: None)
        for name in form.widgets:
            form.set_value(name, getattr(step.tool, name))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        lay = QVBoxLayout(dlg)
        lay.addWidget(form)
        lay.addWidget(QLabel("Chỉ đổi trong bộ nhớ. Muốn giữ lại: Pipeline ▸ Lưu Pipeline…"))
        lay.addWidget(buttons)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.apply_gauge(step.name, form.values())

    def apply_gauge(self, name: str, params: dict) -> bool:
        """Áp dung sai mới rồi chạy lại Pipeline. Sai (âm, cả hai phía đều không giới hạn) ⇒ báo lỗi, giữ giá trị cũ."""
        try:
            self.pipeline.step(name).tool.set_params(**params)
        except ValueError as exc:
            QMessageBox.warning(self, "Dung sai không hợp lệ", str(exc))
            return False
        self.run_pipeline()
        self.pipe_table.selectRow(self.pipeline.names().index(name))
        self._pipeline_row_selected()
        return True

    def load_pipeline_file(self, path) -> bool:
        try:
            pipe, info = load_pipeline(path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            QMessageBox.warning(self, "Không mở được Pipeline", str(exc))
            self.statusBar().showMessage(f"Không mở được Pipeline: {exc}")
            return False
        self.pipeline = pipe
        if pipe.calibration is not None:
            self.set_calibration(pipe.calibration)
        self.pipe_name.setText(f"<b>{pipe.name}</b> — {len(pipe.steps)} bước"
                               + ("" if pipe.trained else "  ·  <span style='color:#e05050'>chưa train</span>"))
        self._fill_pipeline_table(None)
        img = app_paths.resolve_image(info.get("image"))
        self.pipeline_train_image = img           # để báo rõ khi "Train lại" trên ảnh khác
        if self.image is None and img and img.is_file():
            self.open_image(img)                  # → set_image → tự chạy pipeline
        elif self.image is not None:
            self.run_pipeline()
        self.statusBar().showMessage(f"Đã mở Pipeline {pipe.name} từ {path}")
        return True

    # --- chạy cả thư mục (buổi 15) ---

    def open_batch_dialog(self) -> BatchDialog | None:
        """Mở cửa sổ chạy hàng loạt (không chặn viewer: bấm đúp một dòng thì ảnh mở ở đây)."""
        if self.pipeline is None:
            self.statusBar().showMessage("Mở Pipeline trước, rồi mới chạy cả thư mục")
            return None
        if self.batch_dialog is not None:
            if self.batch_dialog.running:                       # một lô một lúc
                self.batch_dialog.raise_()
                return self.batch_dialog
            self.batch_dialog.close()
            self.batch_dialog.deleteLater()
        folder = self.path.parent if self.path is not None else None
        self.batch_dialog = BatchDialog(self.pipeline, folder, self)
        self.batch_dialog.open_requested.connect(self.open_image)
        self.batch_dialog.show()
        return self.batch_dialog

    def closeEvent(self, e):
        if self.batch_dialog is not None:
            self.batch_dialog.close()                           # chờ luồng phụ xong ảnh hiện tại
        super().closeEvent(e)

    def close_pipeline(self):
        self.pipeline, self.pipeline_result = None, None
        self.pipe_name.setText("Chưa mở Pipeline")
        self.pipe_verdict.setText("—")
        self.pipe_verdict.setStyleSheet("font-size: 16px; font-weight: bold")
        self.pipe_table.setRowCount(0)
        self.view.set_graphics([])

    def run_pipeline(self) -> PipelineResult | None:
        """Chạy cả Pipeline trên ảnh đang mở. Viewer chỉ hiển thị; mọi logic Fixture nằm trong core/pipeline.py."""
        if self.pipeline is None:
            self.statusBar().showMessage("Chưa mở Pipeline (Pipeline ▸ Mở…)")
            return None
        if self.image is None:
            self.statusBar().showMessage("Chưa có ảnh")
            return None
        try:
            res = self.pipeline.run(self.image)
        except FixtureError as exc:              # chưa train
            self._show_error(str(exc))
            return None
        self.pipeline_result = res
        self._fill_pipeline_table(res)
        self._draw_pipeline()
        text = res.verdict + (" (có bước không chạy được)" if res.verdict == LOI else "")
        color = "#2E9E4F" if res.verdict == DAT else "#C0392B"
        self.pipe_verdict.setText(f"{text}   ({res.elapsed_ms:.0f} ms)")
        self.pipe_verdict.setStyleSheet(f"font-size: 16px; font-weight: bold; color: {color}")
        return res

    def train_pipeline(self) -> bool:
        """Đo lại pose_train của mọi Fixture trên ảnh đang mở (ROI giữ nguyên tọa độ: ảnh này phải giống ảnh train)."""
        if self.pipeline is None or self.image is None:
            self.statusBar().showMessage("Cần mở Pipeline và ảnh trước")
            return False
        try:
            self.pipeline.train(self.image)
        except Exception as exc:
            QMessageBox.warning(self, "Không train được", f"{exc}\n\n{self._train_hint()}")
            return False
        self.pipeline_train_image = Path(self.path) if self.path else None
        self.pipe_name.setText(f"<b>{self.pipeline.name}</b> — {len(self.pipeline.steps)} bước (vừa train lại)")
        self.run_pipeline()
        return True

    def _train_hint(self) -> str:
        """Vì sao train lỗi: ROI của các bước giữ nguyên tọa độ vẽ trên ảnh train, không đi theo vật."""
        hint = ("\"Train lại\" đo lại vị trí điểm mốc trên ẢNH ĐANG MỞ, còn ROI của các bước giữ nguyên tọa độ "
                "đã vẽ trên ảnh train. Ảnh mà vật nằm chỗ khác thì ROI không trùm lên vật, tool không tìm thấy "
                "gì nên không train được. Chỉ bấm khi đang mở ảnh train (hoặc ảnh vật đặt đúng chỗ như ảnh train).")
        train = getattr(self, "pipeline_train_image", None)
        if train is not None:
            now = Path(self.path).name if self.path else "?"
            hint += f"\nẢnh train của Pipeline: {train.name} · ảnh đang mở: {now}"
        return hint

    def _draw_pipeline(self):
        if self.pipeline_result is not None:
            res = self.pipeline_result
            self.view.set_graphics(res.graphics(rois=self.pipe_rois.isChecked()), "   ".join(res.unseen_failures()))

    @staticmethod
    def _step_text(st) -> str:
        r = st.result
        if not r.success:
            return r.message
        if st.kind == "fixture":
            v = r.values
            return f"dời ({v['dx']:+.2f}, {v['dy']:+.2f}) px, xoay {v['dangle_deg']:+.3f}°"
        spec = PIPELINE_SPECS.get(r.tool_name)
        text = spec.summary(r) if spec else ""
        if r.message:
            text = f"{text} · {r.message}" if text else r.message
        return text

    def _fill_pipeline_table(self, res: PipelineResult | None):
        steps = self.pipeline.steps if self.pipeline else []
        self.pipe_table.setRowCount(len(steps))
        for i, step in enumerate(steps):
            st = res.steps.get(step.name) if res else None
            if isinstance(step, GaugeStep):
                src = f"{step.sources[0]}.{step.field}" if step.field else ", ".join(step.sources)
                tool = f"Gauge {step.tool.mode} ← {src}"
            else:
                tool = "Fixture ← " + ", ".join(step.sources) if hasattr(step, "sources") else step.tool.name
            if hasattr(step, "fixture") and isinstance(step.fixture, str):
                tool += f"  [{step.fixture}]"
            if st is None:
                status, text, ms, color = "", "", "", None
            else:
                status, text = st.status, self._step_text(st)
                ms = "" if st.skipped else f"{st.result.elapsed_ms:.1f}"
                color = "#2E9E4F" if status == "OK" else "#C0392B"
            for j, val in enumerate((step.name, status, text, tool, ms)):
                item = QTableWidgetItem(str(val))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if j == 1 and color:
                    item.setForeground(QColor(color))
                self.pipe_table.setItem(i, j, item)

    def _pipeline_row_selected(self):
        """Hiện chi tiết bước được chọn ở khung Kết quả bên phải (dùng lại bảng của từng Tool)."""
        rows = {i.row() for i in self.pipe_table.selectedItems()}
        if not rows or self.pipeline_result is None:
            return
        name = self.pipe_table.item(min(rows), 0).text()
        st = self.pipeline_result.steps.get(name)
        if st is None:
            return
        r = st.result
        # Gauge mode "value" không có nhãn riêng (gộp vào bước nguồn) nên làm nổi nhãn của bước nguồn.
        shown = {g.step for g in self.view.graphics if g.label}
        self.view.set_focus_step(name if name in shown or not st.sources else st.sources[0])
        self.summary.setStyleSheet("" if r.success else "color: #e05050")
        self.summary.setText(f"[{name}] {self._step_text(st)}")
        if st.kind == "fixture" and r.success:
            v = r.values
            cols = ["đại lượng", "giá trị"]
            rows_ = [["gốc x", f"{v['x']:.3f}"], ["gốc y", f"{v['y']:.3f}"], ["góc (°)", f"{v['angle_deg']:.3f}"],
                     ["dời x so với train", f"{v['dx']:+.3f}"], ["dời y so với train", f"{v['dy']:+.3f}"],
                     ["xoay so với train (°)", f"{v['dangle_deg']:+.3f}"], ["nguồn", ", ".join(v["sources"])]]
        elif r.success and r.tool_name in PIPELINE_SPECS:
            cols, rows_ = PIPELINE_SPECS[r.tool_name].table(r)
        else:
            cols, rows_ = [], []
        self.table.clear()
        self.table.setColumnCount(len(cols))
        self.table.setRowCount(len(rows_))
        self.table.setHorizontalHeaderLabels(cols)
        for i, row in enumerate(rows_):
            for j, val in enumerate(row):
                item = QTableWidgetItem(str(val))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(i, j, item)
        self.plot.set_data(r.values if r.success else None)

    # ------------------------------------------------------------------ thanh trạng thái

    def _show_cursor(self, x: float, y: float):
        if self.image is None:
            return
        h, w = self.image.shape
        col, row = round(x), round(y)          # pixel chứa điểm: tâm pixel là số nguyên
        val = f"{self.image[row, col]}" if 0 <= col < w and 0 <= row < h else "—"
        mm = ""
        c = self.calibration
        if c is not None and (c.image_size is None or tuple(c.image_size) == (w, h)):
            X, Y = c.to_mm((x, y))[0]
            mm = f"   ·   {X:.2f}, {Y:.2f} mm"
        self.statusBar().showMessage(
            f"x = {x:8.2f}   y = {y:8.2f}{mm}   pixel ({col}, {row}) = {val}   ·   zoom {self.view.zoom() * 100:.0f} %")


def _parse_self_test(args: list[str]) -> tuple[str, str | None] | None:
    """`--self-test bao_cao.json [anh_chup.png]` → (báo cáo, ảnh chụp)."""
    if not args or args[0] != "--self-test":
        return None
    return (args[1] if len(args) > 1 else "self_test.json", args[2] if len(args) > 2 else None)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    test = _parse_self_test(argv[1:])
    app = QApplication.instance() or QApplication(argv)
    app.setStyle("Fusion")
    from .self_test import app_icon_path
    app.setWindowIcon(QIcon(str(app_icon_path())))
    crash_log.install(app_paths.log_file(), f"Vision Toolkit {__version__}", show_dialog=test is None)
    if test:
        from .self_test import run
        return run(*test)
    w = MainWindow()
    w.show()
    if len(argv) > 1:
        w.open_path(argv[1])                       # ảnh, hoặc file job (kèm ảnh ghi trong file)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
