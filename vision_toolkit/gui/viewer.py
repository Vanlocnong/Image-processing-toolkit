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
Cấu hình job (buổi 19): "Lưu job" (Ctrl+Shift+S) ghi Pipeline + thư mục ảnh + kiểu CSV vào một file (io/job_config.py). Khung Pipeline báo
"chưa lưu" khi nội dung khác file; mở job khác hoặc thoát thì hỏi trước.
Cây tool (buổi 20): tab "Cây tool" của khung Pipeline (job_tree.py) hiện đầu vào / đầu ra từng bước và dây nối. Bảng cũ ở tab bên cạnh;
chọn ở đâu thì tab kia chọn theo.
Sửa job (buổi 21): thêm / xóa / đổi thứ tự / đổi tên bước, kéo dây ngay trên cây. Luật nằm ở core/job_edit.py; viewer gói mỗi lần sửa bằng
_edit: nhớ để hoàn tác (Ctrl+Z) → sửa → train Fixture vừa đổi nguồn → chạy lại. Tool mới lấy từ bảng điều khiển bên phải.
Số đo vào tham số + [Outputs] (buổi 22): cây gửi yêu cầu, ParamLinkDialog (link_dialog.py) hỏi hệ số và giới hạn, job_edit nối.
Sửa tool đã nằm trong job (buổi 22): đưa tool + ROI của bước đó lên bảng điều khiển bên phải (StepEdit), chỉnh thử, rồi Áp dụng. ROI hiện theo ảnh đang
mở nhưng luôn lưu theo ảnh train. Trong lúc sửa, job không đổi cho tới khi bấm Áp dụng.
Code trong job (buổi 23): tab Code cạnh tab Tool (code_panel.py), dùng chung một lần sửa với StepEdit: Áp dụng thì tham số, ROI và code cùng vào job. Bước
Script chỉ có code. Mở file có code lạ thì hỏi trước khi cho chạy (code_trust.py).
Đọc mã và đọc chữ (buổi 24): CodeReader dùng bảng như tool khác; Ocr có thêm khung "Bộ chữ" (font_box.py) để dạy ký tự từ ROI.
Ảnh Bayer / RAW (buổi 26): File ▸ Chuyển đổi ảnh… (convert_dialog.py). Job có bước ImageConvert thì khung ảnh hiện ảnh ĐÃ ĐỔI, và tool ở bảng điều khiển
cũng chạy trên ảnh đang hiện: self.image là ảnh vào của job, self.view.image là ảnh đang nhìn và đang đo.
Mở file job (buổi 15): menu nào cũng đi qua open_job_file, tự nhận ra file là Tool + ROI hay Pipeline.
"""
from __future__ import annotations

import copy
import sys
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDockWidget,
                               QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGridLayout, QGroupBox, QHeaderView, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow,
                               QMenu, QMessageBox,
                               QPushButton, QScrollArea, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from ..calibration.pixel_to_mm import Calibration, CalibrationError
from ..calibration.target import target_graphics
from ..core.tool import Graphic, ToolResult
from ..io.image_source import list_images, load_gray
from ..io.raw_file import find_config, is_raw, load_config
from ..io.calibration_file import load_calibration, save_calibration
from ..io.job_file import CALIBRATION, PIPELINE, job_kind
from ..io.job_config import Job, RunConfig, changed_parts, load_job, save_job
from ..io.tool_file import load_tool, save_tool
from ..core import job_edit
from ..core.links import ParamLink
from ..core.pipeline import DAT, LOI, UNWIRED, FixtureStep, GaugeStep, GeometryStep, Pipeline, PipelineResult, ScriptStep, ToolStep, script_inputs
from ..core.script import AFTER_RUN, RUN, Script, ScriptError, ScriptRun, run_step_script, run_tool_script
from ..core.transform import Transform2D
from ..tools.image_convert import TO_BAYER, TO_GRAY, ImageConvertTool
from ..tools.pattern_match import train_template
from .. import __version__
from . import app_paths, code_trust, crash_log
from . import roi_edit as re_
from .batch_dialog import BatchDialog
from .calibration_dialog import CalibrationDialog
from .font_box import FontBox
from .convert_dialog import ConvertDialog
from .code_panel import AllowCodeDialog, CodePanel, readable
from .image_view import LABEL_MODES, ImageView
from .job_tree import JobTree
from .geometry_dialog import GEOMETRY_MODES, GeometryDialog
from .link_dialog import ParamLinkDialog
from .qt_image import gray_to_qimage
from .profile_plot import ProfilePlot
from .param_form import ParamForm
from .tool_registry import GAUGE, GEOMETRY, PIPELINE_SPECS, TOOLS, ToolSpec, mm_text

ROOT_DIR = app_paths.resource_root()                  # mã nguồn: thư mục dự án; bản .exe: thư mục _internal
SAMPLES_DIR = ROOT_DIR / "samples" / "images"
PLATE_DIR = ROOT_DIR / "samples" / "plate"          # ảnh tấm chi tiết cho Pipeline + Fixture (buổi 11)
LIGHT_DIR = ROOT_DIR / "samples" / "anh_sang"       # cùng tấm đó, đèn mạnh yếu khác nhau (buổi 22)
SFR_DIR = ROOT_DIR / "samples" / "sfr"              # chart cạnh nghiêng cho MTF/SFR (buổi 17)
CALIB_DIR = ROOT_DIR / "samples" / "calib"          # tấm mẫu + chi tiết đo bằng mm (buổi 18)
BAYER_DIR = ROOT_DIR / "samples" / "bayer"          # ảnh Bayer và RAW giả lập (buổi 26)
LABEL_DIR = ROOT_DIR / "samples" / "ma_va_chu"      # nhãn có mã và số sê-ri in (buổi 24)
CALIB_FILTER = "Hiệu chuẩn (*.json);;Tất cả (*)"
TOOL_FILTER = "Tool + ROI (*.json);;Tất cả (*)"
PIPELINE_FILTER = "Pipeline (*.json);;Tất cả (*)"
IMAGE_FILTER = "Ảnh (*.png *.bmp *.tif *.tiff *.jpg *.jpeg *.raw);;Tất cả (*)"
GAUGE_MODES = (("value", "Một số đo có sẵn (bề rộng, bán kính…)"), ("distance", "Khoảng cách hai điểm"),
               ("point_line", "Khoảng cách từ điểm tới đường"), ("angle", "Góc giữa hai đường"),
               ("text", "So hai chuỗi (mã và chữ in có giống nhau không)"))
NEW_JOB = "job_moi"
ROI_LABELS = {re_.RECT: "Rect (thẳng trục)", re_.ROTATED: "RotatedRect (xoay)", re_.ANNULUS: "Annulus (vành khuyên)"}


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


@dataclass
class StepEdit:
    """Một bước tool đang được sửa trên bảng điều khiển.

    roi_train   ROI hiện tại của lần sửa, tọa độ ảnh train
    moved       người dùng đã đổi ROI (ở ảnh này hoặc ảnh trước đó trong cùng lần sửa)
    T           phép dời ảnh train → ảnh đang mở; None = trùng nhau
    why         khác rỗng: trên ảnh đang mở không đặt được ROI, vì sao
    code        nội dung tab Code lúc vừa đưa lên, "" = chưa có code
    shape, form, template, font   đúng như lúc vừa đưa lên bảng, để biết người dùng đổi gì"""
    step: ToolStep | ScriptStep
    roi_train: object
    template: object = None
    font: object = None
    moved: bool = False
    T: Transform2D | None = None
    why: str = ""
    shape: object = None
    form: dict | None = None
    code: str = ""

    @property
    def is_script(self) -> bool:
        return isinstance(self.step, ScriptStep)


class AddToolDialog(QDialog):
    """Tên bước mới và ROI đi theo Fixture nào. Tool, tham số, ROI lấy nguyên từ bảng điều khiển."""

    def __init__(self, tool_name: str, name: str, fixtures: list[str], default: str | None, where, has_roi: bool, parent=None):
        """fixtures: chọn được cái nào; default: cái chọn sẵn. where(fixture) → câu nói bước sẽ nằm ở đâu."""
        super().__init__(parent)
        self.setWindowTitle(f"Thêm {tool_name} vào job")
        self.name = QLineEdit(name)
        self.name.selectAll()
        self.fixture = QComboBox()
        self.fixture.addItem("Không, đứng yên theo ảnh", None)
        for f in fixtures:
            self.fixture.addItem(f, f)
        if has_roi:
            self.fixture.setCurrentIndex(self.fixture.findData(default))
        else:
            self.fixture.setEnabled(False)
        form = QFormLayout()
        form.addRow("Tên bước", self.name)
        form.addRow("Dời ROI theo", self.fixture)
        self.where = QLabel(where(self.fixture.currentData()))
        self.fixture.currentIndexChanged.connect(lambda _: self.where.setText(where(self.fixture.currentData())))
        form.addRow("Vị trí", self.where)
        if not has_roi:
            form.addRow(QLabel("Chưa vẽ ROI: tool chạy trên cả ảnh."))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(buttons)


class StepTable(QTableWidget):
    """Bảng các bước của Pipeline. Ba cột phải đọc (Bước, Trạng thái, Kết quả) luôn nằm vừa khung, Kết quả xuống dòng khi dài.
    Tool và thời gian nằm sau, kéo ngang mới thấy (sửa buổi 19: trước đó cột Kết quả giãn theo dòng dài nhất nên bị cắt)."""

    HEADERS = ["Bước", "Trạng thái", "Kết quả", "Tool  [Fixture dùng]", "ms"]
    RESULT, MIN_RESULT = 2, 160

    def __init__(self):
        super().__init__(0, len(self.HEADERS))
        self.setHorizontalHeaderLabels(self.HEADERS)
        self.verticalHeader().setVisible(False)
        self.setWordWrap(True)
        self.setHorizontalScrollMode(QTableWidget.ScrollMode.ScrollPerPixel)
        head = self.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        head.setSectionResizeMode(self.RESULT, QHeaderView.ResizeMode.Fixed)
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)

    def fit(self):
        used = self.columnWidth(0) + self.columnWidth(1)
        self.setColumnWidth(self.RESULT, max(self.MIN_RESULT, self.viewport().width() - used))
        self.resizeRowsToContents()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()

    def showEvent(self, e):                    # nằm ở tab ẩn thì điền xong vẫn chưa biết bề rộng thật
        super().showEvent(e)
        self.fit()


class MainWindow(QMainWindow):
    def __init__(self, ask_unsaved: bool = False):
        """ask_unsaved: hỏi trước khi bỏ job chưa lưu. Chỉ bật khi có người ngồi trước màn hình (main): script, tự kiểm tra và
        test không ai bấm được hộp thoại, bật lên là treo."""
        super().__init__()
        self.ask_unsaved = ask_unsaved
        self.setWindowTitle("Vision Toolkit — Viewer")
        self.resize(1500, 950)
        self.image: np.ndarray | None = None
        self.path: Path | None = None
        self.last_result: ToolResult | None = None
        self.template: np.ndarray | None = None          # mẫu đã train (PatternMatch)
        self.font: tuple = ()                            # bộ chữ đã dạy (Ocr, buổi 24)
        self.template_box: tuple[float, float, float, float] | None = None   # (x0, y0, x1, y1) vùng đã train
        self.hidden_params: dict = {}     # tham số không có ô nhập (seed...) đọc từ file: giữ lại khi chạy/lưu
        self._loading = False             # đang điền form từ file: tạm không tự chạy sau từng ô
        self.pipeline: Pipeline | None = None
        self.pipeline_train_image: Path | None = None
        self.pipeline_result: PipelineResult | None = None
        self.batch_dialog: BatchDialog | None = None
        self.calibration: Calibration | None = None      # px → mm của camera đang dùng (buổi 18)
        self.calib_from_job = False       # hiệu chuẩn đi theo job: đóng / đổi job thì bỏ. False = người dùng tự mở, giữ lại
        self.job_path: Path | None = None                # file của job đang mở (buổi 19)
        self.run_config = RunConfig()
        self.job_notes: dict = {}
        self._saved_job: dict | None = None              # nội dung lúc mở / lưu gần nhất, để biết có gì chưa lưu
        self.result_image: np.ndarray | None = None      # pipeline_result là của ảnh nào (tắt "Tự chạy" thì có thể là ảnh trước)
        self.editing: StepEdit | None = None             # bước đang sửa trên bảng điều khiển (buổi 22)
        self.history = job_edit.History(self._job_state, self._restore_job_state)      # hoàn tác (buổi 21)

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

        self.edit_box = QGroupBox("Đang sửa bước")
        self.edit_box.setStyleSheet("QGroupBox { font-weight: bold; border: 2px solid #B26A00; margin-top: 8px; padding-top: 8px }"
                                    "QGroupBox::title { subcontrol-origin: margin; left: 8px; color: #B26A00 }")
        el = QVBoxLayout(self.edit_box)
        self.edit_note = QLabel()
        self.edit_note.setWordWrap(True)
        el.addWidget(self.edit_note)
        row = QHBoxLayout()
        self.edit_apply = QPushButton("Áp dụng vào job")
        self.edit_apply.clicked.connect(self.apply_step_edit)
        self.edit_cancel = QPushButton("Thôi")
        self.edit_cancel.clicked.connect(self.cancel_step_edit)
        row.addWidget(self.edit_apply, 1)
        row.addWidget(self.edit_cancel)
        el.addLayout(row)
        self.edit_box.hide()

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

        self.font_box = FontBox()
        self.font_box.teach_requested.connect(self.teach_from_roi)
        self.font_box.changed.connect(self._set_font)
        lay.addWidget(self.font_box)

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
        self.code_panel = CodePanel()
        self.code_panel.changed.connect(self._update_job_label)
        self.panel_tabs = QTabWidget()
        self.panel_tabs.addTab(scroll, "Tool")
        self.panel_tabs.addTab(self.code_panel, "Code")
        both = QWidget()                             # khung "Đang sửa bước" nằm trên hai tab: Áp dụng lấy cả hai
        bl = QVBoxLayout(both)
        bl.setContentsMargins(4, 0, 4, 4)
        bl.addWidget(self.edit_box)
        bl.addWidget(self.panel_tabs, 1)
        dock.setWidget(both)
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
        self.job_label = QLabel()
        self.job_label.setWordWrap(True)
        self.job_label.setStyleSheet("color: gray")
        lay.addWidget(self.job_label)
        grid = QGridLayout()                      # hai hàng: sáu nút một hàng làm khung này rộng ra, ảnh ở giữa bị hẹp lại
        for i, (text, slot) in enumerate((("Mở…", self.load_pipeline_dialog), ("Lưu", self.save_job),
                                          ("Dung sai…", self.edit_gauge_dialog), ("Chạy (F6)", self.run_pipeline),
                                          ("Cả thư mục…", self.open_batch_dialog), ("Train lại", self.train_pipeline))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            grid.addWidget(b, i // 3, i % 3)
        lay.addLayout(grid)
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
        self.pipe_table = StepTable()
        self.pipe_table.itemSelectionChanged.connect(self._pipeline_row_selected)
        self.pipe_table.cellDoubleClicked.connect(lambda row, _: self.activate_step(self.pipeline.steps[row].name))
        self.pipe_tree = JobTree()
        self.pipe_tree.step_selected.connect(self._tree_step_selected)
        self.pipe_tree.step_activated.connect(self.activate_step)
        self.pipe_tree.edit_requested.connect(self.begin_step_edit)
        self.pipe_tree.param_requested.connect(self.link_param_dialog)
        self.pipe_tree.code_requested.connect(lambda name: self.begin_step_edit(name, code=True))
        self.pipe_tree.script_input_requested.connect(self.add_script_input)
        self.pipe_tree.script_input_rename_requested.connect(self.rename_script_input_dialog)
        self.pipe_tree.output_requested.connect(self.add_output)
        self.pipe_tree.output_rename_requested.connect(self.rename_output_dialog)
        self.pipe_tree.output_move_requested.connect(self.move_output)
        self.pipe_tree.connect_requested.connect(self.connect_wire)
        self.pipe_tree.disconnect_requested.connect(self.disconnect_wire)
        self.pipe_tree.move_requested.connect(self.move_step)
        self.pipe_tree.remove_requested.connect(self.remove_step)
        self.pipe_tree.rename_requested.connect(self.rename_step_dialog)
        self.pipe_tree.refused.connect(self._refused)
        self.pipe_tree.drag_hint.connect(self.statusBar().showMessage)
        self.add_menu = self._build_add_menu()
        self.pipe_tree.add_menu = self.add_menu
        tree_tab = QWidget()
        tl = QVBoxLayout(tree_tab)
        tl.setContentsMargins(0, 4, 0, 0)
        row = QHBoxLayout()
        add = QPushButton("Thêm bước")
        add.setMenu(self.add_menu)
        row.addWidget(add, 1)
        self.edit_buttons = {}
        for text, tip, slot in (("Xóa", "Xóa bước đang chọn (Delete)", lambda: self.remove_step(self.pipe_tree.current_step())),
                                ("▲", "Đưa bước lên (Alt+↑)", lambda: self.pipe_tree.nudge(-1)),
                                ("▼", "Đưa bước xuống (Alt+↓)", lambda: self.pipe_tree.nudge(1)),
                                ("Hoàn tác", "Ctrl+Z. Làm lại: Ctrl+Y", self.undo)):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, slot=slot: slot())
            if len(text) == 1:
                b.setFixedWidth(34)
            row.addWidget(b)
            self.edit_buttons[text] = b
        tl.addLayout(row)
        row = QHBoxLayout()
        self.tree_wired = QCheckBox("Chỉ hiện đầu nối có dây")
        self.tree_wired.toggled.connect(self.pipe_tree.set_wired_only)
        row.addWidget(self.tree_wired, 1)
        for text, slot in (("Gập hết", self.pipe_tree.collapseAll), ("Mở hết", self.pipe_tree.expandAll)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        tl.addLayout(row)
        tl.addWidget(self.pipe_tree, 1)
        self.pipe_tabs = QTabWidget()
        self.pipe_tabs.addTab(tree_tab, "Cây tool")
        self.pipe_tabs.addTab(self.pipe_table, "Bảng kết quả")
        lay.addWidget(self.pipe_tabs, 1)
        hint = QLabel("Kéo từ đầu ra (xanh) tới đầu vào (tím): nối dây. Kéo dòng tên bước: đổi thứ tự. Chuột phải: mọi thao tác khác. "
                      "Bấm đúp tool: sửa tham số, ROI, code; bấm đúp Gauge: sửa dung sai. Phím L: đổi kiểu nhãn trên ảnh.")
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
            for folder, title in ((PLATE_DIR, "Tấm chi tiết (buổi 11)"), (LIGHT_DIR, "Tấm chi tiết, đèn mạnh yếu (buổi 22)"),
                                  (SFR_DIR, "Chart đo MTF (buổi 17)"), (LABEL_DIR, "Nhãn có mã và chữ in (buổi 24)")):
                if folder.is_dir():
                    pm = sm.addMenu(title)
                    for f in [*sorted(folder.glob("*.png")), *sorted(folder.glob("bang_chu/*.png"))]:
                        pm.addAction(f.name, lambda f=f: self.open_image(f))
            if BAYER_DIR.is_dir():
                pm = sm.addMenu("Ảnh Bayer và RAW (buổi 26)")
                for f in [*sorted(BAYER_DIR.glob("*.png")), *sorted(BAYER_DIR.glob("kieu/*.png")), *sorted(BAYER_DIR.glob("raw/*.raw"))]:
                    pm.addAction(f.name, lambda f=f: self.open_image(f))
            if CALIB_DIR.is_dir():
                pm = sm.addMenu("Tấm mẫu và chi tiết đo mm (buổi 18)")
                for f in [*sorted(CALIB_DIR.glob("*.png")), *sorted((CALIB_DIR / "vat").glob("*.png"))]:
                    pm.addAction(f.name, lambda f=f: self.open_image(f))
        self._action(m, "Ảnh kế tiếp trong thư mục", "PgDown", lambda: self.step_image(+1))
        self._action(m, "Ảnh trước trong thư mục", "PgUp", lambda: self.step_image(-1))
        m.addSeparator()
        self._action(m, "Chuyển đổi ảnh Bayer / RAW…", "Ctrl+I", self.open_convert_dialog)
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
        self._action(p, "Job mới", "Ctrl+N", self.new_job)
        self._action(p, "Mở Pipeline…", "Ctrl+Shift+P", self.load_pipeline_dialog)
        p.addSeparator()
        self.undo_action = self._action(p, "Hoàn tác", "Ctrl+Z", self.undo)
        self.redo_action = self._action(p, "Làm lại", "Ctrl+Y", self.redo)
        p.addMenu(self.add_menu)
        p.addSeparator()
        self._action(p, "Chạy Pipeline", "F6", self.run_pipeline)
        self._action(p, "Chạy cả thư mục, ghi CSV…", "Ctrl+F6", self.open_batch_dialog)
        self._action(p, "Train lại Fixture trên ảnh này", "", self.train_pipeline)
        self._action(p, "Sửa dung sai Gauge đang chọn…", "", self.edit_gauge_dialog)
        self._action(p, "Cho phép chạy code trong job…", "", self.allow_code)
        self._action(p, "Lưu job", "Ctrl+Shift+S", self.save_job)
        self._action(p, "Lưu job thành file khác…", "", self.save_pipeline_dialog)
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
                "Giao diện dùng Qt / PySide6 (giấy phép LGPLv3). Xử lý ảnh dùng OpenCV (Apache 2.0) và NumPy (BSD). "
                "Giải mã mã vạch dùng zxing-cpp (Apache 2.0).")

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
        if is_raw(path):
            side = find_config(path)
            c = load_config(side)
            self.statusBar().showMessage(f"{Path(path).name}: RAW {c.describe()} → xám {c.gray_bits} bit, cấu hình {side.name}")
        return True

    def set_image(self, image: np.ndarray, path: Path | None = None):
        if self.editing is not None:
            self._hold_edit_roi()                    # ROI đang vẽ theo ảnh cũ: đổi về tọa độ ảnh train trước khi ảnh cũ mất
        self.image, self.path = image, path
        self.view.set_image(image)
        h, w = image.shape
        name = path.name if path else "(ảnh trong bộ nhớ)"
        self.setWindowTitle(f"Vision Toolkit — Viewer — {name}  [{w}×{h}, {image.dtype}]")
        self._clear_result()
        if self.editing is not None:
            self._carry_edit_to_new_image()
            return
        if self.pipeline is not None and self.pipe_auto.isChecked():
            self.run_pipeline()
        elif self.view.roi is not None and self.auto_run.isChecked():
            self.run_tool()

    def _show(self, image: np.ndarray):
        """Đổi ảnh đang hiện (không phải ảnh vào của job)."""
        if image is not self.view.image:
            self.view.set_image(image, keep_view=True)

    def open_convert_dialog(self) -> ConvertDialog:
        """Cửa sổ riêng, không chặn viewer: lưu xong một ảnh có thể quay lại đổi ảnh khác."""
        self.convert_dialog = dlg = ConvertDialog(self.image, self.path, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dlg.open_requested.connect(self.set_image)
        dlg.show()
        return dlg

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
        dlg = CalibrationDialog(self.view.image, app_paths.image_ref(self.path) or "", self)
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

    def set_calibration(self, calib: Calibration | None, from_job: bool = False):
        self.calibration, self.calib_from_job = calib, from_job and calib is not None
        self._update_calib_label()
        if self.last_result is not None:
            self.show_result(self.last_result)

    def _update_calib_label(self):
        """Hiệu chuẩn của viewer (con trỏ, Tool chạy lẻ) và của job là hai thứ riêng: khác nhau thì phải nói ra (sửa buổi 19)."""
        calib = self.calibration
        if calib is None:
            text = "Chưa hiệu chuẩn"
        else:
            lo, hi = calib.scale_range()
            text = f"Đã hiệu chuẩn: {(lo + hi) / 2:.4f} mm/px" + (" (đổi theo vị trí)" if hi / lo > 1.001 else "")
            p = self.pipeline
            if p is not None and p.calibration is None:
                mm = any(isinstance(s, GaugeStep) and s.tool.needs_calibration for s in p.steps)
                text += "  ·  job đang mở " + ("CHƯA gắn hiệu chuẩn" if mm else "đo bằng px")
            elif p is not None and p.calibration is not calib:
                text += "  ·  job đang mở dùng hiệu chuẩn khác"
        self.calib_label.setText(text)
        self.calib_label.setToolTip(calib.summary() if calib else "Menu Hiệu chuẩn, Ctrl+K")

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
        self._update_calib_label()
        self._update_job_label()
        if self.image is not None:
            self.run_pipeline()
        else:
            self._fill_pipeline_table(None)          # cây có thêm nút Hiệu chuẩn
        self.statusBar().showMessage("Đã gắn hiệu chuẩn vào Pipeline (chỉ trong bộ nhớ, lưu bằng Pipeline ▸ Lưu job)")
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
        self.font_box.setVisible(spec.teachable)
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
        result = tool.run(self.view.image, roi.to_roi() if roi else None)
        self.show_result(result)
        return result

    def _build_tool(self):
        """Dựng Tool từ form (+ tham số ẩn đọc từ file). Tham số sai thì báo lỗi, trả None."""
        try:
            return self.spec().create({**self.hidden_params, **self.form.values()}, template=self.template, font=self.font)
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
        if self._edit_in_the_way():
            return False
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
            self._show_tool(tool)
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

    def _show_tool(self, tool):
        """Đưa tool lên bảng điều khiển: loại tool, tham số, mẫu. Gọi khi _loading = True để không chạy lại sau từng ô."""
        self.tool_combo.setCurrentText(tool.name)              # → _select_tool: form mới, hidden_params = {}
        spec = self.spec()
        shown = {p.name for p in spec.params}
        params = tool.get_params()
        for name in shown:
            self.form.set_value(name, params[name])
        self.hidden_params = {k: v for k, v in params.items() if k not in shown}
        if spec.trainable:
            self._set_template(tool.template, None)
        if spec.teachable:
            self._set_font(tool.font)

    def _set_font(self, font: tuple):
        """Thay bộ chữ rồi chạy lại (trừ lúc đang nạp cả tool)."""
        self.font = font
        self.font_box.show_font(font)
        self._maybe_run()

    def teach_from_roi(self, text: str) -> bool:
        """Dạy dòng chữ trong ROI: tách và gán tên từng ký tự là việc của OcrTool.teach."""
        if self.image is None or self.view.roi is None:
            self._show_error("Cần mở ảnh và vẽ ROI ôm một dòng chữ trước khi dạy")
            return False
        tool = self._build_tool()
        if tool is None:
            return False
        try:
            font = tool.teach(self.view.image, self.view.roi.to_roi(), text)
        except (ValueError, TypeError) as exc:
            result = tool.run(self.view.image, self.view.roi.to_roi())      # giữ các khung ký tự trên ảnh: đó là thứ cần nhìn để sửa
            self.show_result(result)
            self.font_box.show_problem(str(exc))
            return False
        added = len(font) - len(self.font)
        self._set_font(font)
        self.statusBar().showMessage(f"Đã dạy thêm {added} mẫu" if added else "Các mẫu này đã có sẵn, bộ chữ không đổi")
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
            self.template = train_template(self.view.image, core_roi)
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
        if self.editing is not None:
            self._update_code_names()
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
        if self._edit_in_the_way():
            return
        name = self.job_path.name if self.job_path else f"{self.pipeline.name}.json"
        if self.job_path is not None and app_paths.is_sample_job(self.job_path):
            name = f"{self.job_path.stem}_cua_toi.json"
        path, _ = QFileDialog.getSaveFileName(self, "Lưu job", str(self._save_dir() / name), PIPELINE_FILTER)
        return self.save_pipeline_file(path) if path else False

    def save_pipeline_file(self, path) -> bool:
        """Ghi cả job: Pipeline + ảnh train + cách chạy thư mục. Từ đây "Lưu job" ghi vào file này."""
        if self.job_path is None and self.pipeline.name == NEW_JOB:
            self.pipeline.name = Path(path).stem         # job dựng mới lấy tên theo file; thư mục kết quả cũng dùng tên này
        job = self._job()
        try:
            save_job(path, job)
        except OSError as exc:                 # hết chỗ, thư mục chỉ đọc, file đang bị chương trình khác giữ...
            QMessageBox.warning(self, "Không lưu được job", f"{exc}\n\nFile cũ (nếu có) còn nguyên.")
            return False
        self.job_path, self._saved_job = Path(path), job.to_dict()
        self._update_job_label()
        self.statusBar().showMessage(f"Đã lưu job vào {path}")
        return True

    # --- cấu hình job (buổi 19) ---

    def _job(self) -> Job:
        """Ảnh ghi trong file job phải là ảnh TRAIN, không phải ảnh đang mở (sửa buổi 12)."""
        return Job(self.pipeline, app_paths.image_ref(self.pipeline_train_image), self.run_config, self.job_notes)

    def save_job(self) -> bool:
        """Ghi đè file đang mở, không hỏi tên. Chưa có file, hoặc đang mở JOB MẪU: hỏi chỗ lưu, gợi ý tên mới (buổi 21).
        Job mẫu còn là dữ liệu cho test, và trong bản .exe thì cập nhật phần mềm là mất."""
        if self.pipeline is None:
            self.statusBar().showMessage("Chưa có Pipeline để lưu")
            return False
        if self._edit_in_the_way():
            return False
        if self.job_path is None or app_paths.is_sample_job(self.job_path):
            return bool(self.save_pipeline_dialog())
        return self.save_pipeline_file(self.job_path)

    def unsaved_changes(self) -> list[str]:
        """Phần nào của job khác với file. Rỗng = không có gì để mất."""
        if self.pipeline is None or self._saved_job is None:
            return []
        doing = [f"bước {self.editing.step.name} đang sửa, chưa Áp dụng"] if self._edit_dirty() else []
        return changed_parts(self._saved_job, self._job().to_dict()) + doing

    def confirm_leave_job(self) -> bool:
        """Gọi trước khi bỏ job đang mở. True = đi tiếp được (không có gì chưa lưu, đã lưu xong, hoặc người dùng chọn bỏ)."""
        changes = self.unsaved_changes() if self.ask_unsaved else []
        if not changes:
            return True
        name = self.job_path.name if self.job_path else self.pipeline.name
        box = QMessageBox(QMessageBox.Icon.Question, "Job chưa lưu",
                          f"{name} có thay đổi chưa lưu:\n" + "\n".join(f"  •  {c}" for c in changes), parent=self)
        save = box.addButton("Lưu", QMessageBox.ButtonRole.AcceptRole)
        drop = box.addButton("Bỏ thay đổi", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("Hủy", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(save)
        box.setEscapeButton(cancel)
        box.exec()
        if box.clickedButton() is save:
            return self.save_job()                      # lưu hỏng thì ở lại, không bỏ mất thay đổi
        return box.clickedButton() is drop

    def _update_job_label(self, note: str = ""):
        """Hai dòng đầu khung Pipeline: tên + số bước, rồi tên file, đã lưu hay chưa, thư mục ảnh của lô."""
        p = self.pipeline
        if p is None:
            self.pipe_name.setText("Chưa mở Pipeline (menu Pipeline ▸ Mở, Ctrl+Shift+P)")
            self.job_label.setText("")
            self.job_label.setToolTip("")
            return
        lost = len(p.unwired())
        todo = [f"{lost} đầu vào chưa nối"] * bool(lost) + ["chưa train"] * (not p.trained) + ["code chưa được phép chạy"] * (not p.code_allowed)
        warn = f"  ·  <span style='color:#e05050'>{', '.join(todo)}</span>" if todo else ""
        self.pipe_name.setText(f"<b>{escape(p.name)}</b> — {len(p.steps)} bước{note}{warn}")
        changes = self.unsaved_changes()
        parts = [escape(self.job_path.name) if self.job_path else "chưa có file"]
        if changes:
            parts.append("<b>● chưa lưu</b>")
        folder = app_paths.resolve_image(self.run_config.image_folder)
        if folder is not None:
            parts.append(f"ảnh: {escape(folder.name or str(folder))}")
        self.job_label.setText("  ·  ".join(parts))
        self.job_label.setToolTip(f"File job: {self.job_path or '(chưa có)'}\nThư mục ảnh: {folder or '(chưa ghi trong job)'}"
                                  + ("\nChưa lưu: " + "; ".join(changes) if changes else ""))

    def _batch_config_changed(self, config: RunConfig):
        """Cửa sổ chạy thư mục còn mở từ job trước (đang chạy dở) thì không được ghi vào job hiện tại."""
        if self.batch_dialog is not None and self.batch_dialog.pipeline is self.pipeline:
            self.run_config = config
            self._update_job_label()

    def _batch_save_requested(self):
        if self.batch_dialog.pipeline is not self.pipeline:
            self.statusBar().showMessage("Viewer đã mở job khác: không lưu cài đặt của cửa sổ này")
        else:
            self.save_job()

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
        lay.addWidget(QLabel("Chỉ đổi trong bộ nhớ. Muốn giữ lại: Pipeline ▸ Lưu job (Ctrl+Shift+S)"))
        lay.addWidget(buttons)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.apply_gauge(step.name, form.values())

    def apply_gauge(self, name: str, params: dict) -> bool:
        """Áp dung sai mới rồi chạy lại Pipeline. Sai (âm, cả hai phía đều không giới hạn) ⇒ báo lỗi, giữ giá trị cũ."""
        if self._edit_in_the_way():
            return False
        step = self.pipeline.step(name)

        def change():
            step.tool.set_params(**params)
            if step.field:                           # vd. đổi sang mm trong khi đang đo góc hay điểm khớp: không đổi được
                step.tool.check_sources(len(step.sources), step.field)
        try:
            self.history.run(f"sửa dung sai {name}", change)
        except ValueError as exc:
            QMessageBox.warning(self, "Dung sai không hợp lệ", str(exc))
            return False
        self._update_job_label()
        self.run_pipeline()
        self.pipe_table.selectRow(self.pipeline.names().index(name))
        self._pipeline_row_selected()
        return True

    def load_pipeline_file(self, path) -> bool:
        try:
            job = load_job(path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            QMessageBox.warning(self, "Không mở được Pipeline", str(exc))
            self.statusBar().showMessage(f"Không mở được Pipeline: {exc}")
            return False
        if not self.confirm_leave_job():
            self.statusBar().showMessage("Đã hủy mở job")
            return False
        self._end_edit()
        self._leave_batch_dialog()
        pipe = job.pipeline
        pipe.code_allowed = self._may_run_code(pipe, Path(path))
        self.pipeline, self.pipeline_result = pipe, None
        self.history.clear()
        self.job_path, self.run_config, self.job_notes = Path(path), job.run, job.notes
        if pipe.calibration is not None:
            self.set_calibration(pipe.calibration, from_job=True)
        elif self.calib_from_job:
            self.set_calibration(None)            # hiệu chuẩn của job trước, không dính gì tới job này
        self._update_calib_label()
        self.pipe_table.clearSelection()
        self.view.set_focus_step("")              # job trước có thể có bước trùng tên
        self._fill_pipeline_table(None)
        img = app_paths.resolve_image(job.image)
        self.pipeline_train_image = img           # để báo rõ khi "Train lại" trên ảnh khác
        self._saved_job = self._job().to_dict()
        self._update_job_label()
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
        self.batch_dialog = BatchDialog(self.pipeline, folder, self, self.run_config)
        self.batch_dialog.open_requested.connect(self.open_image)
        self.batch_dialog.config_changed.connect(self._batch_config_changed)
        self.batch_dialog.save_requested.connect(self._batch_save_requested)
        self.batch_dialog.show()
        return self.batch_dialog

    def _leave_batch_dialog(self):
        """Đổi / đóng job: cửa sổ chạy thư mục của job cũ đóng theo, trừ khi đang chạy dở (để chạy nốt, kết quả vẫn ghi đủ)."""
        if self.batch_dialog is not None and not self.batch_dialog.running:
            self.batch_dialog.close()

    def closeEvent(self, e):
        if not self.confirm_leave_job():
            e.ignore()
            return
        if self.batch_dialog is not None:
            self.batch_dialog.close()                           # chờ luồng phụ xong ảnh hiện tại
        super().closeEvent(e)

    def close_pipeline(self):
        if not self.confirm_leave_job():
            return
        self._end_edit()
        self._leave_batch_dialog()
        self.pipeline, self.pipeline_result, self.pipeline_train_image = None, None, None
        self.history.clear()
        self.job_path, self.run_config, self.job_notes, self._saved_job = None, RunConfig(), {}, None
        if self.calib_from_job:
            self.set_calibration(None)
        self._update_calib_label()
        self._update_job_label()
        self.pipe_verdict.setText("—")
        self.pipe_verdict.setStyleSheet("font-size: 16px; font-weight: bold")
        self.pipe_table.setRowCount(0)
        self.pipe_tree.show_job(None, None)
        if self.image is not None:
            self._show(self.image)
        self.view.set_graphics([])

    def run_pipeline(self) -> PipelineResult | None:
        """Chạy cả Pipeline trên ảnh đang mở. Viewer chỉ hiển thị; mọi logic Fixture nằm trong core/pipeline.py."""
        if self.pipeline is None:
            self.statusBar().showMessage("Chưa mở Pipeline (Pipeline ▸ Mở…)")
            return None
        if self.image is None:
            self.statusBar().showMessage("Chưa có ảnh")
            return None
        if not self.pipeline.steps:
            self.statusBar().showMessage("Job chưa có bước nào: bấm Thêm bước")
            return None
        self.result_image = self.image
        res = self.pipeline.run(self.image, partial=True, from_raw=is_raw(self.path))      # job dựng dở vẫn chạy: chỗ chưa nối báo LỖI riêng chỗ đó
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
        if self._edit_in_the_way():
            return False
        try:
            self.history.run("train lại", self._train_here)
        except Exception as exc:
            QMessageBox.warning(self, "Không train được", f"{exc}\n\n{self._train_hint()}")
            return False
        self._update_job_label(" (vừa train lại)")
        self.run_pipeline()
        return True

    def _train_here(self):
        self.pipeline.train(self.image, is_raw(self.path))
        self.pipeline_train_image = Path(self.path) if self.path else None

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

    # --- sửa job trên cây (buổi 21) ---

    def _build_add_menu(self) -> QMenu:
        menu = QMenu("Thêm bước", self)
        tool = menu.addAction("Tool ở bảng điều khiển…", self.add_tool_dialog)
        menu.aboutToShow.connect(lambda: tool.setText(f"{self.spec().name} ở bảng điều khiển bên phải…"))
        menu.addSeparator()
        menu.addAction("Fixture từ một tư thế (mẫu tìm được)", lambda: self.add_fixture_step(1))
        menu.addAction("Fixture từ hai điểm (hai lỗ)", lambda: self.add_fixture_step(2))
        menu.addSeparator()
        for direction, text in ((TO_GRAY, "ảnh Bayer → ảnh xám"), (TO_BAYER, "ảnh xám → ảnh Bayer")):
            menu.addAction(f"ImageConvert: {text}…", lambda d=direction: self.add_convert_dialog(d))
        menu.addSeparator()
        build = menu.addMenu("Dựng hình (đường, vòng tròn, giao điểm)")
        for tool_name, modes in GEOMETRY_MODES.items():
            build.addSeparator()
            for mode, text in modes.items():
                build.addAction(f"{tool_name}: {text}", lambda t=tool_name, m=mode: self.add_geometry_step(t, m))
        menu.addSeparator()
        for mode, text in GAUGE_MODES:
            menu.addAction(f"Gauge: {text}", lambda mode=mode: self.add_gauge_step(mode))
        menu.addSeparator()
        menu.addAction("Script: code Python tự viết", self.add_script_step)
        return menu

    def _job_state(self):
        """Bản sao SÂU: dung sai và tư thế train nằm trong đối tượng sửa tại chỗ, chép nông thì "trạng thái cũ" cũng đổi theo."""
        return copy.deepcopy(self.pipeline.steps), list(self.pipeline.outputs), self.pipeline_train_image

    def _restore_job_state(self, state):
        steps, outputs, self.pipeline_train_image = state
        self.pipeline.steps, self.pipeline.outputs = steps, list(outputs)

    def _refused(self, why: str):
        self.statusBar().showMessage(f"Không được: {why}")

    def _edit(self, label: str, change, select: str | None = None, box: bool = False) -> bool:
        """Mọi lần sửa job đi qua đây. select = bước chọn sau khi sửa (None = giữ bước đang chọn, "" = không chọn bước nào)."""
        if self._edit_in_the_way():
            return False
        keep = self.pipe_tree.current_step() if select is None else select
        note = []

        def change_and_train():
            note.extend(t for t in (change(), self._train_new_fixtures()) if t)
        try:
            self.history.run(label, change_and_train)
        except ValueError as exc:
            if box:
                QMessageBox.warning(self, "Không sửa được job", str(exc))
            self._refused(str(exc))
            return False
        self._job_changed(keep)
        self.statusBar().showMessage(". ".join([f"Đã {label}", *note, "Ctrl+Z để hoàn tác"]))
        return True

    def _job_changed(self, select: str):
        """Hiện lại sau khi danh sách bước đổi. Bảng nhớ dòng theo SỐ THỨ TỰ, nên phải chọn lại theo tên."""
        self.pipe_table.blockSignals(True)
        self.pipe_table.clearSelection()
        self.pipe_table.blockSignals(False)
        self.view.set_focus_step("")
        self._update_job_label()
        self._update_calib_label()
        if self.run_pipeline() is None:
            self.pipeline_result = None
            self._fill_pipeline_table(None)
            if self.image is not None:
                self._show(self.image)
            self.view.set_graphics([])
            self.pipe_verdict.setText("—")
            self.pipe_verdict.setStyleSheet("font-size: 16px; font-weight: bold")
        if select in self.pipeline.names():
            self.pipe_tree.select_step(select)
            self.pipe_table.selectRow(self.pipeline.names().index(select))

    def undo(self):
        self._time_travel(self.history.undo, "Đã hoàn tác", "Không còn gì để hoàn tác")

    def redo(self):
        self._time_travel(self.history.redo, "Đã làm lại", "Không còn gì để làm lại")

    def _time_travel(self, go, done: str, nothing: str):
        if self._edit_in_the_way():
            return
        keep = self.pipe_tree.current_step()
        label = go()
        if not label:
            self.statusBar().showMessage(nothing)
            return
        self._job_changed(keep)
        self.statusBar().showMessage(f"{done}: {label}")

    def new_job(self) -> bool:
        if not self.confirm_leave_job():
            return False
        self._end_edit()
        self._leave_batch_dialog()
        if self.calib_from_job:
            self.set_calibration(None)
        self.pipeline = Pipeline(NEW_JOB)
        self.pipeline_train_image, self.job_path, self.run_config, self.job_notes = None, None, RunConfig(), {}
        self.history.clear()
        self._saved_job = self._job().to_dict()
        self._job_changed("")
        self.statusBar().showMessage("Job mới: mở ảnh train, chọn tool và vẽ ROI ở bên phải, rồi bấm Thêm bước")
        return True

    def _insert_index(self, fixture: str | None = None) -> int:
        """Ngay sau bước đang chọn; không chọn gì thì cuối job. Có dùng Fixture thì ít nhất phải nằm dưới Fixture đó."""
        name, names = self.pipe_tree.current_step(), self.pipeline.names()
        at = names.index(name) + 1 if name in names else len(names)
        return max(at, names.index(fixture) + 1) if fixture in names else at

    def add_tool_dialog(self) -> bool:
        if self.pipeline is None and not self.new_job():
            return False
        tool = self._panel_tool()
        if tool is None:
            return False
        at, names = self._insert_index(), self.pipeline.names()
        fixtures = [s.name for s in self.pipeline.steps if isinstance(s, FixtureStep)]
        above = [f for f in fixtures if names.index(f) < at]

        def where(fixture):
            i = self._insert_index(fixture)
            return f"sau {names[i - 1]}" if i else "đầu job"
        # chọn sẵn Fixture gần nhất phía trên, không có thì cái đầu tiên phía dưới: quên chọn thì ROI không bám theo vật
        dlg = AddToolDialog(tool.name, job_edit.free_name(self.pipeline, tool.name.lower()),
                            fixtures, (above[-1:] or fixtures[:1] or [None])[0], where, self.view.roi is not None, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return False
        return self.add_tool_step(dlg.name.text(), dlg.fixture.currentData())

    def _panel_tool(self):
        """Tool đang cài ở bảng điều khiển, sẵn sàng đưa vào job. Chưa đủ thì nói thiếu gì, trả None."""
        spec, roi = self.spec(), self.view.roi
        why = ""
        if self.image is None:
            why = "Mở ảnh trước, vẽ ROI trên ảnh, rồi mới thêm tool"
        elif spec.trainable and self.template is None:
            why = "Tool này cần mẫu: vẽ ROI quanh vật mẫu, bấm \"Train mẫu từ ROI\""
        elif roi is None and spec.tool_cls.ROI_REQUIRED:
            why = f"{spec.name} cần ROI: vẽ ROI trên ảnh trước"
        elif roi is not None and roi.kind not in spec.roi_kinds:
            why = f"{spec.name} không nhận ROI loại {ROI_LABELS[roi.kind]}"
        if why:
            QMessageBox.warning(self, "Chưa thêm được tool", why)
            self._refused(why)
            return None
        return self._build_tool()

    def add_tool_step(self, name: str, fixture: str | None = None) -> bool:
        """Đưa Tool + ROI ở bảng điều khiển vào job, sau bước đang chọn."""
        if self.pipeline is None and not self.new_job():
            return False
        tool = self._panel_tool()
        if tool is None:
            return False
        index = self._insert_index(fixture)

        def change():
            self._first_image_is_train()
            roi = self.view.roi.to_roi() if self.view.roi is not None else None
            job_edit.insert_step(self.pipeline, ToolStep(name.strip(), tool, self._roi_on_train(tool, roi, fixture), fixture), index)
        if not self._edit(f"thêm {name.strip()}", change, name.strip(), box=True):
            return False
        if self.view.roi is not None:                # ROI đã nằm trong job; để lại thì hai ROI chồng lên nhau
            text = self.statusBar().currentMessage()
            self.view.set_roi(None)
            self._draw_pipeline()
            self._pipeline_row_selected()
            self.statusBar().showMessage(text)
        return True

    def _first_image_is_train(self):
        """Job mới: ảnh đầu tiên vẽ ROI là ảnh train. Bước đổi ảnh chưa đo gì nên không tính là bước đầu tiên."""
        if self.pipeline_train_image is None and self.path is not None and not any(
                not isinstance(s, ToolStep) or not s.tool.changes_image for s in self.pipeline.steps):
            self.pipeline_train_image = Path(self.path)

    def add_convert_dialog(self, direction: str = TO_GRAY) -> bool:
        if self.pipeline is None and not self.new_job():
            return False
        if self._edit_in_the_way():
            return False
        dlg = ConvertDialog(self.image, self.path, self, ImageConvertTool(direction=direction))
        return dlg.exec() == QDialog.DialogCode.Accepted and self.add_convert_step(**dlg.form.values())

    def add_convert_step(self, **params) -> bool:
        """Đặt ở ĐẦU job: mọi tool phía dưới nhận ảnh đã đổi. Cần chỗ khác thì kéo xuống sau."""
        if self.pipeline is None and not self.new_job():
            return False
        name = job_edit.free_name(self.pipeline, "doi_anh")

        def change():
            job_edit.insert_step(self.pipeline, ToolStep(name, ImageConvertTool(**params)), 0)
            self._first_image_is_train()
            return "Mọi tool phía dưới nhận ảnh đã đổi"
        return self._edit(f"thêm {name}", change, name, box=True)

    def edit_convert_dialog(self, name: str) -> bool:
        if self._edit_in_the_way():
            return False
        step = self.pipeline.step(name)
        if self.image is not None and (self.result_image is not self.image or self.pipeline_result is None):
            self.run_pipeline()
        st = self.pipeline_result.steps.get(name) if self.pipeline_result is not None else None
        dlg = ConvertDialog(st.image if st is not None else self.image, self.path, self, step)
        if dlg.exec() != QDialog.DialogCode.Accepted or not dlg.changes():
            return False
        return self.set_convert(name, **dlg.changes())

    def set_convert(self, name: str, **params) -> bool:
        def change():
            tool = copy.copy(self.pipeline.step(name).tool)
            tool.set_params(**params)
            again = job_edit.replace_tool(self.pipeline, name, tool, None)
            return f"Train lại {', '.join(again)} vì ảnh để đo đã khác" if again else ""
        return self._edit(f"sửa {name}", change, name, box=True)

    def _roi_on_train(self, tool, roi, fixture: str | None):
        """ROI vẽ trên ảnh đang mở → ROI trên ảnh train. Job luôn lưu ROI theo ảnh train, lúc chạy mới dời bằng T; vẽ trên ảnh khác mà
        lưu nguyên tọa độ thì ROI bị dời hai lần."""
        if roi is None or fixture is None or self.pipeline_train_image is None or self._is_current(self.pipeline_train_image):
            return roi
        st = self.pipeline.run(self.image, partial=True, from_raw=is_raw(self.path)).steps[fixture]
        train = self.pipeline_train_image.name
        if not st.success:
            raise ValueError(f"Trên ảnh này {fixture} không đặt được ({st.result.message}), nên không biết ROI nằm đâu trên vật. "
                             f"Mở ảnh train {train} rồi vẽ ROI ở đó")
        moved = roi.transformed(st.transform.inverse())
        if not tool.accepts(type(moved)):
            raise ValueError(f"{tool.name} không nhận ROI xoay, mà vật trên ảnh này đã xoay so với ảnh train. "
                             f"Mở ảnh train {train} rồi vẽ ROI ở đó")
        return moved

    def add_fixture_step(self, n_sources: int) -> bool:
        if self.pipeline is None and not self.new_job():
            return False
        name = job_edit.free_name(self.pipeline, "fx")
        return self._edit(f"thêm {name}", lambda: self._insert(job_edit.new_fixture(name, n_sources)), name)

    def add_gauge_step(self, mode: str) -> bool:
        if self.pipeline is None and not self.new_job():
            return False
        name = job_edit.free_name(self.pipeline, "g")
        return self._edit(f"thêm {name}", lambda: self._insert(job_edit.new_gauge(name, GAUGE.tool_cls(mode=mode))), name)

    def add_geometry_step(self, tool_name: str, mode: str = "") -> bool:
        if self.pipeline is None and not self.new_job():
            return False
        tool = GEOMETRY[tool_name].tool_cls(**({"mode": mode} if mode else {}))
        name = job_edit.free_name(self.pipeline, {"CreateLine": "duong", "CreateCircle": "vong"}.get(tool_name, "giao"))
        return self._edit(f"thêm {name}", lambda: self._insert(job_edit.new_geometry(self.pipeline, name, tool)), name)

    def edit_geometry_dialog(self, name: str) -> bool:
        if self._edit_in_the_way():
            return False
        dlg = GeometryDialog(self.pipeline.step(name), self)
        if dlg.exec() != QDialog.DialogCode.Accepted or not dlg.changes():
            return False
        return self.set_geometry(name, **dlg.changes())

    def set_geometry(self, name: str, **params) -> bool:
        def change():
            again = job_edit.set_geometry(self.pipeline, name, **params)
            return f"Train lại {', '.join(again)} vì lấy vị trí từ bước này" if again else ""
        return self._edit(f"sửa {name}", change, name, box=True)

    def add_script_step(self) -> bool:
        if self.pipeline is None and not self.new_job():
            return False
        name = job_edit.free_name(self.pipeline, "script")
        return self._edit(f"thêm {name}", lambda: self._insert(job_edit.new_script(name)), name)

    def _insert(self, step) -> str:
        # Gauge chỉ đọc kết quả, đặt cuối job thì nối được với mọi bước. Bước dựng hình cũng vậy, nhưng Gauge phải đọc được nó: đặt ngay sau bước
        # tool / Fixture cuối cùng, không theo dòng đang chọn (dòng đó thường chính là một bước nguồn nằm ở trên).
        index = self._insert_index()
        if isinstance(step, (GaugeStep, ScriptStep)):
            index = None
        elif isinstance(step, GeometryStep):
            index = max((i + 1 for i, s in enumerate(self.pipeline.steps) if isinstance(s, (ToolStep, FixtureStep))), default=0)
        job_edit.insert_step(self.pipeline, step, index)
        if isinstance(step, ScriptStep):
            return "Kéo các số cần dùng thả vào tên bước này, rồi bấm đúp để viết code"
        if isinstance(step, GeometryStep) and not step.tool.source_terminals(None):
            return "Bấm đúp để gõ số" + (", và kéo Phép dời T của một Fixture vào \"Dời theo\"" if step.fixture == UNWIRED else "")
        return "Kéo dây vào các dòng \"chưa nối\"" + (", rồi bấm đúp để đặt dung sai" if isinstance(step, GaugeStep) else "")

    def remove_step(self, name: str) -> bool:
        if not name:
            self.statusBar().showMessage("Chọn một bước trên cây trước")
            return False

        def change():
            lost = job_edit.remove_step(self.pipeline, name)
            return f"Mất dây: {', '.join(lost)}, sẽ báo LỖI tới khi nối lại" if lost else ""
        names = self.pipeline.names()
        i = names.index(name)
        return self._edit(f"xóa {name}", change, (names[i + 1:] + names[:i][::-1] + [""])[0])

    def rename_step_dialog(self, name: str):
        new, ok = QInputDialog.getText(self, "Đổi tên bước", "Tên mới (cũng là tên cột trong CSV):", text=name)
        if ok:
            self.rename_step(name, new)

    def rename_step(self, name: str, new: str) -> bool:
        if new.strip() == name:
            return True
        return self._edit(f"đổi tên {name} thành {new.strip()}", lambda: job_edit.rename_step(self.pipeline, name, new), new.strip(),
                          box=True)

    def move_step(self, name: str, index: int) -> bool:
        return self._edit(f"đổi chỗ {name}", lambda: job_edit.move_step(self.pipeline, name, index), name)

    def connect_wire(self, src: str, src_out: str, dst: str, dst_in: str) -> bool:
        return self._edit(f"nối {src} → {dst}", lambda: job_edit.connect(self.pipeline, src, src_out, dst, dst_in), dst)

    def disconnect_wire(self, dst: str, dst_in: str) -> bool:
        return self._edit(f"bỏ dây vào {dst}", lambda: job_edit.disconnect(self.pipeline, dst, dst_in))

    # --- số đo vào tham số, [Outputs] (buổi 22) ---

    def link_param_dialog(self, src: str, src_out: str, dst: str, param: str) -> bool:
        """Từ cây: thả một số vào một tool (src có sẵn), hoặc bấm đúp / chuột phải ở phía nhận (src rỗng)."""
        if self._edit_in_the_way():
            return False
        dlg = ParamLinkDialog(self.pipeline, self.pipeline_result, dst, param, (src, src_out) if src else None, self)
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.link is None:
            return False
        if dlg.link in self.pipeline.step(dst).links:
            return True
        return self.link_param(dst, dlg.link)

    def link_param(self, dst: str, link: ParamLink) -> bool:
        return self._edit(f"nối {link.source} ▸ {link.output} vào {dst}", lambda: job_edit.link_param(self.pipeline, dst, link), dst, box=True)

    def add_output(self, src: str, src_out: str) -> bool:
        return self._edit(f"đưa {src} ▸ {src_out} vào [Outputs]",
                          lambda: f"Tên cột: {job_edit.add_output(self.pipeline, src, src_out)}")

    def rename_output_dialog(self, name: str):
        new, ok = QInputDialog.getText(self, "Đổi tên cột", "Tên mới (tên cột trong ket_qua.csv):", text=name)
        if ok:
            self.rename_output(name, new)

    def rename_output(self, name: str, new: str) -> bool:
        if new.strip() == name:
            return True
        return self._edit(f"đổi tên cột {name} thành {new.strip()}", lambda: job_edit.rename_output(self.pipeline, name, new), box=True)

    def move_output(self, name: str, by: int) -> bool:
        return self._edit(f"đổi chỗ cột {name}", lambda: job_edit.move_output(self.pipeline, name, by))

    # --- code trong job (buổi 23) ---

    def add_script_input(self, src: str, src_out: str, dst: str) -> bool:
        return self._edit(f"đưa {src} ▸ {src_out} vào {dst}",
                          lambda: f"Trong code: ctx.inp[\"{job_edit.add_script_input(self.pipeline, src, src_out, dst)}\"]", dst)

    def rename_script_input_dialog(self, name: str, old: str):
        new, ok = QInputDialog.getText(self, "Đổi tên đầu vào", "Tên mới (tên trong code được sửa theo):", text=old)
        if ok:
            self.rename_script_input(name, old, new)

    def rename_script_input(self, name: str, old: str, new: str) -> bool:
        if new.strip() == old:
            return True
        ok = self._edit(f"đổi tên đầu vào {old} thành {new.strip()}", lambda: job_edit.rename_script_input(self.pipeline, name, old, new), name, box=True)
        if ok and self.pipeline.code_allowed:
            code_trust.remember(c.text for c in self.pipeline.codes().values())
        return ok

    def _may_run_code(self, pipe: Pipeline, path: Path) -> bool:
        """Job vừa đọc từ file: code trong đó có được chạy không. Không có ai ngồi trước màn hình để hỏi thì không chạy."""
        codes = pipe.codes()
        if not codes or app_paths.is_sample_job(path) or code_trust.trusted(c.text for c in codes.values()):
            return True
        return self.ask_unsaved and self._ask_run_code(codes, path.name)

    def _ask_run_code(self, codes: dict[str, Script], where: str) -> bool:
        if AllowCodeDialog(codes, where, self).exec() != QDialog.DialogCode.Accepted:
            return False
        code_trust.remember(c.text for c in codes.values())
        return True

    def allow_code(self) -> bool:
        """Menu: đổi ý sau khi đã mở job mà không cho chạy code."""
        p = self.pipeline
        if p is None or p.code_allowed:
            self.statusBar().showMessage("Chưa mở job nào" if p is None else "Code trong job này đang được phép chạy" if p.codes() else "Job này không có code")
            return p is not None
        if self._edit_in_the_way() or not self._ask_run_code(p.codes(), self.job_path.name if self.job_path else p.name):
            return False
        p.code_allowed = True
        self._update_job_label()
        self.run_pipeline()
        return True

    def _trust_own_code(self, name: str, script: Script | None):
        """Code vừa gõ ở bước `name` là của người dùng nên được chạy. Nhưng job còn code lạ ở bước khác thì vẫn phải hỏi về những đoạn đó."""
        others = {n: c for n, c in self.pipeline.codes().items() if n != name}
        if not self.pipeline.code_allowed and (code_trust.trusted(c.text for c in others.values()) or self._ask_run_code(others, self.pipeline.name)):
            self.pipeline.code_allowed = True
        if script is not None:
            code_trust.remember([script.text])

    def _show_code_of(self, step: ToolStep | ScriptStep):
        """Đưa code của bước lên tab Code."""
        if isinstance(step, ScriptStep):
            script, entry, what = step.script, RUN, "Script. Chạy một lần trên mỗi ảnh, dùng các số kéo vào bước này."
        else:
            script, entry, what = step.code, AFTER_RUN, f"{step.tool.name}. Chạy ngay sau khi tool đo xong. Số đo gốc không đổi được, code chỉ thêm số mới."
        self.code_panel.show_code(f"{step.name}: {what}", entry, script, [], self._try_code)
        self._update_code_names()

    def _update_code_names(self):
        """Danh sách "Code đọc được" theo ảnh đang mở."""
        step = self.editing.step
        st = self.pipeline_result.steps.get(step.name) if self.pipeline_result is not None else None
        if isinstance(step, ScriptStep):
            steps = self.pipeline_result.steps if self.pipeline_result is not None else {}
            names = []
            for k in step.inputs:
                try:
                    value = f"{script_inputs(ScriptStep(step.name, None, (k,)), steps)[k.name]:.6g}"
                except (ValueError, KeyError):
                    value = "không có"
                names.append((f'ctx.inp["{k.name}"]', value))
        else:
            r = self.last_result or (st.result if st is not None else None)
            values = {k: v for k, v in r.values.items() if k not in r.code_units} if r is not None else {}
            names = readable(values)
            if r is not None and r.pose is not None:
                names += [(f"ctx.pose.{n}", f"{getattr(r.pose, n):.6g}") for n in ("tx", "ty", "angle_deg")]
        self.code_panel.set_names(names)

    def _try_code(self, script: Script) -> ScriptRun:
        """Nút "Chạy thử": code đang gõ, trên ảnh đang mở, với tham số và ROI đang có trên bảng. Không đụng vào job."""
        step = self.editing.step
        if isinstance(step, ScriptStep):
            if self.pipeline_result is None:
                raise ValueError("Chưa chạy job trên ảnh nào")
            return run_step_script(script, script_inputs(step, self.pipeline_result.steps))
        r = self.last_result or self.run_tool()
        if r is None or not r.success:
            raise ValueError(f"{step.name} chưa đo được trên ảnh này nên không có số cho code dùng" + (f": {r.message}" if r is not None else ""))
        return run_tool_script(script, r)

    # --- sửa tool đã nằm trong job (buổi 22) ---

    def activate_step(self, name: str):
        """Bấm đúp một bước: Gauge mở dung sai, tool lên bảng điều khiển để sửa."""
        step = self.pipeline.step(name)
        if isinstance(step, GeometryStep):
            self.edit_geometry_dialog(name)
        elif isinstance(step, ToolStep) and step.tool.changes_image:
            self.edit_convert_dialog(name)
        elif isinstance(step, (ToolStep, ScriptStep)):
            self.begin_step_edit(name)
        elif isinstance(step, GaugeStep):
            self.edit_gauge_dialog()

    def begin_step_edit(self, name: str, code: bool = False) -> bool:
        """code=True: mở thẳng tab Code."""
        if self.editing is not None and self.editing.step.name == name:
            self.panel_tabs.setCurrentIndex(1 if code or self.editing.is_script else 0)
            return True
        if self._edit_in_the_way():
            return False
        step = self.pipeline.step(name)
        why = ""
        if isinstance(step, GeometryStep):
            return self.edit_geometry_dialog(name)
        if isinstance(step, ToolStep) and step.tool.changes_image:
            return self.edit_convert_dialog(name)
        if isinstance(step, ScriptStep):
            return self._begin_script_edit(step)
        if self.image is None:
            why = "mở ảnh trước, vì ROI phải chỉnh trên ảnh"
        elif step.tool.name not in TOOLS:
            why = f"viewer chưa có bảng tham số cho {step.tool.name}"
        elif step.roi is not None:
            try:
                re_.RoiShape.from_roi(step.roi)
            except TypeError as exc:
                why = str(exc)
        if why:
            self._refused(why)
            return False
        if self.result_image is not self.image or self.pipeline_result is None:
            self.run_pipeline()                      # cần biết vật đang nằm đâu trên đúng ảnh này
        self.editing = e = StepEdit(step, step.roi)
        self._loading = True
        try:
            self._show_tool(step.tool)
            e.template = self.template if self.spec().trainable else None
            e.font = self.font if self.spec().teachable else None
            self._place_edit()
            e.form = self.form.values()
        finally:
            self._loading = False
        self._show_edit_image()
        self._show_code_of(step)
        e.code = self.code_panel.text()
        self.panel_tabs.setCurrentIndex(1 if code else 0)
        self.tool_combo.setEnabled(False)            # đổi loại tool là bước khác: xóa bước này rồi thêm bước mới
        self.edit_box.setTitle(f"Đang sửa bước {name}")
        self.edit_box.show()
        self._run_edit()
        self.statusBar().showMessage(f"Sửa {name} ở bảng bên phải rồi bấm Áp dụng vào job. Job chưa đổi gì")
        return True

    def _begin_script_edit(self, step: ScriptStep) -> bool:
        if self.image is not None and (self.result_image is not self.image or self.pipeline_result is None):
            self.run_pipeline()
        self.editing = StepEdit(step, None)
        self._show_code_of(step)
        self.editing.code = self.code_panel.text()
        self.panel_tabs.setTabEnabled(0, False)      # bước Script không có tham số, không có ROI
        self.panel_tabs.setCurrentIndex(1)
        self.edit_box.setTitle(f"Đang sửa bước {step.name}")
        self.edit_note.setText("Job chỉ đổi khi bấm Áp dụng.")
        self.edit_box.show()
        self.code_panel.edit.setFocus()
        self.statusBar().showMessage(f"Viết code cho {step.name} rồi bấm Áp dụng vào job. Job chưa đổi gì")
        return True

    def _place_edit(self):
        """Đặt ROI của lần sửa lên ảnh đang mở và điền các tham số nhận qua dây. Không đặt được thì để trống và nói vì sao."""
        e = self.editing
        e.T, e.why = self._train_to_here(e.step)
        shape = None
        if e.roi_train is not None and not e.why:
            roi = e.roi_train if e.T is None else e.roi_train.transformed(e.T)
            if e.step.tool.accepts(type(roi)):
                shape = re_.RoiShape.from_roi(roi)
            else:
                e.why = f"{e.step.tool.name} không nhận ROI xoay, mà vật trên ảnh này đã xoay so với ảnh train"
        if shape is not None:
            self.roi_editor.set_kind(shape.kind)
        self.view.set_roi(shape)
        e.shape = self.view.roi
        st = self.pipeline_result.steps.get(e.step.name) if self.pipeline_result is not None else None
        for k in e.step.links:
            w, got = self.form.widgets[k.param], st.received.get(k.param) if st is not None else None
            if got is not None:
                self.form.set_value(k.param, got.value)
            if e.form is not None:
                e.form[k.param] = self.form.values()[k.param]
            w.setEnabled(False)
            w.setToolTip(f"Nhận qua dây: {k.formula()}. Muốn tự đặt thì bỏ dây trên cây trước")
        where = "Trên ảnh này chưa đặt được ROI: " + e.why if e.why else \
            "ROI hiện theo vị trí vật trên ảnh này; khi áp dụng sẽ đổi về ảnh train." if e.T is not None else ""
        wired = [e.step.tool.param(k.param).label for k in e.step.links]
        self.edit_note.setText("\n".join(t for t in ("Job chỉ đổi khi bấm Áp dụng.", where, f"Nhận qua dây, không sửa ở đây: {', '.join(wired)}" if wired else "")
                                         if t))

    def _show_edit_image(self):
        """Chỉnh một tool thì nhìn đúng ảnh mà tool đó nhận trong job (có thể là ảnh trước bước ImageConvert)."""
        st = self.pipeline_result.steps.get(self.editing.step.name) if self.pipeline_result is not None else None
        if st is not None and st.image is not None:
            self._show(st.image)

    def _train_to_here(self, step: ToolStep) -> tuple[Transform2D | None, str]:
        """(phép dời ROI của bước này từ ảnh train sang ảnh đang mở, vì sao không biết được)."""
        train = self.pipeline_train_image
        if step.roi is None or step.fixture is None or train is None or self._is_current(train):
            return None, ""
        if step.fixture == UNWIRED:
            return None, f"bước này chưa nối Fixture. Mở ảnh train {train.name} để sửa"
        st = self.pipeline_result.steps.get(step.fixture) if self.pipeline_result is not None else None
        if st is None or not st.success:
            return None, f"{step.fixture} không đặt được. Mở ảnh train {train.name} để sửa"
        return st.transform, ""

    def _run_edit(self):
        if self.editing.why:
            self._draw_pipeline()
        elif self.auto_run.isChecked():
            self.run_tool()

    def _hold_edit_roi(self):
        """Ghi ROI đang vẽ về tọa độ ảnh train."""
        e = self.editing
        if e.is_script or e.why or self.view.roi == e.shape:
            return
        roi = self.view.roi.to_roi() if self.view.roi is not None else None
        e.roi_train = roi if roi is None or e.T is None else roi.transformed(e.T.inverse())
        e.moved, e.shape = True, self.view.roi

    def _carry_edit_to_new_image(self):
        """Đổi ảnh giữa lúc đang sửa: chạy job để biết vật nằm đâu, rồi đặt ROI đang sửa theo vật. Nhờ vậy chỉnh một tham số trên nhiều ảnh được."""
        self.run_pipeline()
        if self.editing.is_script:
            self._update_code_names()
            return
        self._loading = True
        try:
            self._show_edit_image()
            self._place_edit()
        finally:
            self._loading = False
        self._run_edit()

    def _edit_dirty(self) -> bool:
        e = self.editing
        return e is not None and (self.code_panel.text() != e.code or self._tool_dirty())

    def _tool_dirty(self) -> bool:
        e = self.editing
        return not e.is_script and (e.moved or self.view.roi != e.shape or self.form.values() != e.form
                                  or (e.template is not None and self.template is not e.template)
                                  or (e.font is not None and self.font is not e.font))

    def _edit_in_the_way(self) -> bool:
        """Có bước đang sửa dở thì không đụng vào job theo đường khác, nếu không phần sửa dở mất mà không ai hay. Chưa đổi gì thì tự đóng."""
        if self._edit_dirty():
            self._refused(f"đang sửa dở {self.editing.step.name}: bấm Áp dụng vào job hoặc Thôi trước")
            return True
        self._end_edit()
        return False

    def apply_step_edit(self) -> bool:
        e = self.editing
        if e is None:
            return False
        if not self._edit_dirty():
            self.cancel_step_edit()
            self.statusBar().showMessage("Không có gì thay đổi")
            return True
        name = e.step.name
        code_changed, tool_changed = self.code_panel.text() != e.code, self._tool_dirty()
        try:
            script = self.code_panel.script()
        except ScriptError as exc:
            self.panel_tabs.setCurrentIndex(1)
            self.code_panel.show_error(exc)
            self._refused(str(exc))
            return False
        if tool_changed and e.why and self.view.roi is not None:
            QMessageBox.warning(self, "Chưa áp dụng được", f"ROI vẽ trên ảnh này không quy về ảnh train được: {e.why}")
            return False
        tool = self._edited_tool() if tool_changed else None
        if tool_changed and tool is None:
            return False

        def change():
            again = job_edit.replace_tool(self.pipeline, name, tool, e.roi_train) if tool_changed else []
            if code_changed:
                before = set(self.pipeline.untrained())
                job_edit.set_code(self.pipeline, name, script)
                again += [n for n in self.pipeline.untrained() if n not in before]
            return f"Train lại {', '.join(again)} vì lấy vị trí từ bước này" if again else ""
        if code_changed:
            self._trust_own_code(name, script)
        self.editing = None                          # để _edit không tự chặn chính nó
        if not self._edit(f"sửa {name}", change, name, box=True):
            self.editing = e
            return False
        text = self.statusBar().currentMessage()
        self._close_edit_panel()
        self._pipeline_row_selected()
        self.statusBar().showMessage(text)
        return True

    def _edited_tool(self):
        """Tool với những tham số người dùng vừa đổi trên bảng. Sai thì báo, trả None."""
        e = self.editing
        self._hold_edit_roi()
        wired = {k.param for k in e.step.links}
        # chỉ lấy ô người dùng đổi: ô số làm tròn theo số lẻ hiển thị, lấy hết thì tham số không ai đụng tới cũng bị làm tròn
        changed = {k: v for k, v in self.form.values().items() if v != e.form[k] and k not in wired}
        try:
            return self.spec().create({**e.step.tool.get_params(), **changed}, template=self.template, font=self.font)
        except (ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Tham số không hợp lệ", str(exc))
            return None

    def cancel_step_edit(self):
        if self.editing is not None:
            name = self.editing.step.name
            self._end_edit()
            self._pipeline_row_selected()
            self.statusBar().showMessage(f"Đã thôi sửa {name}, job giữ nguyên")

    def _end_edit(self):
        if self.editing is not None:
            self.editing = None
            self._close_edit_panel()

    def _close_edit_panel(self):
        self.edit_box.hide()
        self.code_panel.clear()
        self.panel_tabs.setTabEnabled(0, True)
        self.panel_tabs.setCurrentIndex(0)
        self.tool_combo.setEnabled(True)
        for p in self.form.params:
            self.form.widgets[p.name].setEnabled(True)
            self.form.widgets[p.name].setToolTip(p.tooltip)
        self._loading = True
        try:
            self.view.set_roi(None)                  # ROI đã nằm trong job; để lại thì hai ROI chồng lên nhau
        finally:
            self._loading = False
        self._draw_pipeline()

    def _train_new_fixtures(self) -> str:
        """Fixture vừa thêm hoặc vừa đổi nguồn thì chưa có tư thế train. Tự đo trên ẢNH TRAIN của job (không phải ảnh đang mở),
        Fixture khác giữ nguyên. Trả về câu báo nếu còn Fixture chưa train được."""
        p, wired = self.pipeline, {n for n, _ in self.pipeline.unwired()}
        todo = [n for n in p.untrained() if n not in wired]
        if not todo:
            return ""
        train, names = self.pipeline_train_image, ", ".join(todo)
        if train is None:
            if any(isinstance(s, FixtureStep) and s.fixture.trained for s in p.steps) or self.image is None:
                return f"{names} chưa train: mở ảnh train rồi bấm Train lại"
            image, self.pipeline_train_image = self.image, Path(self.path) if self.path else None
        elif self._is_current(train):
            image = self.image
        else:
            try:
                image = load_gray(train)
            except (OSError, ValueError, TypeError):
                return f"{names} chưa train: không mở được ảnh train {train}"
        bad = {n: why for n, why in p.train_missing(image, is_raw(self.pipeline_train_image)).items() if n in todo}
        return "; ".join(f"{n} chưa train được: {why}" for n, why in bad.items())

    def _draw_pipeline(self):
        if self.pipeline_result is not None:
            res = self.pipeline_result
            if self.result_image is self.image:       # tắt "Tự chạy" thì kết quả có thể là của ảnh trước
                self._show(self.image if res.image is None else res.image)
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
        code = [f"{n} = {r.values[n]:.6g} {unit}".rstrip() for n, unit in r.code_units.items()]
        text = "   ·   ".join(t for t in (spec.summary(r) if spec else "", *code) if t)
        if r.message:
            text = f"{text} · {r.message}" if text else r.message
        return text

    def _fill_pipeline_table(self, res: PipelineResult | None):
        steps = self.pipeline.steps if self.pipeline else []
        self.pipe_table.setRowCount(len(steps))
        for i, step in enumerate(steps):
            st = res.steps.get(step.name) if res else None
            if isinstance(step, ScriptStep):
                tool = "Script ← " + ", ".join(f"{k.name} = {k.source or 'chưa nối'} ▸ {k.output}" for k in step.inputs)
            elif isinstance(step, GaugeStep):
                src = f"{step.sources[0]}.{step.field}" if step.field else ", ".join(s or "chưa nối" for s in step.sources)
                tool = f"Gauge {step.tool.mode} ← {src}"
            elif isinstance(step, GeometryStep):
                tool = " ← ".join(t for t in (step.tool.name, ", ".join(s or "chưa nối" for s in step.sources)) if t)
            else:
                tool = "Fixture ← " + ", ".join(s or "chưa nối" for s in step.sources) if hasattr(step, "sources") else step.tool.name
            if hasattr(step, "fixture") and isinstance(step.fixture, str):
                tool += f"  [{step.fixture or 'chưa nối'}]"
            for k in getattr(step, "links", ()):
                tool += f"  {k.param} ← {k.formula() if k.source else 'chưa nối'}"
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
                if val:
                    item.setToolTip(str(val))
                self.pipe_table.setItem(i, j, item)
        self.pipe_table.fit()
        self.pipe_tree.show_job(self.pipeline, res)

    def _tree_step_selected(self, name: str):
        """Bảng giữ dòng đang chọn (nút "Dung sai…" đọc từ đó); cây chỉ chuyển lời. "" = Ảnh vào / Hiệu chuẩn, không phải một bước."""
        if name:
            self.pipe_table.selectRow(self.pipeline.names().index(name))
        else:
            self.pipe_table.clearSelection()
            self.view.set_focus_step("")

    def _pipeline_row_selected(self):
        """Hiện chi tiết bước được chọn ở khung Kết quả bên phải (dùng lại bảng của từng Tool)."""
        rows = {i.row() for i in self.pipe_table.selectedItems()}
        if not rows:
            return
        name = self.pipe_table.item(min(rows), 0).text()
        self.pipe_tree.select_step(name)
        if self.pipeline_result is None:
            return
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
        elif st.kind == "script" and r.success:
            cols = ["đầu ra của code", "giá trị"]
            rows_ = [[n, f"{r.values[n]:.6g} {unit}".rstrip()] for n, unit in r.code_units.items()]
            rows_ += [] if r.passed is None else [["kết luận", "ĐẠT" if r.passed else "KHÔNG ĐẠT"]]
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
        self.plot.set_data(r.values if r.success and st.kind != "script" else None)

    # ------------------------------------------------------------------ thanh trạng thái

    def _show_cursor(self, x: float, y: float):
        if self.image is None:
            return
        h, w = self.image.shape
        col, row = round(x), round(y)          # pixel chứa điểm: tâm pixel là số nguyên
        val = f"{self.view.image[row, col]}" if 0 <= col < w and 0 <= row < h else "—"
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
    w = MainWindow(ask_unsaved=True)
    w.show()
    if len(argv) > 1:
        w.open_path(argv[1])                       # ảnh, hoặc file job (kèm ảnh ghi trong file)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
