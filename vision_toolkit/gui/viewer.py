"""Viewer tối giản: mở ảnh, vẽ ROI bằng chuột, chọn Tool, bấm Run, xem overlay + kết quả.

Chạy:
    python -m vision_toolkit.gui.viewer [đường_dẫn_ảnh]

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
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHeaderView, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..core.tool import Graphic, ToolResult
from ..io.image_source import load_gray
from ..io.tool_file import load_tool, save_tool
from ..tools.pattern_match import train_template
from . import roi_edit as re_
from .image_view import ImageView
from .qt_image import gray_to_qimage
from .profile_plot import ProfilePlot
from ..core.params import Param
from .tool_registry import TOOLS, ToolSpec

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "samples" / "images"
JOBS_DIR = Path(__file__).resolve().parents[1] / "jobs"
TOOL_FILTER = "Tool + ROI (*.json);;Tất cả (*)"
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

        self.view = ImageView()
        self.setCentralWidget(self.view)
        self.setAcceptDrops(True)
        self._build_panel()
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
        pdock = QDockWidget("Đồ thị: profile (Caliper) / histogram + ngưỡng (Histogram, Blob)", self)
        pdock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        pdock.setWidget(self.plot)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, pdock)
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)

    def _build_actions(self):
        m = self.menuBar().addMenu("&File")
        self._action(m, "Mở ảnh…", QKeySequence.StandardKey.Open, self.open_dialog)
        if SAMPLES_DIR.is_dir():
            sm = m.addMenu("Ảnh mẫu")
            for f in sorted(SAMPLES_DIR.glob("*.png")):
                sm.addAction(f.name, lambda f=f: self.open_image(f))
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

        r = self.menuBar().addMenu("&Run")
        self._action(r, "Chạy Tool", "F5", self.run_tool)
        self._action(r, "Chạy Tool ", "Ctrl+R", self.run_tool)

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
        if self.view.roi is not None and self.auto_run.isChecked():
            self.run_tool()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            self.open_image(urls[0].toLocalFile())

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

    def save_tool_dialog(self):
        JOBS_DIR.mkdir(exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Lưu Tool + ROI", str(JOBS_DIR / f"{self.spec().name}.json"),
                                              TOOL_FILTER)
        if path:
            self.save_tool_file(path)

    def load_tool_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Mở Tool + ROI", str(JOBS_DIR), TOOL_FILTER)
        if path:
            self.load_tool_file(path)

    def save_tool_file(self, path) -> bool:
        if self.spec().trainable and self.template is None:
            self._show_error("Chưa có mẫu để lưu: Train mẫu trước")
            return False
        tool = self._build_tool()
        if tool is None:
            return False
        roi = self.view.roi.to_roi() if self.view.roi is not None else None
        save_tool(path, tool, roi, str(self.path) if self.path else None)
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
            img = info.get("image")
            if self.image is None and img and Path(img).is_file():
                self.open_image(img)
            if shape is not None:
                self.roi_editor.set_kind(shape.kind)
                self.view.set_roi(shape)
        finally:
            self._loading = False
        self.statusBar().showMessage(f"Đã mở {tool.name} từ {path}")
        self._maybe_run()
        return True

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

    # ------------------------------------------------------------------ thanh trạng thái

    def _show_cursor(self, x: float, y: float):
        if self.image is None:
            return
        h, w = self.image.shape
        col, row = round(x), round(y)          # pixel chứa điểm: tâm pixel là số nguyên
        val = f"{self.image[row, col]}" if 0 <= col < w and 0 <= row < h else "—"
        self.statusBar().showMessage(
            f"x = {x:8.2f}   y = {y:8.2f}   pixel ({col}, {row}) = {val}   ·   zoom {self.view.zoom() * 100:.0f} %")


def main(argv=None):
    argv = sys.argv if argv is None else argv
    app = QApplication.instance() or QApplication(argv)
    app.setStyle("Fusion")
    w = MainWindow()
    w.show()
    if len(argv) > 1:
        w.open_image(argv[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
