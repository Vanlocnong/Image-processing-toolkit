"""Hộp thoại hiệu chuẩn pixel → mm từ ảnh tấm mẫu đang mở (buổi 18). Mọi phép tính nằm ở calibration/, ở đây chỉ nhập và hiển thị.

Luôn tính CẢ HAI mô hình và đặt cạnh nhau: chênh lệch giữa chúng cho thấy camera nghiêng nhiều hay ít.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHeaderView, QLabel,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from ..calibration.pixel_to_mm import HOMOGRAPHY, SCALE, Calibration, CalibrationError, calibrate
from ..calibration.target import A4_TARGET, TargetDetection, detect_target, warnings

MODEL_LABELS = {HOMOGRAPHY: "Homography: bù được camera nghiêng", SCALE: "Một tỷ lệ chung: camera phải vuông góc"}


class CalibrationDialog(QDialog):
    def __init__(self, image: np.ndarray, source: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Hiệu chuẩn pixel → mm từ ảnh đang mở")
        self.resize(640, 430)
        self.image, self.source = image, source
        self.detection: TargetDetection | None = None
        self.candidates: dict[str, Calibration] = {}
        lay = QVBoxLayout(self)
        intro = QLabel("Ảnh đang mở phải là ảnh chụp tấm mẫu chấm tròn (docs/tam_mau_a4.pdf).\nBước chấm: ĐO TRÊN TẤM ĐÃ IN rồi "
                       "chia đều, vì máy in có thể co giãn. Đo từ mép trái chấm đầu tới mép trái chấm cuối.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        form = QFormLayout()
        self.pitch = []
        for label, name in (("Bước chấm ngang (mm)", "pitch_x"), ("Bước chấm dọc (mm)", "pitch_y")):
            s = QDoubleSpinBox()
            s.setDecimals(4)
            s.setRange(0.01, 1000)
            s.setSingleStep(0.01)
            s.setValue(A4_TARGET.pitch)
            s.setObjectName(name)
            s.valueChanged.connect(self._stale)
            form.addRow(label, s)
            self.pitch.append(s)
        self.model = QComboBox()
        for m, label in MODEL_LABELS.items():
            self.model.addItem(label, m)
        form.addRow("Mô hình dùng để đo", self.model)
        lay.addLayout(form)
        self.compute_btn = QPushButton("Tìm chấm và tính")
        self.compute_btn.setStyleSheet("font-weight: bold; padding: 6px")
        self.compute_btn.clicked.connect(self.compute)
        lay.addWidget(self.compute_btn)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Mô hình", "mm / px", "Sai số RMS (mm)", "Lớn nhất (mm)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.table, 1)
        self.status = QLabel("Bấm \"Tìm chấm và tính\".")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Dùng hiệu chuẩn này")
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Hủy")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self._stale()

    @property
    def calibration(self) -> Calibration | None:
        return self.candidates.get(self.model.currentData())

    def _stale(self, *_):
        """Đổi bước chấm thì kết quả cũ không còn đúng: xóa đi, bắt tính lại."""
        self.candidates, self.detection = {}, None
        self.table.setRowCount(0)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self._say("Bấm \"Tìm chấm và tính\".")

    def _say(self, text: str, error: bool = False):
        self.status.setStyleSheet("color: #e05050" if error else "")
        self.status.setText(text)

    def compute(self) -> bool:
        self._stale()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            det = detect_target(self.image, A4_TARGET, tuple(s.value() for s in self.pitch))
            size = (self.image.shape[1], self.image.shape[0])
            self.candidates = {m: calibrate(det.px, det.mm, m, size, self.source) for m in MODEL_LABELS}
        except (CalibrationError, np.linalg.LinAlgError) as exc:
            self.candidates = {}
            self._say(f"Không hiệu chuẩn được: {exc}", True)
            return False
        finally:
            QApplication.restoreOverrideCursor()
        self.detection = det
        self.table.setRowCount(len(self.candidates))
        for i, (m, c) in enumerate(self.candidates.items()):
            lo, hi = c.scale_range()
            cells = (MODEL_LABELS[m].split(":")[0], f"{lo:.4f}" if hi - lo < 5e-5 else f"{lo:.4f} … {hi:.4f}",
                     f"{c.rms_mm:.4f}", f"{c.max_mm:.4f}")
            for j, v in enumerate(cells):
                self.table.setItem(i, j, QTableWidgetItem(v))
        notes = warnings(self.candidates[HOMOGRAPHY], det)
        self._say("\n".join([f"Dùng {len(det.px)}/{det.n_expected} chấm."] + [f"CHÚ Ý: {n}" for n in notes]))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(True)
        return True
