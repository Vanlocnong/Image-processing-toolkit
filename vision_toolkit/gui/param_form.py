"""Form tham số tự dựng từ Tool.PARAMS, dùng chung cho bảng điều khiển của viewer và cửa sổ Image Convert (tách khỏi viewer.py ở buổi 26)."""
from __future__ import annotations

from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QLineEdit, QSpinBox, QWidget

from ..core.params import Param


class ParamForm(QWidget):
    """Form tự dựng từ danh sách Param: không viết tay ô nhập cho từng Tool."""

    def __init__(self, params: list[Param], on_change, parent=None, labels: dict | None = None):
        """labels: chữ hiện thay cho giá trị của ô chọn."""
        super().__init__(parent)
        self.params = params
        self.widgets = {}
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        for p in params:
            if p.kind == "choice":
                w = QComboBox()
                for c in p.choices:
                    w.addItem((labels or {}).get(c, str(c)), str(c))
                w.setCurrentIndex(w.findData(str(p.default)))
                w.currentTextChanged.connect(on_change)
            elif p.kind == "bool":
                w = QCheckBox()
                w.setChecked(bool(p.default))
                w.toggled.connect(on_change)
            elif p.kind == "text":
                w = QLineEdit(p.default)
                w.setPlaceholderText("Không kiểm tra")
                w.textChanged.connect(on_change)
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
                out[p.name] = w.currentData()
                continue
            if p.kind == "bool":
                out[p.name] = w.isChecked()
                continue
            if p.kind == "text":
                out[p.name] = w.text()
                continue
            v = w.value()
            out[p.name] = None if p.optional and v == p.minimum else v
        return out

    def set_value(self, name: str, value):
        p = next(q for q in self.params if q.name == name)
        w = self.widgets[name]
        if p.kind == "choice":
            w.setCurrentIndex(w.findData(str(value)))
        elif p.kind == "bool":
            w.setChecked(bool(value))
        elif p.kind == "text":
            w.setText(value)
        else:
            w.setValue(p.minimum if value is None else value)
