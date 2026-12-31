"""Hộp thoại sửa một bước dựng hình (buổi 25): chọn cách dựng, gõ số, xem cần nối những gì.

Chỉ hỏi. Việc đổi job do viewer gọi job_edit.set_geometry.
"""
from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QVBoxLayout

from ..core.pipeline import GeometryStep

# Tool → {cách dựng: chữ hiện trên menu "Thêm bước" và trong hộp thoại}. "" = tool chỉ có một cách dựng.
GEOMETRY_MODES = {
    "CreateLine": {"points": "Đường qua hai điểm", "point_line": "Đường qua một điểm, song song / vuông góc với đường khác",
                   "point_angle": "Đường qua một điểm, góc cố định trên ảnh", "numbers": "Đường gõ số x, y, góc"},
    "CreateCircle": {"center": "Vòng tròn từ tâm và bán kính", "points": "Vòng tròn qua ba điểm", "numbers": "Vòng tròn gõ số tâm và bán kính"},
    "IntersectLineLine": {"": "Giao điểm hai đường"},
}
NOTES = {
    ("CreateLine", "points"): "Hướng của đường đi từ điểm 1 tới điểm 2.",
    ("CreateLine", "point_line"): "Góc 0° = song song với đường được nối, 90° = vuông góc. Vật xoay thì đường xoay theo.",
    ("CreateLine", "point_angle"): "Góc tính theo phương ngang của ảnh: vật xoay thì đường này KHÔNG xoay theo.",
    ("CreateLine", "numbers"): "x, y, góc là số đọc trên ẢNH TRAIN. Nối \"Dời theo\" với một Fixture để đường đi theo vật.",
    ("CreateCircle", "center"): "Bán kính gõ ở đây, hoặc kéo một số đo thả vào tên bước này trên cây.",
    ("CreateCircle", "points"): "Chọn ba điểm trải đều quanh vòng tròn. Ba điểm dồn về một phía thì tâm sai nhiều, xem error_gain trên cây.",
    ("CreateCircle", "numbers"): "Tâm là số đọc trên ẢNH TRAIN. Nối \"Dời theo\" với một Fixture để vòng tròn đi theo vật.",
    ("IntersectLineLine", ""): "Hai đường kéo dài vô hạn, nên giao điểm có thể nằm ngoài vật hoặc ngoài ảnh.",
}


class GeometryDialog(QDialog):
    def __init__(self, step: GeometryStep, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Dựng hình: {step.name} ({step.tool.name})")
        self.tool = step.tool
        self._old = {}
        wired = {k.param: k for k in step.links}
        form = QFormLayout()
        self.mode = QComboBox()
        for key, text in GEOMETRY_MODES[self.tool.name].items():
            self.mode.addItem(text, key)
        if self.mode.count() > 1:
            self.mode.setCurrentIndex(self.mode.findData(self.tool.mode))
            form.addRow("Cách dựng", self.mode)
        self.spins: dict[str, QDoubleSpinBox] = {}
        for p in self.tool.PARAMS:
            if p.kind != "float":
                continue
            s = QDoubleSpinBox()
            s.setDecimals(p.decimals)
            s.setRange(p.minimum, p.maximum)
            s.setSingleStep(p.step)
            s.setValue(getattr(self.tool, p.name))
            s.setToolTip(p.tooltip)
            if p.name in wired:
                s.setToolTip(f"Nhận qua dây: {wired[p.name].formula()}. Muốn tự gõ thì bỏ dây trên cây trước")
            self.spins[p.name], self._old[p.name] = s, s.value()
            form.addRow(p.label, s)
        self._wired = set(wired)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(self.fontMetrics().height() * 5)      # đổi cách dựng thì chữ dài ngắn khác nhau, hộp thoại không nhảy cỡ
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.note)
        lay.addWidget(self.buttons)
        self.setMinimumWidth(480)
        self.mode.currentIndexChanged.connect(self._show_mode)
        self._show_mode()

    def _tool_now(self):
        mode = self.mode.currentData()
        return type(self.tool)(**({"mode": mode} if mode else {}))

    def _show_mode(self):
        """Ô không có tác dụng với cách dựng đang chọn thì mờ đi, không giấu: hộp thoại đứng yên, và thấy được tool có những số nào."""
        tool = self._tool_now()
        for name, s in self.spins.items():
            s.setEnabled(name in tool.used_params() and name not in self._wired)
        need = [t.text for t in tool.source_terminals(None)] + (["Dời theo (Fixture)"] if tool.placed else [])
        lines = [NOTES[self.tool.name, self.mode.currentData()], "Cần nối trên cây: " + ", ".join(need)]
        if self._wired:
            lines.append("Nhận qua dây, không gõ ở đây: " + ", ".join(self.tool.param(n).label for n in sorted(self._wired)))
        self.note.setText("\n".join(lines))

    def changes(self) -> dict:
        """Chỉ những gì người dùng đổi: ô số làm tròn theo số lẻ hiển thị, lấy hết thì số không ai đụng tới cũng bị làm tròn."""
        out = {n: s.value() for n, s in self.spins.items() if s.value() != self._old[n] and n not in self._wired}
        mode = self.mode.currentData()
        return {**({"mode": mode} if mode and mode != self.tool.mode else {}), **out}
