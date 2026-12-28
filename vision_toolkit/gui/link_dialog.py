"""Hộp thoại "tham số này nhận số đo kia" (buổi 22): chọn số đo, hệ số, giới hạn; dòng cuối tính thử ngay trên ảnh đang mở.

Chỉ hỏi và tính thử bằng đúng ParamLink mà Pipeline sẽ dùng (core/links.py). Việc nối do viewer gọi job_edit.link_param.
"""
from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QVBoxLayout

from ..core.job_edit import param_error
from ..core.links import ParamLink, fmt, linkable_params, number_at, suggest_link
from ..core.pipeline import Pipeline, PipelineResult
from ..core.terminals import NUMBER, job_graph

OK_COLOR, BAD_COLOR = "#2E9E4F", "#C0392B"


class ParamLinkDialog(QDialog):
    def __init__(self, pipeline: Pipeline, result: PipelineResult | None, dst: str, param: str = "", source: tuple[str, str] | None = None,
                 parent=None):
        """param / source rỗng: người dùng chọn. Tham số đang có dây và không đưa source mới: mở ra để sửa dây đó."""
        super().__init__(parent)
        self.setWindowTitle(f"Số đo chạy vào tham số của {dst}")
        self.pipeline, self.result, self.dst = pipeline, result, dst
        self.tool = pipeline.step(dst).tool
        self.link: ParamLink | None = None
        self._filling = False

        self.param = QComboBox()
        for p in linkable_params(self.tool):
            self.param.addItem(p.label or p.name, p.name)
        if param:
            self.param.setCurrentIndex(self.param.findData(param))
        self.source = QComboBox()
        for node in job_graph(pipeline).nodes:
            for t in node.outputs:
                if t.type == NUMBER and not param_error(pipeline, node.key, t.name, dst):
                    self.source.addItem(f"{node.title} ▸ {t.text}", (node.key, t.name))
        old = self._old_link()
        first = source or ((old.source, old.output) if old else None)
        if first is not None:
            self._pick_source(first)
        self.gain, self.offset = self._spin(4, 0.01), self._spin(3, 1)
        self.low, self.high = self._spin(3, 1), self._spin(3, 1)

        form = QFormLayout()
        form.addRow("Tham số", self.param)
        form.addRow("Lấy từ số đo", self.source)
        form.addRow("Nhân với", self.gain)
        form.addRow("Cộng thêm", self.offset)
        form.addRow("Giới hạn dưới", self.low)
        form.addRow("Giới hạn trên", self.high)
        why = QLabel("Nhân: dùng khi đèn mạnh yếu, vì nền và vật cùng sáng lên theo một tỷ lệ.\n"
                     "Cộng: dùng khi cả ảnh bị cộng thêm một lượng cố định.\n"
                     "Giá trị ra ngoài giới hạn thì bước này báo LỖI. Giới hạn điền sẵn chỉ là ±30 %, hãy sửa theo dải đèn thật.")
        why.setStyleSheet("color: gray")
        why.setWordWrap(True)
        self.preview = QLabel()
        self.preview.setWordWrap(True)
        self.preview.setMinimumHeight(self.fontMetrics().height() * 3)      # cho sẵn chỗ: chữ dài ra không làm hộp thoại nhảy cỡ
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(why)
        lay.addWidget(self.preview)
        lay.addWidget(self.buttons)
        self.setMinimumWidth(460)

        keep = old if old is not None and first == (old.source, old.output) else None
        self._fill(keep or self._suggest())
        self.param.currentIndexChanged.connect(self._param_changed)
        self.source.currentIndexChanged.connect(lambda _: self._fill(self._suggest()))
        for s in (self.gain, self.offset, self.low, self.high):
            s.valueChanged.connect(self._update)

    def _spin(self, decimals: int, step: float) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setDecimals(decimals)
        s.setRange(-1e8, 1e8)
        s.setSingleStep(step)
        return s

    def _pick_source(self, source: tuple[str, str]):
        i = next((i for i in range(self.source.count()) if tuple(self.source.itemData(i)) == source), -1)
        if i >= 0:
            self.source.setCurrentIndex(i)

    def _old_link(self) -> ParamLink | None:
        return next((k for k in self.pipeline.step(self.dst).links if k.param == self.param.currentData()), None)

    def _param_changed(self):
        old = self._old_link()
        if old is not None and old.source:           # tham số này đang có dây: hiện dây đó để sửa, đừng đè bằng đề nghị mới
            self.source.blockSignals(True)
            self._pick_source((old.source, old.output))
            self.source.blockSignals(False)
            self._fill(old)
        else:
            self._fill(self._suggest())

    def measured(self) -> float | None:
        """Số đo nguồn trên ảnh đang mở, None nếu chưa chạy hoặc không đo được."""
        src = self.source.currentData()
        st = self.result.steps.get(src[0]) if self.result is not None and src else None
        if st is None or not st.success:
            return None
        try:
            return number_at(st.result, src[1])
        except ValueError:
            return None

    def _suggest(self) -> ParamLink | None:
        if self.source.currentData() is None or self.param.currentData() is None:
            return None
        name = self.param.currentData()
        return suggest_link(self.tool.param(name), getattr(self.tool, name), *self.source.currentData(), self.measured())

    def _fill(self, link: ParamLink | None):
        if link is not None:
            self._filling = True
            for s, v in ((self.gain, link.gain), (self.offset, link.offset), (self.low, link.low), (self.high, link.high)):
                s.setValue(v)
            self._filling = False
        self._update()

    def _update(self):
        if self._filling:
            return
        self.link, text, color = None, "", BAD_COLOR
        if self.source.currentData() is None:
            text = f"Chưa có bước nào phía trên {self.dst} cho ra một số"
        elif self.param.currentData() is None:
            text = f"{self.dst} không có tham số nào nhận được số đo"
        else:
            try:
                link = ParamLink(self.param.currentData(), *self.source.currentData(), self.low.value(), self.high.value(),
                                 self.gain.value(), self.offset.value())
                link.check(self.tool)
                self.link = link
            except ValueError as exc:
                text = str(exc)
        if self.link is not None:
            x = self.measured()
            if x is None:
                text, color = "Ảnh đang mở không có số đo này nên chưa tính thử được", ""
            else:
                v = self.link.apply(x, self.tool.param(self.link.param))
                ok = self.link.inside(v)
                text = f"Trên ảnh này: đo được {fmt(x)}, {self.param.currentText()} = {fmt(v)}" + ("" if ok else ", NGOÀI giới hạn: bước sẽ báo LỖI")
                color = OK_COLOR if ok else BAD_COLOR
        self.preview.setText(text)
        self.preview.setStyleSheet(f"font-weight: bold; color: {color}" if color else "font-weight: bold")
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(self.link is not None)
