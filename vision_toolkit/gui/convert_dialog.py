"""Cửa sổ Image Convert (buổi 26): ảnh Bayer / RAW ↔ ảnh xám, xem trước khi lưu.

Một lớp dùng ở hai chỗ:
    menu File ▸ Chuyển đổi ảnh Bayer / RAW…   chọn ảnh, xem trước, lưu ra file hoặc đưa vào viewer
    bước ImageConvert trong job (step=…)       chỉ chỉnh tham số, OK thì viewer sửa job

Cửa sổ không tính gì: đổi ảnh là việc của ImageConvertTool, đọc / ghi RAW là việc của io/raw_file.py.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QVBoxLayout, QWidget)

from ..core.tool import ToolResult
from ..io.image_source import load_gray
from ..io.raw_file import MONO, RawConfig, config_places, find_config, is_raw, load_config, load_raw, save_gray_as_raw, to_gray
from ..tools.image_convert import TO_BAYER, TO_GRAY, ImageConvertTool, container_bits
from .param_form import ParamForm
from .qt_image import gray_to_qimage

LABELS = {TO_GRAY: "Bayer → xám", TO_BAYER: "xám → Bayer", "edge_aware": "theo cạnh (edge_aware)", "bilinear": "trung bình (bilinear)",
          "green": "chỉ kênh lục (green)", "neutral": "không nội suy, vật không màu (neutral)"}
PACKINGS = {"unpacked": "mỗi pixel 1 hoặc 2 byte (unpacked)", "mipi": "nén MIPI (10, 12, 14 bit)"}
OPEN_FILTER = "Ảnh và RAW (*.png *.bmp *.tif *.tiff *.jpg *.jpeg *.raw);;Tất cả (*)"
IMAGE_SAVE = "PNG (*.png);;TIFF (*.tif);;BMP, chỉ 8 bit (*.bmp)"
RAW_SAVE = "RAW + cấu hình .json (*.raw)"
CROP, ZOOM = 40, 8                       # ô phóng to: 40 × 40 pixel, 8 lần


class Preview(QLabel):
    """Cả ảnh thu nhỏ. Bấm vào đâu thì ô phóng to nhìn vào chỗ đó."""
    picked = Signal(float, float)        # tỷ lệ 0..1 theo bề rộng, bề cao ảnh

    def __init__(self):
        super().__init__()
        self.setFixedSize(CROP * ZOOM, 240)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background: #282828; color: #ddd")

    def mousePressEvent(self, e):
        pix = self.pixmap()
        if pix.isNull():
            return
        x = (e.position().x() - (self.width() - pix.width()) / 2) / pix.width()
        y = (e.position().y() - (self.height() - pix.height()) / 2) / pix.height()
        if 0 <= x <= 1 and 0 <= y <= 1:
            self.picked.emit(x, y)


def _shown(image: np.ndarray, top: float) -> np.ndarray:
    """Về 8 bit để nhìn, theo thang 0..top cố định: trước và sau so được với nhau, không bị kéo giãn mỗi bên một kiểu."""
    return np.clip(image * (255.0 / top), 0, 255).astype(np.uint8)


class ConvertDialog(QDialog):
    open_requested = Signal(object, object)       # (ảnh, đường dẫn hoặc None): đưa kết quả vào viewer

    def __init__(self, image: np.ndarray | None, path: Path | None = None, parent=None, step=None):
        """step: ToolStep đang sửa trong job, hoặc một ImageConvertTool sắp thêm vào job."""
        super().__init__(parent)
        self.step_mode = step is not None
        tool = getattr(step, "tool", step) or ImageConvertTool()
        self.setWindowTitle(f"ImageConvert: {step.name}" if hasattr(step, "links") else "ImageConvert: thêm vào job" if step else "Chuyển đổi ảnh Bayer / RAW")
        self.image, self.path = None, None
        self.raw: RawConfig | None = None         # cấu hình của file RAW đang mở
        self.result = None
        self.center = (0.5, 0.5)

        self.source = QLabel()
        self.source.setWordWrap(True)
        self.source.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.open_btn = QPushButton("Mở ảnh hoặc RAW…")
        self.open_btn.clicked.connect(self._browse)
        self.config_btn = QPushButton("Chọn file .json…")
        self.config_btn.clicked.connect(self._browse_config)

        self.form = ParamForm(list(ImageConvertTool.PARAMS), self._changed, labels=LABELS)
        for name, value in tool.get_params().items():
            self._fill(name, value)                       # cửa sổ chưa dựng xong: chưa được tính gì
        self._old = self.form.values()
        self._wired = {k.param: k for k in getattr(step, "links", ())}
        self.packing = QComboBox()
        for key, text in PACKINGS.items():
            self.packing.addItem(text, key)
        self.packing_label = QLabel("Cách ghi file RAW")
        box = QGroupBox("Tham số")
        bl = QVBoxLayout(box)
        bl.addWidget(self.form)
        row = QFormLayout()
        row.addRow(self.packing_label, self.packing)
        bl.addLayout(row)

        self.before, self.after = Preview(), Preview()
        self.zoom_before, self.zoom_after = QLabel(), QLabel()
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        self.titles = (QLabel("Trước"), QLabel("Sau"))
        for col, (title, whole, zoom) in enumerate(zip(self.titles, (self.before, self.after), (self.zoom_before, self.zoom_after))):
            title.setStyleSheet("font-weight: bold")
            whole.picked.connect(self._look_at)
            zoom.setFixedSize(CROP * ZOOM, CROP * ZOOM)
            zoom.setStyleSheet("background: #282828")
            grid.addWidget(title, 0, col)
            grid.addWidget(whole, 1, col)
            grid.addWidget(zoom, 2, col)
        hint = QLabel(f"Hàng dưới phóng to {ZOOM} lần. Bấm vào ảnh ở hàng trên để chọn chỗ xem.")
        hint.setStyleSheet("color: gray")
        grid.addWidget(hint, 3, 0, 1, 2)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(self.fontMetrics().height() * 6)
        self.note.setAlignment(Qt.AlignmentFlag.AlignTop)

        left = QVBoxLayout()
        src = QGroupBox("Ảnh nguồn")
        sl = QVBoxLayout(src)
        sl.addWidget(self.source)
        row = QHBoxLayout()
        row.addWidget(self.open_btn)
        row.addWidget(self.config_btn)
        sl.addLayout(row)
        left.addWidget(src)
        left.addWidget(box)
        left.addWidget(self.note, 1)
        if self.step_mode:
            self.open_btn.hide()
            self.config_btn.hide()
            self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            self.ok_btn = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
            self.buttons.accepted.connect(self.accept)
            self.buttons.rejected.connect(self.reject)
        else:
            self.buttons = QWidget()
            bl = QHBoxLayout(self.buttons)
            bl.setContentsMargins(0, 0, 0, 0)
            self.view_btn = QPushButton("Mở kết quả trong viewer")
            self.save_btn = QPushButton("Lưu thành ảnh…")
            self.raw_btn = QPushButton("Lưu thành RAW + .json…")
            close = QPushButton("Đóng")
            for b, slot in ((self.view_btn, self._to_viewer), (self.save_btn, self._save_dialog), (self.raw_btn, self._save_raw_dialog), (close, self.close)):
                b.setAutoDefault(False)
                b.clicked.connect(slot)
                bl.addWidget(b)
        for b in (self.open_btn, self.config_btn):
            b.setAutoDefault(False)
        top = QHBoxLayout()
        top.addLayout(left, 1)
        top.addLayout(grid)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.buttons)
        self.setMinimumWidth(1090)
        self.set_source(image, path)

    def _fill(self, name: str, value):
        """Điền một ô mà không chạy _changed: điền xong cả nhóm thì người gọi tính một lần."""
        w = self.form.widgets[name]
        w.blockSignals(True)
        self.form.set_value(name, value)
        w.blockSignals(False)

    # ------------------------------------------------------------------ nguồn

    def _browse(self):
        start = str(self.path.parent) if self.path else ""
        path, _ = QFileDialog.getOpenFileName(self, "Mở ảnh hoặc RAW", start, OPEN_FILTER)
        if path:
            self.open_file(path)

    def _browse_config(self):
        path, _ = QFileDialog.getOpenFileName(self, "Chọn cấu hình RAW", str(self.path.parent), "Cấu hình RAW (*.json);;Tất cả (*)")
        if path:
            self.open_file(self.path, path)

    def open_file(self, path, config=None) -> bool:
        """Mở ảnh hoặc RAW làm nguồn. config: file .json chọn tay; không có thì tìm cạnh file RAW."""
        path = Path(path)
        try:
            if not is_raw(path):
                self.set_source(load_gray(path), path)
                return True
            used = Path(config) if config else find_config(path)
            image, c = load_raw(path, load_config(used))
        except (OSError, ValueError, TypeError) as exc:
            self.image, self.path, self.raw = None, path, None
            self.config_btn.setEnabled(is_raw(path))
            places = f"\nTên được tìm tự động: {', '.join(p.name for p in config_places(path))}" if is_raw(path) else ""
            self.source.setText(f"{exc}{places if 'cấu hình đi kèm' not in str(exc) else ''}")
            self.source.setStyleSheet("color: #e05050")
            self._changed()
            return False
        self.set_source(image, path, c, used.name)
        return True

    def set_source(self, image, path=None, raw: RawConfig | None = None, config_name: str = ""):
        """raw khác None: điền sẵn mọi tham số theo cấu hình."""
        if image is not None and raw is None and is_raw(path) and not self.step_mode:
            self.open_file(path)                          # viewer đang giữ bản đã đổi sang xám: ở đây cần ảnh Bayer gốc
            return
        self.image, self.path, self.raw = image, Path(path) if path else None, raw
        self.config_btn.setEnabled(is_raw(path))
        self.source.setStyleSheet("")
        if image is None:
            self.source.setText("Chưa có ảnh. Mở một ảnh Bayer, ảnh xám hoặc file .raw.")
        else:
            h, w = image.shape
            text = f"<b>{self.path.name if self.path else 'ảnh đang mở'}</b><br>"
            if raw is None:
                text += f"{w}×{h}, {8 if image.dtype == np.uint8 else 16} bit"
            else:
                text += f"{raw.describe()}<br>Cấu hình: {config_name}"
                if raw.unused:
                    text += f"<br><span style='color:#B26A00'>Mục không hiểu, bỏ qua: {', '.join(raw.unused)}</span>"
                if raw.note:
                    text += f"<br><span style='color:#B26A00'>{raw.note}</span>"
            self.source.setText(text)
        if raw is not None:
            for name, value in raw.tool().get_params().items():
                self._fill(name, value)
            self.packing.setCurrentIndex(self.packing.findData(raw.packing))
        self._changed()

    # ------------------------------------------------------------------ tính + hiện

    def _mono(self) -> bool:
        return self.raw is not None and self.raw.pattern == MONO

    def _changed(self, *_):
        v = self.form.values()
        gray_out = v["direction"] == TO_GRAY
        for name, w in self.form.widgets.items():
            k = self._wired.get(name)
            unused = not gray_out and name in ("method", "gray_bits") or self._mono() and name in ("pattern", "method", "gain_r", "gain_b")
            w.setEnabled(k is None and not unused)
            if k is not None:
                w.setToolTip(f"Nhận qua dây: {k.formula()}. Muốn tự gõ thì bỏ dây trên cây trước")
        for w in (self.packing, self.packing_label):
            w.setVisible(not gray_out and not self.step_mode)
        self.titles[0].setText("Trước: ảnh Bayer" if gray_out else "Trước: ảnh xám")
        self.titles[1].setText("Sau: ảnh xám" if gray_out else "Sau: ảnh Bayer")
        self.result, why = None, ""
        try:
            tool = ImageConvertTool(**v)
            if self.image is not None:
                self.result = self._convert(tool)
                if not self.result.success:
                    self.result, why = None, self.result.message
        except (ValueError, TypeError) as exc:
            why = str(exc)
        self._show_note(gray_out, why)
        if self.step_mode:
            self.ok_btn.setEnabled(self.result is not None or self.image is None and not why)
        else:
            for b in (self.view_btn, self.save_btn):
                b.setEnabled(self.result is not None)
            self.raw_btn.setEnabled(self.result is not None and not gray_out)
            self.raw_btn.setToolTip("" if not gray_out else "Chỉ có khi đổi xám → Bayer")
        self._draw()

    def _convert(self, tool):
        if self.raw is not None and tool.direction == TO_BAYER:
            raise ValueError("nguồn là file RAW, đã là ảnh từ cảm biến. Mở một ảnh xám để đổi ngược")
        if not self._mono():
            return tool.run(self.image)
        c = replace(self.raw, bits=tool.bits or container_bits(self.image, None), black_level=tool.black_level, gray_bits=tool.gray_bits)
        return ToolResult(tool.name, image=to_gray(self.image, c))

    def _show_note(self, gray_out: bool, why: str):
        lines = []
        if why:
            lines.append(f"<span style='color:#e05050'>Không đổi được: {why}</span>")
        elif self.result is not None:
            v = self.result.values
            if "mean_r" in v:
                lines.append(f"Trung bình đỏ {v['mean_r']:.1f} · lục {v['mean_g']:.1f} · lam {v['mean_b']:.1f} · bão hòa {v['clipped_pct']:.2f} %")
            elif "clipped_pct" in v:
                lines.append(f"Bão hòa {v['clipped_pct']:.2f} %")
            if self.result.message:
                lines.append(f"<span style='color:#B26A00'>{self.result.message}</span>")
        if not gray_out:
            lines.append("Ảnh xám không còn thông tin màu, nên ảnh Bayer này là của một vật <b>không có màu</b>, không phải màu gốc.")
        if self._mono():
            lines.append("Cảm biến đen trắng: không có kiểu Bayer, chỉ trừ mức đen và đổi số bit.")
        self.note.setText("<br>".join(lines))

    def _look_at(self, x: float, y: float):
        self.center = (x, y)
        self._draw()

    def _draw(self):
        v = self.form.values()
        images = (self.image, self.result.image if self.result is not None else None)
        for i, (img, whole, zoom) in enumerate(zip(images, (self.before, self.after), (self.zoom_before, self.zoom_after))):
            if img is None:
                whole.setPixmap(QPixmap())
                zoom.setPixmap(QPixmap())
                continue
            is_bayer = (i == 0) == (v["direction"] == TO_GRAY)
            try:
                bits = container_bits(img, v["bits"] if is_bayer else None)
            except ValueError:
                bits = 8
            u8 = _shown(img, (1 << bits) - 1)
            h, w = u8.shape
            s = min(whole.width() / w, whole.height() / h)
            # INTER_AREA: thu nhỏ bằng trung bình, nếu không thì bàn cờ Bayer thành vân sọc giả
            small = cv2.resize(u8, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
            whole.setPixmap(QPixmap.fromImage(gray_to_qimage(small)))
            x0 = int(np.clip(self.center[0] * w - CROP / 2, 0, max(0, w - CROP)))
            y0 = int(np.clip(self.center[1] * h - CROP / 2, 0, max(0, h - CROP)))
            part = np.ascontiguousarray(u8[y0:y0 + CROP, x0:x0 + CROP])
            zoom.setPixmap(QPixmap.fromImage(gray_to_qimage(part.repeat(ZOOM, 0).repeat(ZOOM, 1))))

    # ------------------------------------------------------------------ kết quả

    def changes(self) -> dict:
        """Bước trong job: chỉ những tham số người dùng đổi."""
        return {k: v for k, v in self.form.values().items() if v != self._old[k] and k not in self._wired}

    def _to_viewer(self):
        self.open_requested.emit(self.result.image, None)

    def _suggest(self, suffix: str) -> str:
        gray_out = self.form.values()["direction"] == TO_GRAY
        stem = self.path.stem if self.path else "anh"
        name = f"{stem}_{'xam' if gray_out else self.form.values()['pattern'].lower()}{suffix}"
        return str(self.path.parent / name) if self.path else name

    def _save_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Lưu thành ảnh", self._suggest(".png"), IMAGE_SAVE)
        if path:
            self.save_image(path)

    def _save_raw_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Lưu thành RAW", self._suggest(".raw"), RAW_SAVE)
        if path:
            self.save_raw(path)

    def _saved(self, text: str) -> bool:
        self.note.setText(f"<span style='color:#2E9E4F'>{text}</span><br>{self.note.text()}")
        return True

    def _failed(self, exc) -> bool:
        QMessageBox.warning(self, "Không lưu được", str(exc))
        return False

    def save_image(self, path) -> bool:
        path, img = Path(path), self.result.image
        path = path if path.suffix else path.with_suffix(".png")
        try:
            if path.suffix.lower() not in (".png", ".tif", ".tiff", ".bmp"):
                raise ValueError("Chỉ lưu PNG, TIFF hoặc BMP. JPEG nén mất dữ liệu nên làm hỏng ảnh Bayer và số đo")
            if path.suffix.lower() == ".bmp" and img.dtype != np.uint8:
                raise ValueError("BMP chỉ chứa 8 bit, ảnh này 16 bit: chọn PNG hoặc TIFF")
            ok, buf = cv2.imencode(path.suffix, img)
            if not ok:
                raise ValueError(f"Không mã hóa được ảnh sang {path.suffix}")
            path.write_bytes(buf.tobytes())
        except (OSError, ValueError) as exc:
            return self._failed(exc)
        return self._saved(f"Đã lưu {path.name}")

    def save_raw(self, path) -> bool:
        path, v = Path(path), self.form.values()
        path = path if is_raw(path) else path.with_name(path.name + ".raw")
        try:
            h, w = self.image.shape
            c = RawConfig(w, h, container_bits(self.result.image, v["bits"]), v["pattern"], self.packing.currentData(),
                          black_level=v["black_level"], gain_r=v["gain_r"], gain_b=v["gain_b"])
            _, side = save_gray_as_raw(path, self.image, c)
        except (OSError, ValueError) as exc:
            return self._failed(exc)
        return self._saved(f"Đã lưu {path.name} và {side.name}")
