"""Tab Code của bảng điều khiển (buổi 23): ô soạn code, danh sách thứ code đọc được, nút kiểm tra và chạy thử.

Panel không biết gì về Pipeline: viewer đưa code + danh sách vào (`show_code`) và đưa hàm chạy thử (`trial`). Kiểm tra và chạy code là việc của
core/script.py, nên kết quả chạy thử luôn giống lúc chạy thật.
"""
from __future__ import annotations

import re
from collections.abc import Callable

from PySide6.QtCore import QEvent, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QKeySequence, QPainter, QSyntaxHighlighter, QTextCharFormat, QTextCursor, QTextFormat
from PySide6.QtWidgets import (QDialog, QGroupBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout,
                               QWidget)

from ..core.script import AFTER_RUN, TEMPLATES, Script, ScriptError, ScriptRun, is_blank

BACK, TEXT, DIM, BAD_LINE = "#1E2430", "#E6EAF2", "#7C869A", "#5A2A2E"
OK_COLOR, BAD_COLOR = "#2E9E4F", "#C0392B"
HINT = "Bấm đúp một tool hoặc một bước Script trên cây để viết code cho bước đó."


class _Colors(QSyntaxHighlighter):
    WORDS = ("and as break continue def elif else except False finally for from if import in is lambda None not or pass raise return True try while "
             "with").split()
    RULES = ((rf"\b(?:{'|'.join(WORDS)})\b", "#8AB4FF"), (r"\bctx\b", "#E0A8FF"), (r"\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b", "#FFC777"))
    # chuỗi và ghi chú tìm cùng một lượt từ trái sang: dấu # nằm trong chuỗi không phải ghi chú, và ngược lại
    QUOTED = re.compile(r'"""|\'\'\'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|#.*')

    def highlightBlock(self, text: str):
        for rule, color in self.RULES:
            for m in re.finditer(rule, text):
                self._paint(m.start(), m.end(), color)
        pos, open_ = 0, {1: '"""', 2: "'''"}.get(self.previousBlockState())
        while True:
            if open_ is not None:                       # đang ở trong chuỗi nhiều dòng
                end = text.find(open_, pos)
                stop = len(text) if end < 0 else end + 3
                self._paint(pos, stop, "#9ADBA5")
                if end < 0:
                    self.setCurrentBlockState(1 if open_ == '"""' else 2)
                    return
                pos, open_ = stop, None
            m = self.QUOTED.search(text, pos)
            if m is None:
                self.setCurrentBlockState(0)
                return
            if m[0] in ('"""', "'''"):
                self._paint(m.start(), m.end(), "#9ADBA5")
                pos, open_ = m.end(), m[0]
                continue
            self._paint(m.start(), m.end(), "#8C96A8" if m[0].startswith("#") else "#9ADBA5")
            pos = m.end()

    def _paint(self, a: int, b: int, color: str):
        f = QTextCharFormat()
        f.setForeground(QColor(color))
        self.setFormat(a, b - a, f)


class _Gutter(QWidget):
    def __init__(self, edit: "CodeEdit"):
        super().__init__(edit)
        self.edit = edit

    def sizeHint(self):
        return QSize(self.edit.gutter_width(), 0)

    def paintEvent(self, e):
        self.edit.paint_gutter(e)


class CodeEdit(QPlainTextEdit):
    """Ô soạn code: số dòng, thụt lề bằng 4 dấu cách, Enter giữ mức thụt, tô nền dòng lỗi."""

    def __init__(self):
        super().__init__()
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSizeF(max(10.0, font.pointSizeF()))
        self.setFont(font)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setStyleSheet(f"QPlainTextEdit {{ background: {BACK}; color: {TEXT}; selection-background-color: #3B5B92; }}"
                           f"QPlainTextEdit:disabled {{ color: {DIM}; }}")
        self.colors = _Colors(self.document())
        self.gutter = _Gutter(self)
        self.blockCountChanged.connect(lambda _: self.setViewportMargins(self.gutter_width(), 0, 0, 0))
        self.updateRequest.connect(self._scrolled)
        self.setViewportMargins(self.gutter_width(), 0, 0, 0)

    def gutter_width(self) -> int:
        return self.fontMetrics().horizontalAdvance("9") * max(2, len(str(self.blockCount()))) + 14

    def _scrolled(self, rect: QRect, dy: int):
        self.gutter.scroll(0, dy) if dy else self.gutter.update(0, rect.y(), self.gutter.width(), rect.height())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        r = self.contentsRect()
        self.gutter.setGeometry(r.x(), r.y(), self.gutter_width(), r.height())

    def paint_gutter(self, e):
        p = QPainter(self.gutter)
        p.fillRect(e.rect(), QColor("#171C26"))
        p.setPen(QColor(DIM))
        p.setFont(self.font())
        block = self.firstVisibleBlock()
        while block.isValid():
            r = self.blockBoundingGeometry(block).translated(self.contentOffset())
            if r.top() > e.rect().bottom():
                break
            if block.isVisible():
                p.drawText(0, int(r.top()), self.gutter.width() - 7, self.fontMetrics().height(), Qt.AlignmentFlag.AlignRight, str(block.blockNumber() + 1))
            block = block.next()
        p.end()

    def event(self, e):
        # Ctrl+Z / Ctrl+Y / PgUp / PgDn của cửa sổ là hoàn tác job và đổi ảnh. Đang gõ code thì các phím đó thuộc về ô này.
        if e.type() == QEvent.Type.ShortcutOverride and (e.matches(QKeySequence.StandardKey.Undo) or self._is_redo(e)
                                                         or e.key() in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown)):
            e.accept()
            return True
        return super().event(e)

    @staticmethod
    def _is_redo(e) -> bool:
        return e.matches(QKeySequence.StandardKey.Redo) or (e.key() == Qt.Key.Key_Y and e.modifiers() == Qt.KeyboardModifier.ControlModifier)

    def keyPressEvent(self, e):
        cur = self.textCursor()
        if self._is_redo(e):
            self.redo()
        elif e.key() == Qt.Key.Key_Tab and cur.hasSelection():
            self._indent(+1)
        elif e.key() == Qt.Key.Key_Backtab:
            self._indent(-1)
        elif e.key() == Qt.Key.Key_Tab:
            cur.insertText(" " * (4 - cur.positionInBlock() % 4))
        elif e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            before = cur.block().text()[:cur.positionInBlock()]
            deeper = 4 if before.split("#")[0].rstrip().endswith(":") else 0
            cur.insertText("\n" + " " * (len(before) - len(before.lstrip(" ")) + deeper))
            self.ensureCursorVisible()
        else:
            super().keyPressEvent(e)

    def _indent(self, way: int):
        cur = self.textCursor()
        doc, last = self.document(), self.document().findBlock(cur.selectionEnd()).blockNumber()
        first = doc.findBlock(cur.selectionStart()).blockNumber()
        cur.beginEditBlock()
        for i in range(first, last + 1):
            c = QTextCursor(doc.findBlockByNumber(i))
            if way > 0:
                c.insertText("    ")
                continue
            for _ in range(4):
                if c.block().text().startswith(" "):
                    c.deleteChar()
        cur.endEditBlock()

    def mark_line(self, line: int | None):
        marks = []
        block = self.document().findBlockByNumber(line - 1) if line else None
        if block is not None and block.isValid():
            m = QTextEdit.ExtraSelection()
            m.format.setBackground(QColor(BAD_LINE))
            m.format.setProperty(QTextFormat.Property.FullWidthSelection, True)
            m.cursor = QTextCursor(block)
            marks.append(m)
        self.setExtraSelections(marks)


class CodePanel(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.entry = AFTER_RUN
        self.trial: Callable[[Script], ScriptRun] | None = None      # chạy thử trên ảnh đang mở, viewer đưa vào
        lay = QVBoxLayout(self)
        self.title = QLabel(HINT)
        self.title.setWordWrap(True)
        lay.addWidget(self.title)
        box = QGroupBox("Code đọc được (bấm đúp để chèn)")
        bl = QVBoxLayout(box)
        self.names = QTableWidget(0, 2)
        self.names.setHorizontalHeaderLabels(["trong code", "trên ảnh này"])
        self.names.verticalHeader().setVisible(False)
        self.names.horizontalHeader().setStretchLastSection(True)
        self.names.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.names.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.names.cellDoubleClicked.connect(lambda row, _: self._insert(self.names.item(row, 0).text()))
        self.names.setMinimumHeight(110)
        bl.addWidget(self.names)
        lay.addWidget(box, 2)
        self.edit = CodeEdit()
        self.edit.setMinimumHeight(200)
        self.edit.textChanged.connect(self._typed)
        lay.addWidget(self.edit, 5)
        row = QHBoxLayout()
        self.check_btn = QPushButton("Kiểm tra code")
        self.check_btn.clicked.connect(self.check)
        self.try_btn = QPushButton("Chạy thử trên ảnh này")
        self.try_btn.clicked.connect(self.try_run)
        row.addWidget(self.check_btn)
        row.addWidget(self.try_btn)
        lay.addLayout(row)
        box = QGroupBox("Thông báo")
        bl = QVBoxLayout(box)
        self.message = QLabel("")
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.message.setMinimumHeight(self.fontMetrics().height() * 5)
        bl.addWidget(self.message)
        lay.addWidget(box, 1)
        self.clear()

    # --- vào / ra ---
    def clear(self):
        self.trial = None
        self._fill("", [])
        self.title.setText(HINT)
        self._enable(False)

    def show_code(self, title: str, entry: str, script: Script | None, names: list[tuple[str, str]], trial):
        self.entry, self.trial = entry, trial
        self._fill(script.text if script else TEMPLATES[entry], names)
        self.title.setText(title)
        self._enable(True)

    def _fill(self, text: str, names):
        self.edit.blockSignals(True)
        self.edit.setPlainText(text)                      # xóa luôn lịch sử hoàn tác của bước trước
        self.edit.blockSignals(False)
        self.edit.mark_line(None)
        self.set_names(names)
        self._say("")

    def set_names(self, names: list[tuple[str, str]]):
        """(viết trong code thế nào, giá trị trên ảnh đang mở)."""
        self.names.setRowCount(len(names))
        for i, row in enumerate(names):
            for j, text in enumerate(row):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.names.setItem(i, j, item)
        self.names.resizeColumnToContents(0)
        self.names.setColumnWidth(0, min(self.names.columnWidth(0) + 8, 260))

    def _enable(self, on: bool):
        for w in (self.edit, self.names, self.check_btn, self.try_btn):
            w.setEnabled(on)

    def text(self) -> str:
        """Code đang có trong ô, "" nếu chưa viết gì (còn nguyên mẫu)."""
        text = self.edit.toPlainText()
        return "" if is_blank(text, self.entry) else text

    def script(self) -> Script | None:
        """ScriptError nếu code sai. None = không có code."""
        text = self.text()
        return Script(text, self.entry) if text else None

    # --- nút ---
    def _insert(self, text: str):
        self.edit.textCursor().insertText(text)
        self.edit.setFocus()

    def _typed(self):
        self.edit.mark_line(None)
        self._say("")
        self.changed.emit()

    def _say(self, text: str, color: str = ""):
        self.message.setText(text)
        self.message.setStyleSheet(f"color: {color}" if color else "")

    def show_error(self, exc: Exception):
        self._say(str(exc), BAD_COLOR)
        self.edit.mark_line(getattr(exc, "line", None))

    def check(self) -> Script | None:
        """Chỉ đọc code, chưa chạy: cú pháp, tên hàm, tên đầu ra."""
        try:
            script = self.script()
        except ScriptError as exc:
            self.show_error(exc)
            return None
        self.edit.mark_line(None)
        if script is None:
            self._say("Chưa viết code nào.")
            return None
        out = [n + (f" ({u})" if u else "") for n, u in script.outputs] + ["passed"] * script.judges
        self._say("Đúng cú pháp. Đầu ra: " + ", ".join(out), OK_COLOR)
        return script

    def try_run(self) -> ScriptRun | None:
        """Chạy đúng một lần trên ảnh đang mở. Job không đổi."""
        script = self.check()
        if script is None or self.trial is None:
            return None
        try:
            got = self.trial(script)
        except ValueError as exc:
            self.show_error(exc)
            return None
        units = dict(script.outputs)
        lines = [f"{n} = {v:.6g} {units[n]}".rstrip() for n, v in got.values.items()]
        lines += [] if got.passed is None else ["Kết luận: " + ("ĐẠT" if got.passed else "KHÔNG ĐẠT")]
        self._say("\n".join(["Chạy được."] + lines + (["", "print:"] + got.printed if got.printed else [])), "" if got.passed is False else OK_COLOR)
        return got


def readable(values: dict, prefix: str = 'ctx.result', depth: int = 2) -> list[tuple[str, str]]:
    """Mọi thứ code đọc được trong kết quả của một tool, viết sẵn cách gọi: ('ctx.result["blobs"][0]["area"]', "31.2"). Danh sách thì chỉ liệt kê phần tử đầu.
    Số đơn lẻ đứng trước, vì đó là thứ hay dùng nhất."""
    out = []
    for k, v in sorted(values.items(), key=lambda kv: isinstance(kv[1], (dict, list, tuple)) or bool(getattr(kv[1], "ndim", 0))):
        name = f'{prefix}["{k}"]'
        if isinstance(v, dict) and depth:
            out += readable(v, name, depth - 1)
        elif isinstance(v, (list, tuple)) and v and isinstance(v[0], dict) and depth:
            out.append((name, f"danh sách {len(v)} mục"))
            out += readable(v[0], f"{name}[0]", depth - 1)
        elif hasattr(v, "shape") and getattr(v, "ndim", 0):
            out.append((name, f"mảng {'×'.join(map(str, v.shape))}"))
        elif isinstance(v, (list, tuple)):
            out.append((name, f"danh sách {len(v)} mục"))
        elif isinstance(v, float):
            out.append((name, f"{v:.6g}"))
        else:
            out.append((name, str(v)))
    return out


class AllowCodeDialog(QDialog):
    """Job đọc từ file có code chưa từng được cho phép trên máy này: hiện code ra rồi mới hỏi. Mặc định là KHÔNG chạy."""

    def __init__(self, codes: dict[str, Script], where: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Job này có code Python")
        lay = QVBoxLayout(self)
        text = QLabel(f"{where} có code ở {len(codes)} bước: {', '.join(codes)}.\n\nCode chạy với quyền của bạn trên máy này, nên đọc và ghi được file. "
                      "Chỉ cho chạy khi bạn tự viết hoặc tin người gửi. Không cho chạy thì job vẫn mở được, các bước có code báo LỖI.")
        text.setTextFormat(Qt.TextFormat.PlainText)
        text.setWordWrap(True)
        lay.addWidget(text)
        self.view = CodeEdit()
        self.view.setPlainText("\n\n".join(f"# ===== {n} =====\n{c.text.rstrip()}" for n, c in codes.items()) + "\n")
        self.view.setReadOnly(True)
        lay.addWidget(self.view, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        self.allow_btn, self.deny_btn = QPushButton("Cho chạy code"), QPushButton("Không chạy code")
        self.allow_btn.setAutoDefault(False)
        self.allow_btn.clicked.connect(self.accept)
        self.deny_btn.setDefault(True)
        self.deny_btn.clicked.connect(self.reject)
        row.addWidget(self.allow_btn)
        row.addWidget(self.deny_btn)
        lay.addLayout(row)
        self.resize(720, 520)
        self.deny_btn.setFocus()
