"""OcrTool — đọc MỘT dòng chữ in bằng bộ chữ do chính người dùng dạy, theo cách nghĩ của OCRMax trong VisionPro (buổi 24). Tự viết toàn bộ.

    ROI ──straight_patch──▶ dòng chữ nằm ngang
        ──ink_image───────▶ "mực": nét chữ sáng trên nền 0, đã bù sáng không đều
        ──segment─────────▶ ngưỡng → các mảng liền nhau → gộp mảng chồng nhau theo cột (dấu chấm chữ i) → tách chữ dính → từng ký tự
        ──normalize───────▶ mỗi ký tự về khung 32×32, tỷ lệ theo CHIỀU CAO DÒNG
        ──classify────────▶ NCC với mọi mẫu đã dạy: điểm cao nhất, và độ cách biệt với ký tự dễ nhầm nhất
        ──▶ chuỗi, từng ký tự với điểm và độ cách biệt, so với mẫu chuỗi

Vì sao dạy font thay vì dùng mạng nơ-ron hay Tesseract: chữ trên hàng công nghiệp chỉ có một font, một cỡ, cùng một máy in. Dạy đúng font đó thì mỗi
ký tự chỉ phải phân biệt với vài chục mẫu, và khi sai ta nhìn được vì sao (điểm bao nhiêu, nhầm với chữ nào). Đổi lại: đổi font là phải dạy lại, và
không đọc được chữ viết tay hay đoạn văn.

Vì sao tỷ lệ theo chiều cao DÒNG chứ không kéo từng ký tự cho đầy khung: kéo đầy khung thì "-", "_", "." và "1" đều thành một ô đặc như nhau. Giữ tỷ lệ
và vị trí trong dòng thì chúng khác nhau ngay trên ảnh, không cần luật riêng.

Hai ngưỡng, hai loại sai khác nhau:
    min_score    giống mẫu tới mức nào mới nhận          chặn vết bẩn, chữ chưa dạy, chữ in hỏng
    min_margin   nghiêng hẳn về chữ đó chưa              chặn nhầm 0/O, 8/B, 5/S: cả hai đều giống thì phải nói KHÔNG CHẮC
Ký tự nào không qua một trong hai thì ghi "?" và cả dòng KHÔNG ĐẠT. Đọc sai mà báo ĐẠT nguy hiểm hơn nhiều so với không đọc được.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..core.params import Param
from ..core.patch import straight_patch
from ..core.roi import ROI, RectROI, RotatedRectROI
from ..core.terminals import NUMBER, PASSED, POSE, TEXT, Terminal
from ..core.text_rule import HELP, compile_rule
from ..core.tool import Graphic, Tool, ToolResult, decode_image, draw_graphics, encode_image
from ..core.transform import Transform2D
from .blob import otsu_threshold

COLOR_OK, COLOR_NG = (60, 210, 100), (255, 70, 70)
UNREAD = "?"
SIZE, LINE_H, TOP = 32, 20, 6            # khung chuẩn 32×32; chiều cao dòng chiếm 20 px, bắt đầu từ hàng 6: chừa chỗ cho đuôi g, y và cho phép xê dịch
SHIFTS = (-1.0, -0.5, 0.0, 0.5, 1.0)     # so khớp thử xê dịch tới ±1 px: khung ký tự làm tròn theo pixel nên lệch nửa pixel là chuyện thường


@dataclass(frozen=True, eq=False)
class Glyph:
    """Một mẫu đã dạy: ký tự và ảnh chuẩn hóa của nó. Một ký tự có thể có nhiều mẫu."""
    char: str
    image: np.ndarray                    # SIZE×SIZE, uint8


@dataclass
class Segment:
    """Một ký tự đã tách, tọa độ ảnh con. y0, y1: riêng ký tự đó."""
    x0: int
    y0: int
    x1: int                              # không gồm x1, y1
    y1: int
    cut: bool = False                    # chạm mép ROI: có thể đã bị cắt mất một phần

    @property
    def height(self) -> int:
        return self.y1 - self.y0


# --- 1. mực --------------------------------------------------------------------------------------
def ink_image(gray: np.ndarray, polarity: str, flatten: bool = True) -> np.ndarray:
    """Ảnh float32, nét chữ dương, nền quanh 0.

    flatten: trừ đi nền ước lượng bằng phép ĐÓNG (giãn rồi co) với cửa sổ to hơn nét chữ. Nét mảnh bị lấp hết nên còn lại đúng nền, kể cả khi nền
    sáng dần từ trái sang phải. Một ngưỡng chung khi đó đúng cho cả dòng."""
    g = gray.astype(np.float32)
    g = g if polarity == "dark" else 255.0 - g
    if flatten:
        k = max(int(0.7 * min(gray.shape)) | 1, 9)
        smooth = cv2.GaussianBlur(g, (0, 0), 1.0)
        back = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        return back - g
    return float(np.median(g)) - g


# --- 2. tách ký tự -------------------------------------------------------------------------------
def segment(ink: np.ndarray, threshold: float, min_area: int = 6, join: int = 0, max_width: int | None = None) -> list[Segment]:
    """Mỗi ký tự một khung, từ trái sang phải."""
    binary = (ink > threshold).astype(np.uint8)
    if join > 0:                                       # chữ chấm (máy in phun): nối các chấm trước khi tìm mảng
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * join + 1, 2 * join + 1))
        pad = cv2.copyMakeBorder(binary, join, join, join, join, cv2.BORDER_CONSTANT, value=0)
        binary = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, k)[join:-join, join:-join]
    H, W = binary.shape
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes = [Segment(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, area in stats[1:] if area >= min_area]
    boxes.sort(key=lambda b: b.x0)
    out: list[Segment] = []
    for b in boxes:
        a = out[-1] if out else None
        if a is not None and min(a.x1, b.x1) - max(a.x0, b.x0) > 0.5 * min(a.x1 - a.x0, b.x1 - b.x0):
            out[-1] = Segment(min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1))
        else:
            out.append(b)
    if max_width is not None:
        out = [p for b in out for p in _split(ink, binary, b, max_width)]
    for b in out:
        b.cut = b.x0 == 0 or b.y0 == 0 or b.x1 == W or b.y1 == H
    return out


def _split(ink: np.ndarray, binary: np.ndarray, b: Segment, max_width: int) -> list[Segment]:
    """Chữ dính: cắt ở những cột ít mực nhất, gần chỗ chia đều."""
    w = b.x1 - b.x0
    n = math.ceil(w / max_width)
    if n < 2:
        return [b]
    columns = np.clip(ink[b.y0:b.y1, b.x0:b.x1], 0, None).sum(axis=0)
    step, cuts = w / n, [0]
    for i in range(1, n):
        lo, hi = int((i - 0.3) * step), int((i + 0.3) * step) + 1
        cuts.append(lo + int(np.argmin(columns[lo:hi])))
    cuts.append(w)
    out = []
    for x0, x1 in zip(cuts, cuts[1:]):
        rows = np.flatnonzero(binary[b.y0:b.y1, b.x0 + x0:b.x0 + x1].any(axis=1))
        if rows.size:
            out.append(Segment(b.x0 + x0, b.y0 + int(rows[0]), b.x0 + x1, b.y0 + int(rows[-1]) + 1))
    return out


def line_band(segments: list[Segment]) -> tuple[float, float]:
    """(mép trên, chiều cao) của dòng, lấy trung vị các ký tự cao: dấu "-" hay một hạt bụi không làm lệch được."""
    tallest = max(s.height for s in segments)
    tall = [s for s in segments if s.height >= 0.75 * tallest]
    top = float(np.median([s.y0 for s in tall]))
    return top, max(float(np.median([s.y1 for s in tall])) - top, 1.0)


# --- 3. chuẩn hóa + so khớp ----------------------------------------------------------------------
def normalize(ink: np.ndarray, s: Segment, top: float, height: float) -> np.ndarray:
    """Đưa một ký tự về khung chuẩn. Phóng cùng một tỷ lệ theo hai chiều nên giữ được dáng; vị trí cao thấp trong dòng cũng giữ nguyên."""
    piece = np.zeros((s.height + 2, s.x1 - s.x0 + 2), np.float32)       # chừa 1 px quanh khung, không lấy mực của ký tự bên cạnh
    piece[1:-1, 1:-1] = np.clip(ink[s.y0:s.y1, s.x0:s.x1], 0, None)
    k = LINE_H / height
    if k < 1:                                       # thu nhỏ: làm mờ trước, nếu không nét mảnh rơi vào giữa hai điểm lấy mẫu
        piece = cv2.GaussianBlur(cv2.copyMakeBorder(piece, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0), (0, 0), 0.45 / k)
        off = 3
    else:
        off = 1
    cx = (s.x0 + s.x1 - 1) / 2 - s.x0 + off
    M = np.array([[k, 0, (SIZE - 1) / 2 - k * cx], [0, k, TOP + k * (s.y0 - off - top + 0.5) - 0.5]], np.float32)
    out = cv2.warpAffine(piece, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out = cv2.GaussianBlur(out, (0, 0), 0.8)
    peak = float(out.max())
    return np.rint(out * (255 / peak)).astype(np.uint8) if peak > 0 else np.zeros((SIZE, SIZE), np.uint8)


def _unit(a: np.ndarray) -> np.ndarray:
    """Mỗi ảnh thành một vector trung bình 0, độ dài 1: tích vô hướng của hai vector chính là NCC (buổi 7)."""
    v = a.reshape(len(a), -1).astype(np.float32)
    v = v - v.mean(axis=1, keepdims=True)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)


def shifted_bank(font: tuple[Glyph, ...]) -> np.ndarray:
    """(số vị trí xê dịch × số mẫu × điểm ảnh): mọi mẫu ở mọi vị trí xê dịch trong SHIFTS, đã chuẩn hóa. Tính một lần cho mỗi bộ chữ."""
    images = [g.image.astype(np.float32) for g in font]
    move = [np.array([[1, 0, dx], [0, 1, dy]], np.float32) for dy in SHIFTS for dx in SHIFTS]
    return np.stack([_unit(np.stack([cv2.warpAffine(a, M, (SIZE, SIZE), flags=cv2.INTER_CUBIC) for a in images])) for M in move])


def match_scores(images: list[np.ndarray], bank: np.ndarray) -> np.ndarray:
    """(số ký tự × số mẫu): NCC lớn nhất trong các vị trí xê dịch."""
    a = _unit(np.stack(images))
    return np.max([a @ b.T for b in bank], axis=0)


def separation(gain: np.ndarray, same: np.ndarray) -> np.ndarray:
    """Độ cách biệt của mẫu A so với mẫu B khi nhìn ảnh x:   (x·A − x·B) / (1 − A·B)

    Chia cho 1 − A·B vì "8" và "B" vốn đã giống nhau 0.96: x có đúng y hệt "8" thì hai điểm cũng chỉ chênh được 0.04. Chia xong thì
        1 = giống hệt A,   0 = nằm đúng giữa A và B,   âm = giống B hơn
    với mọi cặp chữ, nên một ngưỡng dùng chung được cho cả cặp dễ (A / 7) lẫn cặp khó (8 / B)."""
    return gain / np.maximum(1.0 - same, 0.01)


def classify(images: list[np.ndarray], font: tuple[Glyph, ...], slots=None, bank: np.ndarray | None = None, same: np.ndarray | None = None) -> list[dict]:
    """slots[i]: các ký tự được phép ở vị trí i (từ mẫu chuỗi). Nhờ đó vị trí chỉ có số thì "O" không tranh với "0".
    bank, same: shifted_bank của bộ chữ và match_scores của bộ chữ với chính nó, tính sẵn cho nhanh.

    second  ký tự được phép khó phân biệt nhất với ký tự đã chọn, margin = độ cách biệt với nó
    outside ký tự KHÔNG được phép ở vị trí đó mà giống hơn hẳn ký tự đã chọn. Phải báo, không được ép: máy in in nhầm "B" vào chỗ của số
            thì đọc ra "8" là giấu lỗi."""
    bank = shifted_bank(font) if bank is None else bank
    same = match_scores([g.image for g in font], bank) if same is None else same
    scores = match_scores(images, bank)
    names, out = np.array([g.char for g in font]), []
    for i, row in enumerate(scores):
        allowed = np.array([slots is None or slots[i] is None or c in slots[i] for c in names])
        got = {"best": "", "score": 0.0, "second": "", "margin": 0.0, "outside": "", "outside_margin": 0.0}
        out.append(got)
        if not allowed.any():
            continue
        k = int(np.argmax(np.where(allowed, row, -2)))
        got |= {"best": str(names[k]), "score": float(max(row[k], 0.0)), "margin": 1.0}
        sep = separation(row[k] - row, same[k])
        rival = allowed & (names != names[k])
        if rival.any():
            j = int(np.argmin(np.where(rival, sep, np.inf)))
            got |= {"second": str(names[j]), "margin": float(min(sep[j], 1.0))}
        if not allowed.all():
            j = int(np.argmin(np.where(allowed, np.inf, sep)))
            got |= {"outside": str(names[j]), "outside_margin": float(-sep[j])}
    return out


def conflicts(font: tuple[Glyph, ...], limit: float = 0.95) -> list[tuple[str, str, float]]:
    """Các cặp ký tự KHÁC nhau mà mẫu gần như giống hệt: font này không phân biệt được, hoặc đã gõ nhầm lúc dạy."""
    if len(font) < 2:
        return []
    m, worst = match_scores([g.image for g in font], shifted_bank(font)), {}
    for i, a in enumerate(font):
        for j, b in enumerate(font[:i]):
            if a.char != b.char and m[i, j] >= limit:
                pair = tuple(sorted((a.char, b.char)))
                worst[pair] = max(worst.get(pair, 0.0), float(m[i, j]))
    return sorted(((*p, s) for p, s in worst.items()), key=lambda x: -x[2])


# --- Tool ----------------------------------------------------------------------------------------
class OcrTool(Tool):
    """Tham số `font` là bộ chữ đã dạy (tuple các Glyph), truyền riêng như template của PatternMatch. Font rỗng vẫn chạy: chỉ tách ký tự để chỉnh
    tham số trước khi dạy, và không bao giờ ĐẠT.

    values: text, count (số ký tự), n_unread, worst_score, worst_margin (ký tự kém nhất dòng), char_height, threshold,
    chars = [{id, char, best, score, second, margin, outside, outside_margin, x, y, width, height, corners, why}]"""
    name = "Ocr"
    ROI_TYPES = (RectROI, RotatedRectROI)
    ROI_REQUIRED = True
    OUTPUTS = (Terminal("text", TEXT, "Chuỗi", tip="Dòng chữ đọc được. Ký tự không chắc ghi là ?"),
               Terminal("count", NUMBER, tip="Số ký tự tách được"), Terminal("n_unread", NUMBER, tip="Số ký tự không đọc chắc chắn"),
               Terminal("worst_score", NUMBER, tip="Điểm của ký tự kém nhất dòng, 1 = giống hệt mẫu. Tụt dần theo ngày = máy in sắp hỏng"),
               Terminal("char_height", NUMBER, unit="px", tip="Chiều cao dòng chữ"),
               Terminal("pose", POSE, "Tư thế", tip="Tâm dòng chữ, góc của ROI"), PASSED)
    PARAMS = (
        Param("polarity", "choice", "dark", label="Màu chữ", choices=("dark", "light"), tooltip="dark = chữ tối trên nền sáng · light = chữ sáng trên nền tối"),
        Param("pattern", "text", "", label="Mẫu chuỗi",
              tooltip=f"Để trống = chuỗi nào cũng nhận, khi đó mất hẳn một ký tự ở đầu hay cuối cũng KHÔNG ai biết. Nên đặt.\n{HELP}\n"
                      "Vị trí # chỉ so với các chữ số đã dạy, vị trí @ chỉ so với chữ cái"),
        Param("min_score", "float", 0.9, label="Điểm tối thiểu", minimum=0, maximum=1, step=0.05, decimals=3,
              tooltip="Giống mẫu đã dạy tới mức nào mới nhận. 1 = giống hệt"),
        Param("min_margin", "float", 0.3, label="Cách biệt tối thiểu", minimum=0, maximum=1, step=0.05, decimals=2,
              tooltip="Ảnh phải nghiêng về ký tự đã chọn bao nhiêu so với ký tự dễ nhầm nhất: 1 = giống hệt nó, 0 = đúng giữa hai chữ.\n"
                      "Không đủ thì ghi ? (vd. không chắc 8 hay B)"),
        Param("flatten", "bool", True, label="Bù sáng không đều", tooltip="Trừ nền sáng tối dần. Tắt khi nét chữ rất dày, gần bằng nửa chiều cao ROI"),
        Param("threshold", "float", None, label="Ngưỡng mực", minimum=0, maximum=255, step=1, decimals=1, optional=True, none_text="Tự động (Otsu)",
              tooltip="Chênh mức xám so với nền để tính là nét chữ"),
        Param("min_contrast", "float", 20.0, label="Tương phản tối thiểu", minimum=1, maximum=255, step=5, decimals=1,
              tooltip="Chữ và nền chênh nhau ít hơn thế thì coi như không có chữ. Otsu lúc nào cũng tìm ra một ngưỡng, kể cả trên giấy trắng"),
        Param("min_area", "int", 6, label="Mảng nhỏ nhất (px²)", minimum=1, maximum=100000, tooltip="Nhỏ hơn thì coi là bụi. Giữ nhỏ hơn dấu chấm"),
        Param("join", "int", 0, label="Nối nét rời (px)", minimum=0, maximum=50, tooltip="Chữ in phun dạng chấm: tăng dần tới khi mỗi chữ là một khung"),
        Param("max_width", "int", None, label="Ký tự rộng nhất (px)", minimum=0, maximum=2000, optional=True, none_text="Không tách",
              tooltip="Khung rộng hơn số này là hai chữ dính nhau, sẽ cắt ở chỗ ít mực nhất"),
    )

    def __init__(self, font: tuple[Glyph, ...] = (), **params):
        self.font = tuple(font)
        self._bank: tuple[np.ndarray, np.ndarray] | None = None       # tính ở lần đọc đầu tiên
        super().__init__(**params)

    def _configure(self):
        self._rule = compile_rule(self.pattern) if self.pattern else None

    def _get_state(self) -> dict:
        """Cả bộ chữ nằm trong một ảnh PNG dài, mỗi mẫu một ô 32×32."""
        return {"chars": "".join(g.char for g in self.font), "font": encode_image(np.hstack([g.image for g in self.font]))} if self.font else {}

    @classmethod
    def _from_parts(cls, params, state):
        font = ()
        if state.get("chars"):
            strip = decode_image(state["font"])
            if strip.shape != (SIZE, SIZE * len(state["chars"])):
                raise ValueError("Bộ chữ trong file hỏng: số ký tự không khớp ảnh mẫu")
            font = tuple(Glyph(c, strip[:, i * SIZE:(i + 1) * SIZE].copy()) for i, c in enumerate(state["chars"]))
        return cls(font=font, **params)

    # --- tách ---
    def _segments(self, gray: np.ndarray) -> tuple[np.ndarray, float, list[Segment]]:
        """(ảnh mực, ngưỡng, các ký tự). Không có chữ thì danh sách rỗng."""
        ink = ink_image(gray, self.polarity, self.flatten)
        shown = np.rint(np.clip(ink, 0, 255)).astype(np.uint8)
        t = self.threshold
        if t is None:
            t = otsu_threshold(shown.ravel())
        above = shown > t
        if not above.any() or above.all() or float(shown[above].mean() - shown[~above].mean()) < self.min_contrast:
            return ink, float(t), []
        return ink, float(t), segment(ink, t, self.min_area, self.join, self.max_width)

    def teach(self, image: np.ndarray, roi: ROI, text: str) -> tuple[Glyph, ...]:
        """Tách dòng chữ trong ROI rồi gán lần lượt từng ký tự của `text`. Trả về bộ chữ MỚI (cũ + vừa dạy), không sửa tool.

        Số ký tự tách được phải đúng bằng số ký tự gõ vào: lệch một chữ thì mọi chữ sau đó học sai tên, và lỗi ấy rất khó lần ra."""
        self.check_roi(roi)
        chars = [c for c in text if not c.isspace()]
        if not chars:
            raise ValueError("Gõ đúng dòng chữ đang nằm trong ROI rồi mới dạy")
        if UNREAD in chars:
            raise ValueError(f"Không dạy được ký tự {UNREAD!r}: nó dùng để ghi chỗ không đọc được")
        ink, _, segs = self._segments(straight_patch(self.validate_image(image), roi).gray)
        if len(segs) != len(chars):
            raise ValueError(f"Tách được {len(segs)} ký tự nhưng bạn gõ {len(chars)}. Xem các khung trên ảnh: chỉnh ROI, Nối nét rời hoặc "
                             "Ký tự rộng nhất cho mỗi chữ đúng một khung")
        cut = [c for c, s in zip(chars, segs) if s.cut]
        if cut:
            raise ValueError(f"Ký tự {cut[0]!r} chạm mép ROI, có thể bị cắt mất một phần: vẽ ROI rộng ra")
        band = line_band(segs)
        font = list(self.font)
        for c, s in zip(chars, segs):
            img = normalize(ink, s, *band)
            same = [g for g in font if g.char == c]
            if not same or float(match_scores([img], shifted_bank(tuple(same))).max()) < 0.995:        # mẫu trùng hệt không thêm thông tin, chỉ làm file to ra
                font.append(Glyph(c, img))
        return tuple(font)

    # --- chạy ---
    def _process(self, image: np.ndarray, roi: ROI | None) -> ToolResult:
        patch = straight_patch(image, roi)
        ink, t, segs = self._segments(patch.gray)
        values = {"text": "", "count": len(segs), "n_unread": len(segs), "worst_score": None, "worst_margin": None, "char_height": None,
                  "threshold": t, "chars": []}
        if not segs:
            return ToolResult(self.name, passed=False, values=values, message="Không thấy chữ nào trong ROI")
        top, height = line_band(segs)
        slots = self._rule.slots if self._rule is not None else None
        slots = slots if slots is not None and len(slots) == len(segs) else None          # số ký tự lệch thì không biết vị trí nào là vị trí nào
        got: list = [None] * len(segs)
        if self.font:
            if self._bank is None:
                bank = shifted_bank(self.font)
                self._bank = bank, match_scores([g.image for g in self.font], bank)
            got = classify([normalize(ink, s, top, height) for s in segs], self.font, slots, *self._bank)
        chars = []
        for i, (s, g) in enumerate(zip(segs, got)):
            g = g or {"best": "", "score": 0.0, "second": "", "margin": 0.0, "outside": "", "outside_margin": 0.0}
            why = ("chưa dạy ký tự nào" if not self.font else "chạm mép ROI" if s.cut
                   else f"giống {g['outside']}, mà mẫu chuỗi không cho ký tự đó ở đây" if g["outside"] and g["outside_margin"] >= max(self.min_margin, 0.05)
                   else f"điểm {g['score']:.2f} thấp" if g["score"] < self.min_score
                   else f"không chắc {g['best']} hay {g['second']}" if g["margin"] < self.min_margin else "")
            box = [(s.x0 - 0.5, s.y0 - 0.5), (s.x1 - 0.5, s.y0 - 0.5), (s.x1 - 0.5, s.y1 - 0.5), (s.x0 - 0.5, s.y1 - 0.5)]
            (cx, cy), = patch.to_image([((s.x0 + s.x1 - 1) / 2, (s.y0 + s.y1 - 1) / 2)])
            chars.append({"id": i, "char": UNREAD if why else g["best"], **g, "x": cx, "y": cy, "width": s.x1 - s.x0, "height": s.height,
                          "corners": patch.to_image(box), "why": why})
        text = "".join(c["char"] for c in chars)
        unread = [c for c in chars if c["why"]]
        fits = self._rule is None or self._rule.matches(text)
        passed = not unread and fits
        values |= {"text": text, "n_unread": len(unread), "char_height": height, "chars": chars}
        if self.font:
            values |= {"worst_score": min(c["score"] for c in chars), "worst_margin": min(c["margin"] for c in chars)}
        msg = ""
        if not self.font:
            msg = f"Tách được {len(chars)} ký tự. Chưa dạy bộ chữ nên chưa đọc được"
        elif unread:
            msg = f"{text}: " + ", ".join(f"ký tự {c['id'] + 1} {c['why']}" for c in unread[:3]) + (f" và {len(unread) - 3} ký tự nữa" if len(unread) > 3 else "")
        elif not fits:
            msg = f"Đọc được {text!r}, không khớp mẫu {self.pattern!r}"
        x0, x1 = min(s.x0 for s in segs), max(s.x1 for s in segs)
        (px, py), = patch.to_image([((x0 + x1 - 1) / 2, top + (height - 1) / 2)])
        graphics = self._graphics(patch, chars, text, (x0, top, x1, height), passed)
        return ToolResult(self.name, passed=passed, values=values, points=[(c["x"], c["y"]) for c in chars],
                          pose=Transform2D(px, py, patch.T.angle_deg), graphics=graphics, overlay=draw_graphics(image, graphics), message=msg)

    @staticmethod
    def _graphics(patch, chars, text, line, passed) -> list[Graphic]:
        """Một nhãn chính cho cả dòng, đặt trên đường gạch dưới chữ. Điểm từng ký tự là chi tiết, chỉ hiện ở chế độ Đầy đủ."""
        x0, top, x1, height = line
        y = top + height + 3
        out = [Graphic("polyline", patch.to_image([(x0, y), (x1, y)]), COLOR_OK if passed else COLOR_NG, label=text)]
        for c in chars:
            out.append(Graphic("polygon", c["corners"], COLOR_NG if c["why"] else COLOR_OK,
                               label=f"{c['char']} {c['score']:.2f}" + (f" ({c['why']})" if c["why"] else ""), detail=True))
        return out
