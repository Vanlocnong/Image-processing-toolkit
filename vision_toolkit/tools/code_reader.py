"""CodeReaderTool — đọc mã vạch 1D và mã 2D (QR, Data Matrix...) trong ROI, tương đương ID Tool của VisionPro (buổi 24).

    ROI ──straight_patch──▶ ảnh con ──┬─ 1. giải mã thẳng
                                      ├─ 2. phóng to ×2 và làm nét       mã nhỏ hoặc hơi mờ: ô chỉ còn 1–2 px
                                      └─ 3. tìm hướng vạch, xoay cho đứng     mã 1D đặt nghiêng
        ──▶ kiểm tra nội dung theo mẫu chuỗi ──▶ text, vị trí, px/ô, tương phản, phần sửa lỗi còn dư

Phần GIẢI MÃ (tìm hoa văn định vị, đọc ô, sửa lỗi Reed–Solomon) dùng thư viện zxing-cpp, không tự viết: mỗi loại mã là một tiêu chuẩn ISO dày hàng
trăm trang, và viết sai một chi tiết thì đọc nhầm chứ không báo lỗi. Phần tự viết là những gì quyết định thư viện có đọc được không và có nên tin
kết quả không: xoay thẳng, phóng to, tìm hướng vạch, kiểm nội dung, đo chất lượng.

Vì sao 1D hỏng khi nghiêng còn 2D thì không: bộ giải mã 1D đọc dọc theo từng hàng ngang. Nghiêng quá, một hàng đi ra khỏi thân vạch trước khi qua hết mã.
Mã 2D có hoa văn định vị nên tự biết mình xoay bao nhiêu. Tìm hướng vạch thì dễ: vạch song song nên mọi gradient chỉ về đúng một phương.

Vì sao phải làm nét chứ không chỉ phóng to: phóng to không thêm thông tin. Khi ô chỉ còn 1–2 px, ống kính và pixel làm vạch mảnh nhạt đi so với vạch dày (MTF
thấp ở tần số cao), nên một ngưỡng chung làm vạch mảnh biến mất. Làm nét nâng lại đúng phần tần số cao đó. Phóng to ×2 chỉ để có chỗ đặt mép vạch lẻ pixel.

An toàn: không thấy mã ⇒ KHÔNG ĐẠT, text rỗng. ITF và Codabar không nằm trong "auto" vì chúng không bắt buộc có số kiểm tra, vân ảnh bất kỳ cũng có thể
đọc ra vài chữ số: muốn đọc thì phải chọn đích danh.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..core.params import Param
from ..core.patch import straight_patch
from ..core.roi import ROI, RectROI, RotatedRectROI
from ..core.terminals import NUMBER, PASSED, POSE, TEXT, Terminal
from ..core.text_rule import HELP, compile_rule, short
from ..core.tool import Graphic, Tool, ToolResult, draw_graphics
from ..core.transform import Transform2D

COLOR_OK, COLOR_OTHER = (60, 210, 100), (170, 170, 170)
# tên hiện trên form → các loại của zxing-cpp
FORMATS = {
    "auto": ("QRCode", "MicroQRCode", "DataMatrix", "Aztec", "PDF417", "Code128", "Code39", "Code93", "EANUPC", "DataBar"),
    "2D": ("QRCode", "MicroQRCode", "DataMatrix", "Aztec", "PDF417"),
    "1D": ("Code128", "Code39", "Code93", "EANUPC", "DataBar"),
    "QR": ("QRCode", "MicroQRCode"), "DataMatrix": ("DataMatrix",), "PDF417": ("PDF417",), "Code128": ("Code128",), "Code39": ("Code39",),
    "EAN/UPC": ("EANUPC",), "ITF": ("ITF",), "Codabar": ("Codabar",),
}
LINEAR_1D = {"auto", "1D", "Code128", "Code39", "EAN/UPC", "ITF", "Codabar"}
MAX_UPSCALE_SIDE = 1600              # ảnh con dài hơn thì không phóng to nữa: chậm, mà mã to thì cũng không cần


def _zxing():
    """Nạp muộn: máy chưa cài thư viện thì chỉ tool này báo lỗi, viewer và các tool khác vẫn chạy."""
    try:
        import zxingcpp
    except ImportError:
        raise RuntimeError("Thiếu thư viện zxing-cpp. Trong venv của dự án, chạy: pip install zxing-cpp") from None
    return zxingcpp


def decode(gray: np.ndarray, formats: str) -> list:
    z = _zxing()
    kinds = [getattr(z.BarcodeFormat, n) for n in FORMATS[formats]]
    # Escaped: ký tự điều khiển hiện thành <GS>, <LF>... thay vì chữ vô hình làm hai chuỗi trông giống nhau mà so ra khác
    return [b for b in z.read_barcodes(gray, formats=kinds, text_mode=z.TextMode.Escaped) if b.valid and b.text]


def bar_angles(gray: np.ndarray, block: int = 16, limit: int = 3) -> list[float]:
    """Các hướng quét đáng thử (độ), mạnh nhất trước: phương của gradient ở những vùng chỉ có vạch song song.

    Tensor cấu trúc của từng ô vuông: J = Σ [gx², gx·gy; gx·gy, gy²]. Hai trị riêng gần bằng nhau = góc hoặc vân lộn xộn; một lớn một nhỏ = vạch song song.
        góc gradient     θ = ½·atan2(2·Jxy, Jxx − Jyy)
        độ một phương    c = √((Jxx − Jyy)² + 4·Jxy²) / (Jxx + Jyy)   ∈ [0, 1]
    Mỗi ô bỏ phiếu cho góc θ với trọng số c⁴ × năng lượng. Góc nhân đôi vì vạch xoay 180° vẫn là vạch đó.
    """
    f = cv2.GaussianBlur(gray, (0, 0), 1.0).astype(np.float32)
    gx, gy = cv2.Scharr(f, cv2.CV_32F, 1, 0), cv2.Scharr(f, cv2.CV_32F, 0, 1)      # Sobel 3×3 lệch tới 1° ở quanh 20°, Scharr thì không
    size = (max(gray.shape[1] // block, 1), max(gray.shape[0] // block, 1))
    jxx, jyy, jxy = (cv2.resize(a, size, interpolation=cv2.INTER_AREA).astype(np.float64) for a in (gx * gx, gy * gy, gx * gy))
    energy = jxx + jyy
    c = np.hypot(jxx - jyy, 2 * jxy) / np.maximum(energy, 1e-9)
    angle = np.degrees(0.5 * np.arctan2(2 * jxy, jxx - jyy)) % 180
    votes = np.bincount((angle.ravel().astype(int)) % 180, (c ** 4 * energy).ravel(), minlength=180)
    kernel = np.array([1, 2, 3, 4, 3, 2, 1]) / 16
    votes = np.convolve(np.r_[votes[-3:], votes, votes[:3]], kernel, "valid")
    out: list[float] = []
    for _ in range(limit):
        k = int(np.argmax(votes))
        if votes[k] <= 0 or (out and votes[k] < 0.15 * first):
            break
        first = votes[k] if not out else first
        k += 0.5                                                                # tâm của ô [k, k + 1)
        near = np.minimum(np.abs(angle - k), 180 - np.abs(angle - k)) < 4       # trung bình có trọng số quanh đỉnh: chính xác hơn 1°
        w = (c ** 4 * energy)[near]
        d = (angle[near] - k + 90) % 180 - 90
        out.append(float(k + (d * w).sum() / max(w.sum(), 1e-9) + 0.0))
        votes[np.arange(int(k) - 12, int(k) + 13) % 180] = 0
    return [(a + 90) % 180 - 90 for a in out]


SHARPEN = 1.5


def _sharpen(img: np.ndarray) -> np.ndarray:
    """Làm nét kiểu unsharp mask trên ảnh đã phóng to ×2: ảnh + 1.5 × (ảnh − ảnh mờ σ = 2)."""
    f = img.astype(np.float32)
    return np.clip(np.rint(f + SHARPEN * (f - cv2.GaussianBlur(f, (0, 0), 2.0))), 0, 255).astype(np.uint8)


def _rotated(gray: np.ndarray, angle_deg: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Xoay để hướng `angle_deg` thành nằm ngang, khung nới ra cho đủ chỗ. Trả về (ảnh, ma trận 2×3 đưa điểm trên ảnh xoay về ảnh con)."""
    h, w = gray.shape
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    W, H = int(math.ceil((abs(w * c) + abs(h * s)) * scale)), int(math.ceil((abs(w * s) + abs(h * c)) * scale))
    m = np.array([[c, -s], [s, c]]) / scale                                    # ảnh xoay → ảnh con
    t = np.array([(w - 1) / 2, (h - 1) / 2]) - m @ [(W - 1) / 2, (H - 1) / 2]
    M = np.c_[m, t]
    out = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return out, M


def find_codes(gray: np.ndarray, formats: str, robust: bool = True) -> tuple[list[tuple[object, np.ndarray]], str]:
    """(mã, bốn góc trên ảnh con) và cách đã đọc được. Thử cách rẻ trước, cách nào ra kết quả thì dừng."""
    same = np.array([[1.0, 0, 0], [0, 1.0, 0]])

    def enlarged(angle):
        img, M = _rotated(gray, angle, 2.0)
        return _sharpen(img), M
    small = max(gray.shape) <= MAX_UPSCALE_SIDE

    def tries():
        yield "thẳng", gray, same
        if not robust:
            return
        if small:
            yield "phóng to ×2 và làm nét", *enlarged(0.0)
        if formats in LINEAR_1D:
            for a in bar_angles(gray):
                if min(abs(a), 90 - abs(a)) > 2:                                # 0° và 90° đã thử ở trên
                    yield f"xoay {a:.0f}°", *(enlarged(a) if small else _rotated(gray, a, 1.0))
    for how, img, M in tries():
        found = decode(img, formats)
        if found:
            return [(b, _corners(b) @ M[:, :2].T + M[:, 2]) for b in found], how
    return [], ""


def _corners(b) -> np.ndarray:
    p = b.position
    return np.array([[q.x, q.y] for q in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)], np.float64)


def _module_px(b, quad: np.ndarray) -> float | None:
    """Cạnh một ô (2D) hoặc bề rộng vạch mảnh nhất (1D), tính bằng px: chiều dài mã trên ảnh chia cho số ô của mã."""
    n = np.asarray(b.to_image(scale=1, add_quiet_zones=False)).shape[1]
    if not n:                    # mã 1D: thư viện không trả hình vạch, nên tạo lại mã từ nội dung để đếm số ô. Máy in chọn cách mã hóa khác thì lệch vài %
        try:
            n = np.asarray(_zxing().create_barcode(b.text, b.format).to_image(scale=1, add_quiet_zones=False)).shape[1]
        except (ValueError, RuntimeError):
            return None
    return (math.dist(quad[0], quad[1]) + math.dist(quad[3], quad[2])) / 2 / n if n else None


def _contrast(gray: np.ndarray, quad: np.ndarray) -> float:
    """Chênh mức xám giữa phần sáng và phần tối trong khung mã (phân vị 90 − 10, nên vài pixel chói không kéo số lên)."""
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 1)
    px = gray[mask > 0]
    if px.size < 4:                           # mã 1D đôi khi chỉ báo vị trí là một đoạn thẳng
        x = np.linspace(quad[0], quad[1], 200)
        px = gray[np.clip(np.rint(x[:, 1]).astype(int), 0, gray.shape[0] - 1), np.clip(np.rint(x[:, 0]).astype(int), 0, gray.shape[1] - 1)]
    lo, hi = np.percentile(px, (10, 90))
    return float(hi - lo)


class CodeReaderTool(Tool):
    """values: text (mã đầu tiên khớp mẫu, "" nếu không có), count (số mã khớp), module_px, contrast, uec, how (cách đã đọc được),
    codes = [{id, text, format, match, x, y, angle_deg, module_px, contrast, uec, corners}], xếp theo thứ tự trên xuống, trái sang phải.

    uec = phần khả năng sửa lỗi CÒN DƯ (0..1, chỉ mã 2D): 1 = không phải sửa ô nào, gần 0 = hỏng thêm một chút nữa là không đọc được."""
    name = "CodeReader"
    ROI_TYPES = (RectROI, RotatedRectROI)
    OUTPUTS = (Terminal("text", TEXT, "Nội dung", tip="Chuỗi đọc được từ mã"),
               Terminal("count", NUMBER, tip="Số mã khớp mẫu chuỗi"),
               Terminal("module_px", NUMBER, unit="px", tip="Cạnh một ô của mã trên ảnh. Dưới 2 px là sát giới hạn đọc được"),
               Terminal("contrast", NUMBER, tip="Chênh mức xám giữa phần sáng và phần tối của mã"),
               Terminal("uec", NUMBER, tip="Khả năng sửa lỗi còn dư, 0 … 1. Chỉ mã 2D có. Tụt dần theo ngày = máy in sắp hỏng"),
               Terminal("pose", POSE, "Tư thế", tip="Tâm và góc của mã, sai khoảng 1 px: đủ để dời ROI, không dùng để đo"), PASSED)
    PARAMS = (
        Param("formats", "choice", "auto", label="Loại mã", choices=tuple(FORMATS),
              tooltip="auto: mọi loại thường gặp, trừ ITF và Codabar (hai loại này dễ đọc nhầm từ vân ảnh, cần thì chọn đích danh).\n"
                      "Biết chắc loại nào thì chọn đúng loại đó: nhanh hơn và không đọc nhầm loại khác"),
        Param("pattern", "text", "", label="Mẫu chuỗi", tooltip=f"Để trống = chuỗi nào cũng nhận.\n{HELP}\nVí dụ: SN-##@#####"),
        Param("expected_count", "int", None, label="Số mã mong đợi", minimum=0, maximum=100, optional=True, none_text="Ít nhất 1",
              tooltip="Chỉ đếm mã khớp mẫu chuỗi"),
        Param("robust", "bool", True, label="Cố đọc mã khó",
              tooltip="Không đọc được thì thử phóng to ×2 kèm làm nét, rồi xoay theo hướng vạch. Chỉ tốn thêm thời gian ở ảnh khó"),
    )

    def _configure(self):
        self._rule = compile_rule(self.pattern) if self.pattern else None

    def _process(self, image: np.ndarray, roi: ROI | None) -> ToolResult:
        patch = straight_patch(image, roi)
        found, how = find_codes(patch.gray, self.formats, self.robust)
        codes = []
        for b, quad in found:
            corners = patch.to_image(quad)
            (x0, y0), (x1, y1) = corners[0], corners[1]
            extra = b.extra if isinstance(b.extra, dict) else {}
            codes.append({
                "text": b.text, "format": str(b.format), "match": self._rule is None or self._rule.matches(b.text),
                "x": sum(p[0] for p in corners) / 4, "y": sum(p[1] for p in corners) / 4,
                "angle_deg": math.degrees(math.atan2(y1 - y0, x1 - x0)),
                "module_px": _module_px(b, quad), "contrast": _contrast(patch.gray, quad),
                "uec": float(extra["UEC"]) if "UEC" in extra else None, "corners": corners})
        codes.sort(key=lambda c: (round(c["y"] / 20), c["x"]))
        for i, c in enumerate(codes):
            c["id"] = i
        good = [c for c in codes if c["match"]]
        best = good[0] if good else None
        passed = len(good) >= 1 if self.expected_count is None else len(good) == self.expected_count
        msg = ""
        if not codes:
            msg = "Không đọc được mã nào"
        elif not good:
            msg = f"Đọc được {codes[0]['text']!r}, không khớp mẫu {self.pattern!r}"
        elif not passed:
            msg = f"Cần {self.expected_count} mã, đọc được {len(good)}"
        graphics = []
        for c in codes:
            color = COLOR_OK if c["match"] else COLOR_OTHER
            graphics.append(Graphic("polygon", c["corners"], color,
                                    label=f"{short(c['text'])}\n{c['format']}" + ("" if c["match"] else "\nkhông khớp mẫu")))
        values = {"text": best["text"] if best else "", "count": len(good), "how": how, "codes": codes,
                  **{k: best[k] if best else None for k in ("module_px", "contrast", "uec")}}
        pose = Transform2D(best["x"], best["y"], best["angle_deg"]) if best else None
        return ToolResult(self.name, passed=passed, values=values, points=[(c["x"], c["y"]) for c in codes], pose=pose, graphics=graphics,
                          overlay=draw_graphics(image, graphics), message=msg)
