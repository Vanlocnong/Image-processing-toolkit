"""BlobTool — tìm và đo các vùng sáng/tối liền mạch (tương đương Cognex Blob Tool).

Pipeline, mỗi bước là một hàm nhỏ test riêng được:

    ảnh trong ROI ──otsu_threshold────▶ ngưỡng t            (hoặc t cố định do người dùng đặt)
                  ──binarize──────────▶ ảnh nhị phân        (pixel "thuộc vật": sáng hơn / tối hơn t)
                  ──label_components──▶ nhãn 1..N            (pixel liền nhau = cùng một blob, 4 hoặc 8 lân cận)
                  ──lọc──────────────▶ bỏ blob quá nhỏ/to, chạm biên ROI
                  ──đo từng blob──────▶ diện tích, trọng tâm, góc trục chính, chu vi, độ tròn, số lỗ

Hai cách đo diện tích / trọng tâm (đánh đổi, xem soft_weights):
    softness = 0   "cứng": mỗi pixel thuộc blob đếm 1, ngoài đếm 0. Đơn giản, nhanh, nhưng diện tích bị
                   lượng tử theo pixel: dịch vật 0.3 px thì số pixel qua ngưỡng nhảy lên xuống.
    softness > 0   "mềm": pixel ở dải chuyển tiếp [t − s/2, t + s/2] đếm một phần (0..1) theo mức xám.
                   Pixel biên của vật bị cắt 30 % thì sáng 30 %: trọng số = tỉ lệ diện tích ⇒ đo subpixel.

Tô-pô (blob nào nối với blob nào) luôn lấy từ ảnh nhị phân cứng; trọng số mềm chỉ dùng để đo.

Quy ước tọa độ như cả toolkit: tâm pixel là số nguyên, x = cột, y = hàng, góc đo từ +x, dương = thuận chiều
kim đồng hồ trên màn hình (trục y hướng xuống).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..core.params import Param
from ..core.roi import ROI
from ..core.terminals import NUMBER, PASSED, POINT, Terminal
from ..core.tool import Graphic, Tool, ToolResult, draw_graphics
from ..core.transform import Transform2D

LIGHT, DARK = "light", "dark"
COLOR_BLOB = (60, 200, 80)
COLOR_AXIS = (60, 170, 255)
COLOR_REJECT = (230, 60, 60)
# Trọng số mềm được phép vượt [0, 1] một chút. Pixel nền có nhiễu ±σ: nếu cắt cứng ở 0 thì phần âm mất,
# phần dương giữ ⇒ mỗi pixel nền trong dải biên cộng thêm ≈ 0.4·σ/softness vào diện tích (lệch hệ thống,
# đo được +2 px² trên đĩa r = 22). Để nhiễu đối xứng thì trung bình về 0. Vẫn chặn ở ±10 % để softness đặt
# sai (quá hẹp so với tương phản) không làm trọng số chạy tới −3 hay +4.
SOFT_MARGIN = 0.1


# =====================================================================================================
# Ngưỡng
# =====================================================================================================

def otsu_threshold(pixels: np.ndarray, levels: int = 256) -> float:
    """Ngưỡng Otsu: chọn t sao cho hai lớp (≤ t và > t) "tách nhau" rõ nhất.

    Thử mọi t, mỗi t chia histogram thành hai lớp với tỉ lệ ω0, ω1 và trung bình μ0, μ1.
    Phương sai GIỮA hai lớp σ²_B(t) = ω0·ω1·(μ1 − μ0)² lớn nhất khi hai đỉnh histogram nằm hai phía
    của t và cách xa nhau. (Tương đương: phương sai TRONG mỗi lớp nhỏ nhất, vì tổng phương sai không đổi.)
    Tính cho mọi t cùng lúc bằng tổng cộng dồn: O(levels), không phụ thuộc số pixel.

    Trả về t nguyên (pixel > t là lớp sáng), cùng quy ước với cv2.threshold(..., THRESH_OTSU).
    Hạn chế: giả định histogram có hai đỉnh. Vật quá nhỏ (vài % ROI) thì đỉnh của nó chìm, Otsu lệch về nền.
    """
    px = np.asarray(pixels).ravel()
    if px.size == 0:
        raise ValueError("Không có pixel nào để tính ngưỡng")
    hist = np.bincount(px.astype(np.int64), minlength=levels)[:levels].astype(np.float64)
    p = hist / hist.sum()
    g = np.arange(levels, dtype=np.float64)
    w0 = np.cumsum(p)                    # ω0(t): tỉ lệ pixel ≤ t
    m = np.cumsum(p * g)                 # tổng mômen bậc 1 tới t
    mt = m[-1]                           # trung bình toàn ảnh
    w1 = 1.0 - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        # ω0·ω1·(μ1 − μ0)² viết gọn = (mt·ω0 − m)² / (ω0·ω1)
        sb = (mt * w0 - m) ** 2 / (w0 * w1)
    sb[~np.isfinite(sb)] = -1.0
    best = sb.max()
    if best <= 0:                        # ảnh phẳng: một mức xám duy nhất
        return float(px.min())
    # Nhiều t cùng cực đại (khoảng trống giữa hai đỉnh): lấy giữa đoạn, ổn định hơn lấy đầu đoạn.
    ties = np.flatnonzero(sb >= best * (1 - 1e-12))
    return float(ties[len(ties) // 2])


def binarize(image: np.ndarray, threshold: float, polarity: str = LIGHT) -> np.ndarray:
    """True = pixel thuộc vật. light: I > t; dark: I ≤ t (để hai polarity bù nhau đúng từng pixel)."""
    return image > threshold if polarity == LIGHT else image <= threshold


def soft_weights(image: np.ndarray, threshold: float, softness: float, polarity: str = LIGHT) -> np.ndarray:
    """Trọng số "thuộc vật" 0..1 của từng pixel (float64).

    Dải chuyển tiếp rộng `softness` mức xám, tâm tại threshold:
        light: w = clip((I − (t − s/2)) / s, 0, 1)        dark: w = clip(((t + s/2) − I) / s, 0, 1)
    Trọng số được vượt [0, 1] tối đa SOFT_MARGIN để nhiễu không bị cắt một phía (xem SOFT_MARGIN).
    Vì sao đo được subpixel: cảm biến tích phân ánh sáng trên diện tích pixel, nên pixel biên bị vật che
    một phần f có mức xám ≈ nền + f·(vật − nền). Khi dải mềm phủ đúng [nền, vật] thì w = f, cộng w lại
    ra diện tích thật thay vì số pixel đã làm tròn. softness = 0: trọng số cứng 0/1 như binarize.
    """
    img = image.astype(np.float64, copy=False)
    if softness <= 0:
        return binarize(img, threshold, polarity).astype(np.float64)
    lo = threshold - softness / 2
    w = (img - lo) / softness
    if polarity == DARK:
        w = 1.0 - w
    return np.clip(w, -SOFT_MARGIN, 1.0 + SOFT_MARGIN)


# =====================================================================================================
# Gán nhãn và đo
# =====================================================================================================

def label_components(binary: np.ndarray, connectivity: int = 8) -> tuple[int, np.ndarray, np.ndarray]:
    """Gán nhãn thành phần liên thông. Trả về (N, ảnh nhãn int32: 0 = nền, 1..N = blob, bbox (N+1, 4)).

    bbox[k] = (x, y, w, h) của blob k, để mỗi blob chỉ cần xử lý ảnh con nhỏ thay vì quét cả ảnh.

    4 lân cận: chỉ trên/dưới/trái/phải nối nhau. 8 lân cận: thêm 4 đường chéo.
    Hai vật chạm nhau đúng một góc pixel: 8 lân cận gộp thành 1 blob, 4 lân cận tách thành 2.
    Dùng cv2.connectedComponentsWithStats (thuật toán hai lượt + union-find, viết bằng C++): tự viết bằng vòng lặp
    Python sẽ chậm cỡ 100× mà không học thêm được gì ngoài ý tưởng đã nêu ở slide buổi 6.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity phải là 4 hoặc 8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=connectivity,
                                                           ltype=cv2.CV_32S)
    return n - 1, labels, stats[:, :4]


def weighted_moments(xs: np.ndarray, ys: np.ndarray, w: np.ndarray) -> dict:
    """Diện tích, trọng tâm và "elip tương đương" của tập điểm có trọng số.

    Mômen trung tâm bậc 2 (chuẩn hóa theo diện tích):
        μ20 = Σw(x−cx)²/A   μ02 = Σw(y−cy)²/A   μ11 = Σw(x−cx)(y−cy)/A
    Ma trận [[μ20, μ11], [μ11, μ02]] giống ma trận hiệp phương sai: trị riêng λ1 ≥ λ2 là độ trải dọc
    trục chính / trục phụ. Elip đặc bán trục a có μ = a²/4 dọc trục đó ⇒ trục dài = 4·√λ1, trục ngắn = 4·√λ2.
    Góc trục chính θ = ½·atan2(2μ11, μ20 − μ02), chuẩn hóa về (−90°, 90°].
    """
    A = float(w.sum())
    if A <= 0:
        raise ValueError("Blob có diện tích 0")
    cx = float((w * xs).sum() / A)
    cy = float((w * ys).sum() / A)
    dx, dy = xs - cx, ys - cy
    mu20 = float((w * dx * dx).sum() / A)
    mu02 = float((w * dy * dy).sum() / A)
    mu11 = float((w * dx * dy).sum() / A)
    common = math.sqrt(max(((mu20 - mu02) / 2) ** 2 + mu11 ** 2, 0.0))
    l1 = (mu20 + mu02) / 2 + common
    l2 = max((mu20 + mu02) / 2 - common, 0.0)
    angle = math.degrees(0.5 * math.atan2(2 * mu11, mu20 - mu02))
    if angle <= -90:
        angle += 180
    major, minor = 4 * math.sqrt(l1), 4 * math.sqrt(l2)
    return {"area": A, "cx": cx, "cy": cy, "mu20": mu20, "mu02": mu02, "mu11": mu11,
            "angle_deg": angle, "major": major, "minor": minor,
            "elongation": major / minor if minor > 0 else math.inf}


def contour_info(blob_mask: np.ndarray, x0: int, y0: int) -> tuple[np.ndarray, float, int]:
    """Đường bao ngoài (tọa độ ảnh), chu vi, số lỗ của một blob.

    blob_mask là ảnh con cắt theo bounding box, (x0, y0) là góc của nó trong ảnh.
    Chu vi = độ dài đường gấp khúc nối TÂM các pixel biên (cv2.arcLength). Đây là ước lượng thô:
    nhỏ hơn biên thật khoảng nửa pixel mỗi phía, và bậc thang của cạnh chéo làm sai thêm vài %.
    Vì vậy độ tròn 4πA/P² của blob nhỏ có thể > 1. Dùng để so sánh tương đối, đừng coi là số tuyệt đối.
    """
    m = np.pad(blob_mask.astype(np.uint8), 1)          # viền 0 để contour không dính mép ảnh con
    contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer = [i for i in range(len(contours)) if hier[0][i][3] == -1]
    holes = len(contours) - len(outer)
    main = max(outer, key=lambda i: len(contours[i]))
    c = contours[main][:, 0, :].astype(np.float64) + (x0 - 1, y0 - 1)
    return c, float(cv2.arcLength(contours[main], True)), holes


def roi_border(mask: np.ndarray) -> np.ndarray:
    """Pixel nằm trong ROI nhưng sát ngoài ROI hoặc sát mép ảnh (để biết blob nào bị ROI cắt cụt)."""
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT,
                      borderValue=0)
    return mask & ~inner.astype(bool)


# =====================================================================================================
# Tool
# =====================================================================================================

class BlobTool(Tool):
    """Tìm blob trong ROI (bất kỳ loại ROI nào có mask; None = cả ảnh).

    Tham số
        polarity        "light": vật sáng trên nền tối · "dark": vật tối trên nền sáng
        threshold_mode  "otsu": tự tính trên pixel trong ROI · "fixed": dùng threshold
        threshold       ngưỡng cố định (mức xám), chỉ dùng khi threshold_mode="fixed"
        softness        độ rộng dải mềm (mức xám), 0 = đo cứng. Đặt ≈ |vật − nền| để đo diện tích subpixel
        connectivity    4 hoặc 8
        min_area, max_area   lọc theo diện tích (px²); max_area None = không giới hạn
        exclude_border  bỏ blob chạm biên ROI/ảnh (bị cắt cụt nên số đo sai)
        sort_by         "area" (lớn → nhỏ), "x" (trái → phải), "y" (trên → dưới)
        max_blobs       chỉ giữ N blob đầu sau khi sắp xếp; None = tất cả
        expected_count  nếu đặt: passed = (số blob == expected_count), kiểu kiểm tra "đủ linh kiện"

    values: threshold, count, n_rejected, blobs = [{id, area, area_px, cx, cy, bbox, perimeter,
            circularity, angle_deg, major, minor, elongation, holes, touches_border}], histogram (của ROI).
    """
    name = "Blob"
    OUTPUTS = (Terminal("pose", POINT, "Trọng tâm", tip="Trọng tâm của blob số 0 (theo cách sắp xếp đang chọn)"),
               Terminal("count", NUMBER, tip="Số blob đạt bộ lọc"),
               Terminal("blobs.0.area", NUMBER, unit="px²", tip="Diện tích của blob số 0"))
    PARAMS = (
        Param("polarity", "choice", LIGHT, label="Vật", choices=(LIGHT, DARK),
              tooltip="light: vật sáng trên nền tối · dark: vật tối trên nền sáng"),
        Param("threshold_mode", "choice", "otsu", label="Ngưỡng", choices=("otsu", "fixed")),
        Param("threshold", "float", 128.0, label="Ngưỡng cố định", minimum=0, maximum=65535, decimals=1,
              used_when=("threshold_mode", "fixed"),
              tooltip="Chỉ dùng khi Ngưỡng = fixed. Pixel > t là vật sáng"),
        Param("softness", "float", 0.0, label="Độ mềm (mức xám)", minimum=0, maximum=65535, step=5, decimals=1,
              tooltip="0 = đếm pixel. Đặt ≈ |vật − nền| (vd 160) và ngưỡng ở giữa để đo diện tích/trọng tâm subpixel"),
        Param("connectivity", "choice", 8, label="Lân cận", choices=(8, 4)),
        Param("min_area", "float", 10.0, label="Diện tích min (px²)", minimum=0, maximum=1e8, step=10, decimals=1),
        Param("max_area", "float", None, label="Diện tích max (px²)", minimum=0, maximum=1e8, step=100,
              decimals=1, optional=True, tooltip="0 = không giới hạn"),
        Param("exclude_border", "bool", False, label="Bỏ blob chạm biên ROI"),
        Param("sort_by", "choice", "area", label="Sắp xếp", choices=("area", "x", "y")),
        Param("max_blobs", "int", None, label="Giữ tối đa", minimum=0, maximum=100000, optional=True,
              tooltip="0 = tất cả"),
        Param("expected_count", "int", None, label="Số blob mong đợi", minimum=-1, maximum=100000, optional=True,
              tooltip="-1 = không kiểm. Đặt 0 để kiểm 'không có khuyết tật' (PASS khi không tìm thấy blob nào)"),
    )

    def outputs(self, field=None):
        return self.OUTPUTS + (() if self.expected_count is None else (PASSED,))

    def _configure(self):
        if self.max_area is not None and self.max_area < self.min_area:
            raise ValueError("max_area phải ≥ min_area")

    def _process(self, image: np.ndarray, roi: ROI | None) -> ToolResult:
        mask = roi.mask(image.shape) if roi is not None else np.ones(image.shape, bool)
        px = image[mask]
        if px.size == 0:
            raise ValueError("ROI không chứa pixel nào")
        levels = 256 if image.dtype == np.uint8 else 65536
        t = otsu_threshold(px, levels) if self.threshold_mode == "otsu" else self.threshold

        binary = binarize(image, t, self.polarity) & mask
        n, labels, boxes = label_components(binary, self.connectivity)
        weights = soft_weights(image, t, self.softness, self.polarity) if self.softness > 0 else None
        border = roi_border(mask)
        H, W = image.shape

        # Vùng đo mềm của mỗi blob = blob nới thêm `grow` px: pixel biên dưới ngưỡng vẫn được tính một phần.
        grow = 2 if weights is not None else 0
        # Pixel không thuộc blob nào và không bị blob khác chiếm: chỉ pixel này mới được "chia" cho vùng nới.
        # Hạn chế: hai blob cách nhau < 2·grow px thì pixel nền ở giữa được tính cho cả hai (mỗi blob dư một chút).
        free = (labels == 0) & mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))

        blobs, rejected = [], []
        for k in range(1, n + 1):
            bx, by, bw, bh = (int(v) for v in boxes[k])
            x0, x1 = max(bx - grow, 0), min(bx + bw - 1 + grow, W - 1)
            y0, y1 = max(by - grow, 0), min(by + bh - 1 + grow, H - 1)
            sub = labels[y0:y1 + 1, x0:x1 + 1] == k
            area_px = int(sub.sum())

            if weights is None:
                region = sub
                w = np.ones(area_px)
            else:
                # Chỉ dải biên ±grow px mới đo mềm. Lõi trong blob đếm đúng 1, nền xa đếm 0: nếu cả lõi cũng
                # đi qua clip(0..1) thì nhiễu bị cắt một phía (1.02 → 1, 0.98 giữ) và diện tích hụt dần theo số pixel.
                sub8 = sub.astype(np.uint8)
                grown = cv2.dilate(sub8, kernel).astype(bool)
                core = cv2.erode(sub8, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
                region = sub | (grown & free[y0:y1 + 1, x0:x1 + 1])
                w = np.where(core, 1.0, weights[y0:y1 + 1, x0:x1 + 1])[region]
            ry, rx = np.nonzero(region)
            mom = weighted_moments(rx + float(x0), ry + float(y0), w)

            touches = bool(border[y0:y1 + 1, x0:x1 + 1][sub].any())
            contour, perim, holes = contour_info(sub, x0, y0)
            circ = 4 * math.pi * mom["area"] / perim ** 2 if perim > 0 else None
            blob = {
                "area": mom["area"], "area_px": area_px, "cx": mom["cx"], "cy": mom["cy"],
                "bbox": (bx, by, bw, bh),
                "perimeter": perim, "circularity": circ, "angle_deg": mom["angle_deg"],
                "major": mom["major"], "minor": mom["minor"], "elongation": mom["elongation"],
                "holes": holes, "touches_border": touches, "_contour": contour,
            }
            reason = self._reject_reason(blob)
            if reason:
                blob["reject"] = reason
                rejected.append(blob)
            else:
                blobs.append(blob)

        key = {"area": lambda b: -b["area"], "x": lambda b: b["cx"], "y": lambda b: b["cy"]}[self.sort_by]
        blobs.sort(key=key)
        if self.max_blobs is not None and self.max_blobs > 0:
            rejected += [dict(b, reject="max_blobs") for b in blobs[self.max_blobs:]]
            blobs = blobs[:self.max_blobs]
        for i, b in enumerate(blobs):
            b["id"] = i

        graphics = self._graphics(blobs, rejected)
        for b in blobs + rejected:
            b.pop("_contour", None)
        values = {
            "threshold": float(t), "softness": self.softness, "count": len(blobs), "n_rejected": len(rejected),
            "blobs": blobs, "rejected": rejected,
            "histogram": np.bincount(px.astype(np.int64), minlength=levels)[:levels] if levels == 256 else None,
        }
        passed = None if self.expected_count is None else len(blobs) == self.expected_count
        msg = "" if passed in (None, True) else f"Cần {self.expected_count} blob, tìm thấy {len(blobs)}"
        pose = Transform2D(blobs[0]["cx"], blobs[0]["cy"]) if blobs else None   # blob số 0 (theo sort_by), chỉ vị trí
        return ToolResult(self.name, passed=passed, values=values, points=[(b["cx"], b["cy"]) for b in blobs],
                          pose=pose,
                          graphics=graphics, overlay=draw_graphics(image, graphics), message=msg)

    def _reject_reason(self, b: dict) -> str:
        if b["area"] < self.min_area:
            return "nhỏ"
        if self.max_area is not None and b["area"] > self.max_area:
            return "to"
        if self.exclude_border and b["touches_border"]:
            return "chạm biên"
        return ""

    @staticmethod
    def _graphics(blobs: list[dict], rejected: list[dict]) -> list[Graphic]:
        g = []
        for b in rejected:
            g.append(Graphic("polygon", [tuple(p) for p in b["_contour"]], COLOR_REJECT, label=b["reject"]))
        for b in blobs:
            g.append(Graphic("polygon", [tuple(p) for p in b["_contour"]], COLOR_BLOB))
            g.append(Graphic("cross", [(b["cx"], b["cy"])], COLOR_BLOB, label=f"#{b['id']}"))
            if b["elongation"] > 1.1:        # tròn đều thì trục chính không có nghĩa, không vẽ
                a = math.radians(b["angle_deg"])
                d = b["major"] / 2
                g.append(Graphic("polyline", [(b["cx"] - d * math.cos(a), b["cy"] - d * math.sin(a)),
                                              (b["cx"] + d * math.cos(a), b["cy"] + d * math.sin(a))],
                                 COLOR_AXIS))
        return g

