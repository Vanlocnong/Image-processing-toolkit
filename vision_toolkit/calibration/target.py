"""Tấm mẫu chấm tròn: thiết kế, tìm chấm trên ảnh, ghép từng chấm với vị trí mm của nó (buổi 18).

    ảnh ──find_dots──▶ tâm các chấm ──match_grid──▶ (cột, hàng) của từng chấm ──▶ cặp điểm (px, mm)

Vì sao chấm tròn mà không phải bàn cờ: tâm chấm là trung bình của hàng trăm pixel nên rất ổn định, và mực in loang đều ra mọi phía thì
tâm không đổi. Cái giá: khi chụp nghiêng, tâm của elip trên ảnh KHÔNG trùng ảnh của tâm chấm (xem ellipse_shift), phải bù.

Ba chấm TO xếp hình chữ L cho biết gốc và chiều của lưới: gốc O, X cách O 3 bước sang phải, Y cách O 2 bước xuống dưới. Hai cạnh dài
ngắn khác nhau nên tấm quay kiểu gì cũng nhận ra, và ảnh bị lật gương thì phát hiện được.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations

import numpy as np

from ..core.tool import Graphic
from ..tools.blob import BlobTool, otsu_threshold
from .pixel_to_mm import HOMOGRAPHY, Calibration, CalibrationError, apply_h, calibrate, ellipse_shift, fit_homography


@dataclass(frozen=True)
class DotTarget:
    """Kích thước DANH NGHĨA của tấm mẫu (mm). In xong phải đo lại bước chấm thật rồi truyền vào calibrate_from_image."""
    cols: int = 17
    rows: int = 11
    pitch: float = 10.0
    dot_d: float = 5.0
    big_d: float = 7.0
    origin: tuple[int, int] = (7, 4)         # chấm O nằm ở cột, hàng nào (đếm từ 0, góc trên trái)
    x_step: int = 3                          # O → X
    y_step: int = 2                          # O → Y

    @property
    def big(self) -> tuple[tuple[int, int], ...]:
        """(i, j) của ba chấm to, tính từ O."""
        return (0, 0), (self.x_step, 0), (0, self.y_step)

    def contains(self, ij: np.ndarray) -> np.ndarray:
        i, j = ij[:, 0] + self.origin[0], ij[:, 1] + self.origin[1]
        return (i >= 0) & (i < self.cols) & (j >= 0) & (j < self.rows)

    def dots(self) -> list[tuple[int, int, float]]:
        """(i, j, đường kính) của mọi chấm, i j tính từ O."""
        return [(i, j, self.big_d if (i, j) in self.big else self.dot_d)
                for j in range(-self.origin[1], self.rows - self.origin[1])
                for i in range(-self.origin[0], self.cols - self.origin[0])]


A4_TARGET = DotTarget()


@dataclass
class TargetDetection:
    px: np.ndarray                            # tâm chấm trên ảnh (đã bù lệch elip nếu dùng homography)
    ij: np.ndarray                            # (cột, hàng) tính từ chấm O
    n_expected: int
    n_dropped: int = 0                        # chấm bị loại vì lệch hẳn (bẩn, lóa, bị che một phần)
    pitch: tuple[float, float] = (0.0, 0.0)
    diameters: np.ndarray = field(default_factory=lambda: np.zeros(0))      # mm, theo từng chấm

    @property
    def mm(self) -> np.ndarray:
        return self.ij * np.array(self.pitch)


# --- 1. Tìm chấm -----------------------------------------------------------------------------------
def find_dots(image: np.ndarray, min_area: float = 40.0) -> tuple[np.ndarray, np.ndarray]:
    """Tâm + diện tích (px²) của các vết tối tròn. Dùng BlobTool buổi 6 ở chế độ đo mềm."""
    t = otsu_threshold(image, 256 if image.dtype == np.uint8 else 65536)
    dark, light = image[image <= t], image[image > t]
    if dark.size == 0 or light.size == 0:
        raise CalibrationError("Ảnh phẳng, không có chấm nào")
    lo, hi = float(np.median(dark)), float(np.median(light))
    r = BlobTool(polarity="dark", threshold_mode="fixed", threshold=(lo + hi) / 2, softness=hi - lo,
                 min_area=min_area, exclude_border=True).run(image)
    if not r.success:
        raise CalibrationError(r.message)
    # Elip đặc: diện tích = π/4 · trục dài · trục ngắn. Chữ, vạch, vết xước lệch xa tỉ số này.
    ok = [b for b in r["blobs"] if b["holes"] == 0 and b["minor"] > 0.4 * b["major"]
          and 0.88 < b["area"] / (np.pi / 4 * b["major"] * b["minor"]) < 1.06]
    if len(ok) < 6:
        raise CalibrationError(f"Chỉ thấy {len(ok)} chấm tròn: kiểm tra ảnh có tấm mẫu, đủ sáng và đủ nét")
    c = np.array([(b["cx"], b["cy"]) for b in ok])
    a = np.array([b["area"] for b in ok])
    # Cỡ chấm phổ biến nhất = cỡ được nhiều chấm khác "đồng ý" nhất (±35 %). Loại hạt bụi và hình tròn lớn.
    same = np.abs(np.log(a[:, None] / a[None, :])) < np.log(1.35)
    typical = a[same.sum(axis=1).argmax()]
    keep = (a > 0.4 * typical) & (a < 4.5 * typical)
    return c[keep], a[keep]


# --- 2. Ghép vào lưới ------------------------------------------------------------------------------
def _assign(c: np.ndarray, M: np.ndarray, target: DotTarget, radius: int):
    """Dùng phép đổi tạm M (px → số bước lưới) đoán (i, j) của từng chấm; nhận khi gần số nguyên và không xa O quá `radius` bước."""
    g = apply_h(M, c)
    ij = np.rint(g)
    d = np.hypot(*(g - ij).T)
    idx = np.flatnonzero((d < 0.25) & (np.abs(ij).max(axis=1) <= radius) & target.contains(ij))
    best = {}
    for k in idx[np.argsort(d[idx])]:        # hai vết cùng tranh một nút lưới: giữ vết gần hơn
        best.setdefault(tuple(ij[k].astype(int)), k)
    ks = np.array(sorted(best.values()), int)
    return ks, ij[ks]


def _affine(px: np.ndarray, ij: np.ndarray) -> np.ndarray:
    A = np.column_stack([px, np.ones(len(px))])
    return np.vstack([np.linalg.lstsq(A, ij, rcond=None)[0].T, [0, 0, 1.0]])


def match_grid(c: np.ndarray, area: np.ndarray, target: DotTarget = A4_TARGET) -> tuple[np.ndarray, np.ndarray]:
    """Trả về (tâm px, (i, j)). Bắt đầu từ ba chấm to rồi loang ra từng vòng, mỗi vòng fit lại.

    Vì sao loang chứ không ghép cả lưới một lần: ba chấm chỉ cho phép đổi thẳng (affine). Ảnh nghiêng thì càng xa ba chấm càng sai, đoán
    nhầm sang chấm bên cạnh. Loang từng vòng thì mỗi lần chỉ đoán thêm một bước.
    """
    if len(c) < 6:
        raise CalibrationError(f"Chỉ có {len(c)} chấm, quá ít để nhận ra lưới")
    dist = np.hypot(*(c[:, None] - c[None]).transpose(2, 0, 1))
    near = np.argsort(dist, axis=1)[:, 1:9]
    ratio = area / np.median(area[near], axis=1)               # so với hàng xóm: ảnh nghiêng thì chấm xa nhỏ hơn chấm gần
    want = (target.big_d / target.dot_d) ** 2
    big = np.flatnonzero((ratio > want ** 0.5) & (ratio < want ** 1.6))
    if len(big) < 3:
        raise CalibrationError(f"Cần thấy đủ 3 chấm to, chỉ thấy {len(big)}: tấm mẫu bị che, hoặc không đúng loại tấm")
    if len(big) > 12:
        raise CalibrationError(f"Thấy tới {len(big)} chấm to: ảnh không giống tấm mẫu")
    best, mirrored = None, 0
    for o, x, y in permutations(big, 3):
        ex, ey = (c[x] - c[o]) / target.x_step, (c[y] - c[o]) / target.y_step
        lx, ly = np.hypot(*ex), np.hypot(*ey)
        cross = ex[0] * ey[1] - ex[1] * ey[0]
        if not 0.4 < lx / ly < 2.5 or abs(cross) < 0.3 * lx * ly:
            continue
        M = _affine(c[[o, x, y]], np.array(target.big, float))
        ks, ij = _assign(c, M, target, 3)
        if cross < 0:                        # x sang phải, y xuống dưới thì tích có hướng phải dương
            mirrored = max(mirrored, len(ks))
        elif best is None or len(ks) > len(best[0]):
            best = ks, ij
    n = 0 if best is None else len(best[0])
    if mirrored > max(n, 8):
        raise CalibrationError("Ảnh tấm mẫu bị LẬT GƯƠNG: tắt chế độ lật ảnh của camera rồi chụp lại")
    if n < 8:
        raise CalibrationError("Thấy chấm nhưng không ghép được thành lưới quanh 3 chấm to")
    ks, ij = best
    for radius in range(3, max(target.cols, target.rows) + 1):
        try:
            M = fit_homography(c[ks], ij)
        except CalibrationError:
            M = _affine(c[ks], ij)
        ks, ij = _assign(c, M, target, radius)
    return c[ks], ij


# --- 3. Gộp lại ------------------------------------------------------------------------------------
def detect_target(image: np.ndarray, target: DotTarget = A4_TARGET, pitch: tuple[float, float] | None = None) -> TargetDetection:
    """Tìm tấm mẫu, loại chấm hỏng, bù lệch elip. pitch = bước chấm (ngang, dọc) ĐO ĐƯỢC trên tấm đã in; None = danh nghĩa."""
    px_step, py_step = pitch or (target.pitch, target.pitch)
    if not (0 < px_step < 1e4 and 0 < py_step < 1e4):
        raise CalibrationError("Bước chấm phải là số dương (mm)")
    raw, ij = match_grid(*find_dots(image), target)
    step = np.array([px_step, py_step])
    # Đường kính in ra co giãn cùng tỉ lệ với bước chấm
    shrink = float(np.sqrt(px_step * py_step)) / target.pitch
    dia = np.array([target.big_d if (int(i), int(j)) in target.big else target.dot_d for i, j in ij]) * shrink
    keep = np.ones(len(raw), bool)
    px = raw.copy()
    for _ in range(3):
        H = fit_homography(px[keep], ij[keep] * step)
        px = raw - ellipse_shift(H, ij * step, dia)            # luôn trừ từ số đo gốc, không cộng dồn
        e = np.hypot(*(apply_h(np.linalg.inv(H), ij * step) - px).T)
        # Ngưỡng theo trung vị (không bị vài chấm hỏng kéo lên); sàn 0.3 px để ảnh sạch không bị loại oan
        keep = e < max(0.3, 6 * float(np.median(e)))
    return TargetDetection(px[keep], ij[keep], target.cols * target.rows, int((~keep).sum()), (px_step, py_step), dia[keep])


def calibrate_from_image(image: np.ndarray, target: DotTarget = A4_TARGET, pitch: tuple[float, float] | None = None,
                         model: str = HOMOGRAPHY, source: str = "") -> tuple[Calibration, TargetDetection]:
    """Từ ảnh chụp tấm mẫu ra Calibration. Trả kèm các chấm đã dùng để vẽ / kiểm tra."""
    det = detect_target(image, target, pitch)
    return calibrate(det.px, det.mm, model, (image.shape[1], image.shape[0]), source), det


def warnings(calib: Calibration, det: TargetDetection) -> list[str]:
    """Những điều người dùng nên biết trước khi tin kết quả."""
    out = []
    lo, hi = calib.scale_range()
    max_px = calib.max_mm / ((lo + hi) / 2)
    if max_px > 0.5:
        why = "camera nghiêng, nên dùng homography" if calib.model != HOMOGRAPHY else "ống kính méo hoặc tấm mẫu không phẳng"
        out.append(f"Có chấm lệch tới {max_px:.2f} px: có thể do {why}")
    if len(det.px) < 0.6 * det.n_expected:
        out.append(f"Chỉ dùng được {len(det.px)}/{det.n_expected} chấm: đưa cả tấm vào ảnh, ánh sáng đều hơn")
    if det.n_dropped:
        out.append(f"Đã loại {det.n_dropped} chấm lệch hẳn (bẩn hoặc lóa)")
    return out


def target_graphics(calib: Calibration, det: TargetDetection, exaggerate: float = 100.0) -> list[Graphic]:
    """Dấu + ở từng chấm đã dùng, và vạch sai số PHÓNG ĐẠI (sai số thật cỡ 0.01 px, không phóng thì không thấy)."""
    g = [Graphic("cross", [tuple(map(float, p))], (60, 200, 80)) for p in det.px]
    true_px = calib.to_px(det.mm)
    for p, t in zip(det.px, true_px):
        e = (p - t) * exaggerate
        n = np.hypot(*e)
        if n > 60:                            # sai số lớn: chặn chiều dài để không che cả ảnh
            e *= 60 / n
        g.append(Graphic("polyline", [tuple(map(float, p)), tuple(map(float, p + e))], (255, 80, 80)))
    o, x, y = (calib.to_px([(i * det.pitch[0], j * det.pitch[1])])[0] for i, j in ((0, 0), (3, 0), (0, 2)))
    for tip, color, name in ((x, (255, 170, 40), "x"), (y, (60, 170, 255), "y")):
        g.append(Graphic("polyline", [tuple(map(float, o)), tuple(map(float, tip))], color))
        g.append(Graphic("cross", [tuple(map(float, tip))], color, label=name))
    return g


__all__ = ["A4_TARGET", "DotTarget", "TargetDetection", "calibrate_from_image", "detect_target", "find_dots", "match_grid",
           "target_graphics", "warnings"]
