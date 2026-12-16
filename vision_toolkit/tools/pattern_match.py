"""PatternMatchTool — tìm vị trí một mẫu (template) trong ảnh bằng tương quan chéo chuẩn hóa (NCC).

Tương đương ý tưởng Cognex PatMax/PMAlign ở mức cơ bản nhất: "dạy" (train) một vùng ảnh làm mẫu,
rồi trên ảnh mới tìm chỗ giống mẫu nhất. Buổi 7 làm phần TỊNH TIẾN (x, y) + subpixel; xoay và
kim tự tháp ảnh (pyramid) để chạy nhanh là buổi sau.

Pipeline, mỗi bước là một hàm nhỏ test riêng được:

    mẫu T (h×w) + ảnh tìm I ──ncc_map──────▶ bản đồ điểm S[v, u] ∈ [−1, 1]
                                                (S[v, u] = độ giống khi góc trên-trái mẫu đặt ở (u, v))
                             ──find_peaks────▶ các đỉnh ≥ min_score, cách nhau ≥ min_distance
                             ──subpixel_peak─▶ đỉnh thật nằm giữa các ô lưới: fit mặt bậc hai 3×3

Vì sao NCC mà không SAD/SSD?
    SAD = Σ|I − T|, SSD = Σ(I − T)²: đơn giản, nhanh, nhưng ảnh sáng lên 20 % là điểm sai hẳn.
    NCC trừ trung bình và chia độ lệch chuẩn của CẢ HAI cửa sổ, nên bất biến với I' = a·I + b (a > 0):
    đèn yếu đi, phơi sáng khác, offset sensor khác ⇒ điểm vẫn như cũ. Cái giá: tốn phép tính hơn và
    vùng phẳng (độ lệch chuẩn ≈ 0) không có điểm (chia cho 0).
    Cả ba đều KHÔNG chịu được xoay/đổi tỉ lệ: lệch 5–10° là điểm tụt mạnh. Feature matching (ORB/AKAZE)
    chịu được xoay/tỉ lệ nhưng cần vật nhiều góc cạnh và vị trí kém chính xác hơn → buổi sau.

Quy ước tọa độ như cả toolkit: tâm pixel là số nguyên. Vị trí trả về là TÂM mẫu:
    x = u + (w − 1)/2,  y = v + (h − 1)/2.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..core.roi import ROI
from ..core.tool import Graphic, Tool, ToolResult, draw_graphics

COLOR_MATCH = (60, 200, 80)
COLOR_WEAK = (230, 160, 40)
SUBPIXEL_MODES = ("quad2d", "parabola", "none")


# =====================================================================================================
# Điểm NCC
# =====================================================================================================

def ncc_at(image: np.ndarray, template: np.ndarray, u: int, v: int) -> float:
    """NCC tại MỘT vị trí, viết thẳng theo định nghĩa. Chậm, chỉ để hiểu và để test ncc_map.

        NCC = Σ (I − Ī)(T − T̄) / sqrt( Σ (I − Ī)² · Σ (T − T̄)² )

    Ī là trung bình của cửa sổ ảnh dưới mẫu (không phải cả ảnh). Đây chính là hệ số tương quan
    Pearson giữa hai tập pixel: 1 = giống hệt (sai khác tuyến tính), 0 = không liên quan, −1 = âm bản.
    """
    h, w = template.shape
    a = image[v:v + h, u:u + w].astype(np.float64)
    t = template.astype(np.float64)
    a, t = a - a.mean(), t - t.mean()
    den = np.sqrt((a * a).sum() * (t * t).sum())
    return 0.0 if den == 0 else float((a * t).sum() / den)


def box_sums(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """Tổng của mọi cửa sổ h×w trong a, dùng ảnh tích phân (integral image). Kết quả (H−h+1, W−w+1).

    Ảnh tích phân S[y, x] = tổng mọi pixel ở trên-trái (y, x). Tổng một hình chữ nhật bất kỳ chỉ cần
    4 lần tra bảng: D − B − C + A. Nhờ vậy tổng của MỌI cửa sổ tính trong O(số pixel), không phụ thuộc
    kích thước mẫu (vòng lặp thẳng sẽ là O(số pixel × h × w)).
    """
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.float64)
    s[1:, 1:] = a.cumsum(0).cumsum(1)
    return s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]


def ncc_map(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Bản đồ NCC cho mọi vị trí mẫu nằm trọn trong ảnh. Shape (H − h + 1, W − w + 1), giá trị trong [−1, 1].

    Khai triển tử số: Σ (I − Ī)(T − T̄) = Σ I·(T − T̄)   (vì Σ (T − T̄) = 0 nên số hạng Ī biến mất)
        ⇒ tử số = tương quan của ảnh với mẫu đã trừ trung bình: một phép lọc (cv2.filter2D, tự dùng FFT
          khi mẫu lớn).
    Mẫu số: Σ (I − Ī)² = Σ I² − (Σ I)²/n  ⇒ hai lần box_sums (ảnh tích phân của I và I²).
    Vùng ảnh phẳng (phương sai ≈ 0) cho điểm 0: không có gì để so.
    """
    if template.ndim != 2 or image.ndim != 2:
        raise ValueError("Cần ảnh và mẫu 2D")
    h, w = template.shape
    H, W = image.shape
    if h > H or w > W:
        raise ValueError(f"Mẫu {w}×{h} lớn hơn vùng tìm {W}×{H}")
    n = h * w
    img = image.astype(np.float64)
    t = template.astype(np.float64)
    t = t - t.mean()
    t_energy = float((t * t).sum())
    if t_energy <= 0:
        raise ValueError("Mẫu phẳng (mọi pixel cùng mức xám): không có gì để khớp")

    # filter2D tính tương quan (không lật kernel). anchor=(0, 0): ô (v, u) = Σ t[i, j]·img[v + i, u + j].
    num = cv2.filter2D(img, cv2.CV_64F, t, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    num = num[:H - h + 1, :W - w + 1]
    s1 = box_sums(img, h, w)
    s2 = box_sums(img * img, h, w)
    var = s2 - s1 * s1 / n                       # = Σ (I − Ī)² trong từng cửa sổ
    # Sai số làm tròn của "hiệu hai số lớn" có thể cho var hơi âm hoặc rất nhỏ ở vùng phẳng.
    flat = var <= 1e-9 * np.maximum(s2, 1.0)
    den = np.sqrt(np.where(flat, 1.0, var) * t_energy)
    score = np.where(flat, 0.0, num / den)
    return np.clip(score, -1.0, 1.0)


# =====================================================================================================
# Tìm đỉnh
# =====================================================================================================

def find_peaks(score: np.ndarray, min_score: float, max_results: int,
               min_distance: float) -> list[tuple[int, int, float]]:
    """Các cực đại của bản đồ điểm: (hàng v, cột u, điểm), sắp từ cao xuống thấp.

    Non-maximum suppression kiểu tham lam: lấy đỉnh cao nhất, xóa vùng bán kính min_distance quanh nó
    (đó là "sườn" của cùng một đỉnh, không phải vật khác), lặp lại. min_distance nên ≈ nửa kích thước mẫu:
    hai vật thật không thể chồng lên nhau quá nửa.
    """
    s = score.copy()
    H, W = s.shape
    r = max(int(np.ceil(min_distance)), 1)
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    disk = xx * xx + yy * yy <= min_distance * min_distance
    peaks = []
    while len(peaks) < max_results:
        k = int(np.argmax(s))
        v, u = divmod(k, W)
        best = float(s[v, u])
        if best < min_score:
            break
        peaks.append((v, u, float(score[v, u])))
        y0, y1, x0, x1 = max(v - r, 0), min(v + r + 1, H), max(u - r, 0), min(u + r + 1, W)
        d = disk[y0 - v + r:y1 - v + r, x0 - u + r:x1 - u + r]
        s[y0:y1, x0:x1][d] = -np.inf
    return peaks


def _parabola(m: float, c: float, p: float) -> float:
    den = m - 2 * c + p
    return 0.0 if den >= 0 else float(np.clip((m - p) / (2 * den), -0.5, 0.5))


def subpixel_peak(score: np.ndarray, v: int, u: int, mode: str = "quad2d") -> tuple[float, float]:
    """Độ lệch (du, dv) của đỉnh thật so với ô lưới (u, v), mỗi thành phần trong [−0.5, 0.5].

    "parabola": parabol 3 điểm riêng theo u và theo v (giống Caliper). Nhanh, nhưng bỏ qua tương quan
                chéo: đỉnh hình elip nằm xiên (vật có cạnh chéo) thì ước lượng hơi lệch.
    "quad2d":   fit bình phương tối thiểu mặt f(x, y) = a + bx + cy + dx² + exy + fy² qua 9 ô 3×3,
                đỉnh là chỗ gradient = 0:  [2d e; e 2f]·[x; y] = −[b; c]. Có số hạng xy nên bắt được
                đỉnh xiên. Nếu mặt không phải "chỏm" (ma trận không xác định âm) thì quay về "parabola".
    Ô sát biên bản đồ (thiếu hàng xóm) trả về (0, 0).
    """
    H, W = score.shape
    if mode == "none" or not (0 < v < H - 1 and 0 < u < W - 1):
        return 0.0, 0.0
    z = score[v - 1:v + 2, u - 1:u + 2].astype(np.float64)
    if mode == "quad2d":
        ys, xs = np.mgrid[-1:2, -1:2]
        x, y, f = xs.ravel(), ys.ravel(), z.ravel()
        A = np.stack([np.ones(9), x, y, x * x, x * y, y * y], axis=1)
        a, b, c, d, e, ff = np.linalg.lstsq(A, f, rcond=None)[0]
        hess = np.array([[2 * d, e], [e, 2 * ff]])
        if hess[0, 0] < 0 and np.linalg.det(hess) > 0:          # xác định âm ⇒ có cực đại
            du, dv = np.linalg.solve(hess, [-b, -c])
            if abs(du) <= 1 and abs(dv) <= 1:
                return float(np.clip(du, -0.5, 0.5)), float(np.clip(dv, -0.5, 0.5))
    return _parabola(z[1, 0], z[1, 1], z[1, 2]), _parabola(z[0, 1], z[1, 1], z[2, 1])


# =====================================================================================================
# Tool
# =====================================================================================================

def train_template(image: np.ndarray, roi: ROI) -> np.ndarray:
    """"Dạy" mẫu: cắt vùng bounding box của ROI (đã cắt theo biên ảnh) thành ảnh mẫu, copy để độc lập ảnh gốc.

    Mẫu tốt có nhiều chi tiết theo CẢ HAI hướng (góc, chữ, lỗ). Mẫu chỉ có một cạnh thẳng thì trượt dọc
    cạnh vẫn giống ⇒ đỉnh NCC là một "sống núi" dài, vị trí dọc cạnh không xác định.
    """
    t = roi.crop(image).copy()
    if t.shape[0] < 3 or t.shape[1] < 3:
        raise ValueError("Mẫu phải lớn hơn 3×3 pixel")
    if float(t.std()) == 0.0:
        raise ValueError("Mẫu phẳng (mọi pixel cùng mức xám): không có gì để khớp")
    return t


class PatternMatchTool(Tool):
    """Tìm mẫu trong vùng tìm (ROI; None = cả ảnh). Mẫu phải nằm TRỌN trong bounding box của ROI.

    Tham số
        template      ảnh mẫu 2D (từ train_template). Bắt buộc.
        min_score     điểm NCC tối thiểu để tính là "thấy" (0..1). 0.7 là mức khởi đầu hay dùng.
        max_results   số vật tối đa cần tìm
        min_distance  khoảng cách tối thiểu giữa hai kết quả (px); None = nửa cạnh ngắn của mẫu
        subpixel      "quad2d" (mặc định), "parabola" hoặc "none" (chỉ vị trí nguyên)
        expected_count  nếu đặt: passed = (số kết quả == expected_count). Không đặt: passed = tìm thấy ≥ 1.

    values: count, best_score, matches = [{id, x, y, score, u, v, width, height}], template_size (w, h).
            (x, y) = tâm mẫu tại chỗ khớp, tọa độ ảnh; (u, v) = góc trên-trái, số lẻ được.
    """
    name = "PatternMatch"

    def __init__(self, template: np.ndarray | None = None, min_score: float = 0.7, max_results: int = 1,
                 min_distance: float | None = None, subpixel: str = "quad2d",
                 expected_count: int | None = None):
        if template is None:
            raise ValueError("Chưa có mẫu: train mẫu trước (train_template)")
        template = np.asarray(template)
        if template.ndim != 2 or template.shape[0] < 3 or template.shape[1] < 3:
            raise ValueError("Mẫu phải là ảnh xám 2D, tối thiểu 3×3")
        if not -1.0 <= min_score <= 1.0:
            raise ValueError("min_score phải trong [−1, 1]")
        if max_results < 1:
            raise ValueError("max_results phải ≥ 1")
        if subpixel not in SUBPIXEL_MODES:
            raise ValueError(f"subpixel phải là một trong {SUBPIXEL_MODES}")
        self.template = template
        self.min_score, self.max_results = float(min_score), int(max_results)
        h, w = template.shape
        self.min_distance = float(min_distance) if min_distance else min(h, w) / 2
        self.subpixel, self.expected_count = subpixel, expected_count

    def _process(self, image: np.ndarray, roi: ROI | None) -> ToolResult:
        if roi is not None:
            x0, y0, _, _ = roi.clipped_bbox(image.shape)
            region = roi.crop(image)
        else:
            x0 = y0 = 0
            region = image
        h, w = self.template.shape
        score = ncc_map(region, self.template)

        matches = []
        for k, (v, u, s) in enumerate(find_peaks(score, self.min_score, self.max_results, self.min_distance)):
            du, dv = subpixel_peak(score, v, u, self.subpixel)
            uu, vv = x0 + u + du, y0 + v + dv
            matches.append({"id": k, "x": uu + (w - 1) / 2, "y": vv + (h - 1) / 2, "score": s,
                            "u": uu, "v": vv, "width": w, "height": h})

        best = float(score.max())
        graphics = self._graphics(matches)
        if self.expected_count is not None:
            passed = len(matches) == self.expected_count
        else:
            passed = len(matches) > 0
        msg = ""
        if not matches:
            msg = f"Không thấy mẫu: điểm cao nhất {best:.3f} < min_score {self.min_score:.2f}"
        elif not passed:
            msg = f"Cần {self.expected_count} kết quả, tìm thấy {len(matches)}"
        values = {"count": len(matches), "best_score": best, "matches": matches, "template_size": (w, h),
                  "score_map": score, "score_origin": (x0, y0)}
        return ToolResult(self.name, passed=passed, values=values,
                          points=[(m["x"], m["y"]) for m in matches],
                          graphics=graphics, overlay=draw_graphics(image, graphics), message=msg)

    @staticmethod
    def _graphics(matches: list[dict]) -> list[Graphic]:
        g = []
        for m in matches:
            # Khung mẫu: biên ngoài của pixel, tức lệch nửa pixel so với tâm pixel góc.
            x0, y0 = m["u"] - 0.5, m["v"] - 0.5
            x1, y1 = x0 + m["width"], y0 + m["height"]
            color = COLOR_MATCH if m["score"] >= 0.8 else COLOR_WEAK
            g.append(Graphic("polygon", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], color,
                             label=f"#{m['id']} {m['score']:.3f}"))
            g.append(Graphic("cross", [(m["x"], m["y"])], color))
        return g
