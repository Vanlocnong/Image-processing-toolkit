"""PatternMatchTool — tìm vị trí + GÓC XOAY của một mẫu (template) trong ảnh bằng NCC.

Tương đương ý tưởng Cognex PatMax/PMAlign ở mức cơ bản: "dạy" (train) một vùng ảnh làm mẫu, rồi trên ảnh
mới tìm chỗ giống mẫu nhất. Buổi 7: tịnh tiến (x, y) + subpixel. Buổi 8: thêm GÓC (quét góc với mẫu xoay
có mặt nạ) và KIM TỰ THÁP ẢNH (pyramid, thô → tinh) để quét góc mà vẫn nhanh.

Pipeline một cấp (buổi 7), mỗi bước là một hàm nhỏ test riêng được:

    mẫu T (h×w) + ảnh tìm I ──ncc_map──────▶ bản đồ điểm S[v, u] ∈ [−1, 1]
                                                (S[v, u] = độ giống khi góc trên-trái mẫu đặt ở (u, v))
                             ──find_peaks────▶ các đỉnh ≥ min_score, cách nhau ≥ min_distance
                             ──subpixel_peak─▶ đỉnh thật nằm giữa các ô lưới: fit mặt bậc hai 3×3

Pipeline có xoay + pyramid (buổi 8):

    cấp 0 (ảnh gốc) ─pyr_down─▶ cấp 1 (½) ─pyr_down─▶ … ─▶ cấp L (đỉnh, nhỏ nhất)
    1. Ở cấp đỉnh: quét MỌI góc trong [angle_min, angle_max], bước thô δ_L; mỗi góc một mẫu xoay + mặt nạ
       (rotate_template) ⇒ bản đồ NCC; lấy max theo góc ⇒ ứng viên (x, y, góc).
    2. Đi xuống từng cấp: nhân đôi tọa độ, chỉ thử 3 góc quanh góc cũ (bước δ giảm một nửa) trong cửa sổ
       ±3 px quanh vị trí dự đoán ⇒ rất rẻ.
    3. Ở cấp 0: parabol theo góc (subpixel góc), vẽ lại mẫu ở góc đó, quad2d ⇒ (x, y) subpixel.

Vì sao NCC mà không SAD/SSD?
    SAD = Σ|I − T|, SSD = Σ(I − T)²: đơn giản, nhanh, nhưng ảnh sáng lên 20 % là điểm sai hẳn.
    NCC trừ trung bình và chia độ lệch chuẩn của CẢ HAI cửa sổ, nên bất biến với I' = a·I + b (a > 0).
    Cái giá: tốn phép tính hơn và vùng phẳng (độ lệch chuẩn ≈ 0) không có điểm (chia cho 0).

Vì sao quét góc (angle sweep) mà chưa dùng feature (ORB/AKAZE)?
    Quét góc: dùng lại nguyên NCC (chính xác subpixel, chịu được mẫu ít góc cạnh, đèn thay đổi), chi phí
    tỉ lệ với số góc ⇒ cần pyramid. Feature: không cần quét, chịu cả đổi tỉ lệ, nhưng cần vật nhiều điểm
    góc rõ, vị trí kém chính xác hơn (~0.3–1 px) và hay "nhảy" khi đèn đổi. Hai cách bổ sung nhau:
    feature để tìm thô khi vật xoay/tỉ lệ tùy ý, NCC để chốt chính xác. Đổi tỉ lệ (scale) chưa làm.

Quy ước tọa độ như cả toolkit: tâm pixel là số nguyên. Vị trí trả về là TÂM mẫu (điểm (w−1)/2, (h−1)/2 của
mẫu lúc train). Góc như RotatedRectROI: angle > 0 = vật quay THUẬN chiều kim đồng hồ trên màn hình.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..core.params import Param
from ..core.roi import ROI, bilinear
from ..core.terminals import NUMBER, PASSED, POSE, Terminal
from ..core.tool import Graphic, Tool, ToolResult, decode_image, draw_graphics, encode_image
from ..core.transform import Transform2D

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


def ncc_map(image: np.ndarray, template: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Bản đồ NCC cho mọi vị trí mẫu nằm trọn trong ảnh. Shape (H − h + 1, W − w + 1), giá trị trong [−1, 1].

    Khai triển tử số: Σ (I − Ī)(T − T̄) = Σ I·(T − T̄)   (vì Σ (T − T̄) = 0 nên số hạng Ī biến mất)
        ⇒ tử số = tương quan của ảnh với mẫu đã trừ trung bình: một phép lọc (cv2.filter2D, tự dùng FFT
          khi mẫu lớn).
    Mẫu số: Σ (I − Ī)² = Σ I² − (Σ I)²/n  ⇒ hai lần box_sums (ảnh tích phân của I và I²).
    Vùng ảnh phẳng (phương sai ≈ 0) cho điểm 0: không có gì để so.

    mask (buổi 8): mảng bool cùng cỡ mẫu, chỉ pixel True mới tham gia (mẫu xoay có 4 góc "trống").
        Mọi tổng Σ chỉ chạy trên mặt nạ M:  Σ M·I, Σ M·I² không còn là tổng hình chữ nhật ⇒ không dùng
        ảnh tích phân được nữa, thay bằng 2 phép lọc với kernel M. mask toàn True cho cùng kết quả.
    """
    if template.ndim != 2 or image.ndim != 2:
        raise ValueError("Cần ảnh và mẫu 2D")
    h, w = template.shape
    H, W = image.shape
    if h > H or w > W:
        raise ValueError(f"Mẫu {w}×{h} lớn hơn vùng tìm {W}×{H}")
    img = image.astype(np.float64)
    if mask is not None:
        mask = np.asarray(mask, bool)
        if mask.shape != template.shape:
            raise ValueError("mask phải cùng cỡ mẫu")
        if mask.all():
            mask = None
    if mask is None:
        m = None
        n = h * w
        t = template.astype(np.float64)
        t = t - t.mean()
    else:
        m = mask.astype(np.float64)
        n = float(m.sum())
        t = template.astype(np.float64)
        t = (t - (t * m).sum() / n) * m                       # trừ trung bình TRÊN mặt nạ, ngoài mặt nạ = 0
    t_energy = float((t * t).sum())
    if t_energy <= 0:
        raise ValueError("Mẫu phẳng (mọi pixel cùng mức xám): không có gì để khớp")

    def corr(a, k):
        # filter2D tính tương quan (không lật kernel). anchor=(0, 0): ô (v, u) = Σ k[i, j]·a[v + i, u + j].
        return cv2.filter2D(a, cv2.CV_64F, k, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)[:H - h + 1, :W - w + 1]

    num = corr(img, t)
    if m is None:
        s1 = box_sums(img, h, w)
        s2 = box_sums(img * img, h, w)
    else:
        s1, s2 = corr(img, m), corr(img * img, m)
    var = s2 - s1 * s1 / n                       # = Σ (I − Ī)² trong từng cửa sổ
    # Sai số làm tròn của "hiệu hai số lớn" có thể cho var hơi âm hoặc rất nhỏ ở vùng phẳng.
    flat = var <= 1e-9 * np.maximum(np.abs(s2), 1.0)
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
# Kim tự tháp ảnh (pyramid) — buổi 8
# =====================================================================================================

_PYR_KERNEL = np.array([1, 4, 6, 4, 1], np.float64) / 16


def pyr_down(image: np.ndarray) -> np.ndarray:
    """Giảm nửa kích thước: lọc Gauss 5×5 rồi lấy pixel chẵn (giống cv2.pyrDown). Trả float64.

    Vì sao phải lọc trước khi bỏ pixel? Bỏ 1/2 số pixel = lấy mẫu thưa đi 2 lần ⇒ chi tiết nhỏ hơn 2 px
    (tần số cao hơn Nyquist mới) bị "gập" thành hoa văn giả (aliasing, như moiré khi chụp màn hình).
    Lọc thấp qua trước để xóa chúng. Kernel [1 4 6 4 1]/16 là xấp xỉ Gauss σ ≈ 1, tách được theo hàng/cột.

    Quy ước tọa độ: pixel k ở cấp mới = pixel 2k ở cấp cũ ⇒ x_cũ = 2·x_mới (cùng gốc tâm pixel 0).
    Cỡ mới: ((H + 1) // 2, (W + 1) // 2). Biên: phản xạ (BORDER_REFLECT_101) như OpenCV.
    """
    a = image.astype(np.float64)
    k = _PYR_KERNEL
    a = cv2.sepFilter2D(a, cv2.CV_64F, k, k, borderType=cv2.BORDER_REFLECT_101)
    return a[::2, ::2].copy()


def build_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    """[cấp 0 (ảnh gốc, float64), cấp 1, …, cấp levels−1]. Mỗi cấp nhỏ đi 2 lần mỗi chiều ⇒ ít pixel 4 lần."""
    pyr = [image.astype(np.float64)]
    for _ in range(levels - 1):
        pyr.append(pyr_down(pyr[-1]))
    return pyr


MIN_TOP_SIZE = 12        # cạnh ngắn của mẫu ở cấp đỉnh không nhỏ hơn số này (px)
MAX_LEVELS = 5


def auto_levels(template_shape: tuple[int, int], region_shape: tuple[int, int] | None = None) -> int:
    """Số cấp pyramid tự chọn: giảm đến khi cạnh ngắn của mẫu còn ≥ MIN_TOP_SIZE px (tối đa MAX_LEVELS).

    Mẫu quá nhỏ ở cấp đỉnh (vd 5×5) mất hết chi tiết ⇒ chỗ nào cũng "hơi giống" ⇒ chọn sai ứng viên, các
    cấp dưới không cứu được (chỉ tìm quanh ứng viên). Ít cấp quá thì chậm. 12 px là thỏa hiệp hay dùng.
    """
    h, w = template_shape
    n = 1
    while n < MAX_LEVELS and min(h, w) / 2 ** n >= MIN_TOP_SIZE:
        if region_shape is not None and min(region_shape) / 2 ** n < min(h, w) / 2 ** n + 4:
            break
        n += 1
    return n


def angle_step_for(template_shape: tuple[int, int], level: int = 0) -> float:
    """Bước góc (độ) để góc mẫu chỉ lệch tối đa ~1 px giữa hai góc quét liền nhau, ở cấp `level`.

    Xoay mẫu một góc δ (rad) quanh tâm ⇒ điểm xa tâm nhất (bán kính r = nửa đường chéo) dịch r·δ px.
    Muốn dịch ≤ 1 px ⇒ δ = 1/r. Ở cấp L mẫu nhỏ đi 2^L lần ⇒ r nhỏ đi ⇒ bước góc được phép LỚN hơn.
    Đó là chỗ pyramid lợi gấp đôi: ít pixel hơn VÀ ít góc phải thử hơn.
    """
    h, w = template_shape
    r = 0.5 * np.hypot(w - 1, h - 1) / 2 ** level
    return float(np.degrees(1.0 / max(r, 1.0)))


# =====================================================================================================
# Mẫu xoay có mặt nạ — buổi 8
# =====================================================================================================

def _rot(angle_deg: float) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def canvas_for(template_shape: tuple[int, int], center: tuple[float, float], angles) -> tuple[int, int, float, float]:
    """Khung (W', H') đủ chứa mẫu xoay ở MỌI góc trong `angles`, và tâm (cx', cy') của mẫu trên khung.

    cx' giữ nguyên phần lẻ của cx (chỉ cộng số nguyên) ⇒ ở góc 0, pixel mẫu rơi ĐÚNG tâm pixel của khung,
    không phải nội suy (nội suy = làm mờ nhẹ). Dùng chung một khung cho mọi góc ⇒ mọi bản đồ NCC cùng cỡ,
    xếp chồng rồi lấy max theo góc được.
    """
    h, w = template_shape
    cx, cy = center
    corners = np.array([[0 - cx, 0 - cy], [w - 1 - cx, 0 - cy], [w - 1 - cx, h - 1 - cy], [0 - cx, h - 1 - cy]]).T
    ex0 = ey0 = ex1 = ey1 = 0.0
    for a in angles:
        p = _rot(a) @ corners
        ex0, ex1 = min(ex0, p[0].min()), max(ex1, p[0].max())
        ey0, ey1 = min(ey0, p[1].min()), max(ey1, p[1].max())
    kx = max(0, int(np.ceil(-ex0 - cx - 1e-9)))
    ky = max(0, int(np.ceil(-ey0 - cy - 1e-9)))
    ccx, ccy = cx + kx, cy + ky
    W = int(np.ceil(ccx + ex1 - 1e-9)) + 1
    H = int(np.ceil(ccy + ey1 - 1e-9)) + 1
    return W, H, ccx, ccy


def rotate_template(template: np.ndarray, angle_deg: float, center: tuple[float, float] | None = None,
                    canvas: tuple[int, int, float, float] | None = None,
                    margin: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Mẫu xoay angle_deg quanh `center` (mặc định tâm mẫu) ⇒ (ảnh float64, mặt nạ bool) trên khung `canvas`.

    Ánh xạ NGƯỢC: với mỗi pixel đích p' của khung, hỏi "nó đến từ đâu trong mẫu gốc?":
        p = R(−a)·(p' − c') + c       (R(a) xoay thuận chiều kim đồng hồ trên màn hình vì trục y hướng xuống)
    rồi nội suy song tuyến tại p. Pixel đích nào rơi ra ngoài mẫu gốc ⇒ mặt nạ False (4 góc trống).
    Ánh xạ xuôi (đẩy từng pixel gốc tới chỗ mới) sẽ để lại lỗ thủng vì pixel đích không trúng lưới.

    margin: thu hẹp vùng hợp lệ vào trong (px). Ở cấp pyramid ≥ 1, viền mẫu bị bộ lọc pyr_down "phản xạ"
    (không có hàng xóm thật như trong ảnh tìm) nên bỏ 1 px viền để không so phần bị bẩn đó.
    """
    t = np.asarray(template, np.float64)
    h, w = t.shape
    if center is None:
        center = ((w - 1) / 2, (h - 1) / 2)
    if canvas is None:
        canvas = canvas_for(t.shape, center, [angle_deg])
    W, H, ccx, ccy = canvas
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    R = _rot(-angle_deg)
    dx, dy = xx - ccx, yy - ccy
    sx = R[0, 0] * dx + R[0, 1] * dy + center[0]
    sy = R[1, 0] * dx + R[1, 1] * dy + center[1]
    eps = 1e-6
    lo = margin - eps
    mask = (sx >= lo) & (sx <= w - 1 - lo) & (sy >= lo) & (sy <= h - 1 - lo)
    out = np.zeros((H, W), np.float64)
    if mask.any():
        out[mask] = bilinear(t, np.clip(sx[mask], 0, w - 1), np.clip(sy[mask], 0, h - 1))
    return out, mask


def sweep_angles(angle_min: float, angle_max: float, step: float) -> np.ndarray:
    """Các góc cách đều từ angle_min tới angle_max, bước ≤ step. Đủ 360° thì không lặp góc đầu/cuối."""
    span = angle_max - angle_min
    if span <= 0:
        return np.array([float(angle_min)])
    if span >= 360 - 1e-9:
        n = int(np.ceil(360 / step))
        return angle_min + np.arange(n) * 360.0 / n
    n = int(np.ceil(span / step)) + 1
    return np.linspace(angle_min, angle_max, max(n, 2))


# =====================================================================================================
# Tool
# =====================================================================================================

def train_template(image: np.ndarray, roi: ROI) -> np.ndarray:
    """"Dạy" mẫu: cắt vùng bounding box của ROI (đã cắt theo biên ảnh) thành ảnh mẫu, copy để độc lập ảnh gốc.

    Mẫu tốt có nhiều chi tiết theo CẢ HAI hướng (góc, chữ, lỗ). Mẫu chỉ có một cạnh thẳng thì trượt dọc
    cạnh vẫn giống ⇒ đỉnh NCC là một "sống núi" dài, vị trí dọc cạnh không xác định.
    Mẫu tròn đối xứng (vòng đệm) thì góc không xác định: xoay bao nhiêu cũng giống.
    """
    t = roi.crop(image).copy()
    if t.shape[0] < 3 or t.shape[1] < 3:
        raise ValueError("Mẫu phải lớn hơn 3×3 pixel")
    if float(t.std()) == 0.0:
        raise ValueError("Mẫu phẳng (mọi pixel cùng mức xám): không có gì để khớp")
    return t


@dataclass
class _Level:
    """Dữ liệu mẫu đã chuẩn bị cho một cấp pyramid."""
    template: np.ndarray
    center: tuple[float, float]
    step: float                      # bước góc (độ) ở cấp này
    margin: float


def peak_value(score: np.ndarray, v: int, u: int) -> float:
    """Điểm tại đỉnh THẬT (giữa các ô lưới): fit mặt bậc hai 3×3 như subpixel_peak "quad2d", đọc giá trị ở đỉnh.

    Dùng khi so điểm giữa các góc: điểm nguyên S[v, u] thấp hơn đỉnh thật một lượng phụ thuộc phần lẻ vị
    trí (lệch 0.5 px có thể mất 0.01–0.02), đủ để kéo lệch parabol theo góc vài phần mười độ.
    """
    H, W = score.shape
    if not (0 < v < H - 1 and 0 < u < W - 1):
        return float(score[v, u])
    z = score[v - 1:v + 2, u - 1:u + 2].astype(np.float64).ravel()
    ys, xs = np.mgrid[-1:2, -1:2]
    x, y = xs.ravel(), ys.ravel()
    A = np.stack([np.ones(9), x, y, x * x, x * y, y * y], axis=1)
    a, b, c, d, e, f = np.linalg.lstsq(A, z, rcond=None)[0]
    du, dv = subpixel_peak(score, v, u, "quad2d")
    return float(max(a + b * du + c * dv + d * du * du + e * du * dv + f * dv * dv, score[v, u]))


def _local_best(img: np.ndarray, tpl: np.ndarray, mask: np.ndarray, ccx: float, ccy: float,
                x: float, y: float, radius: int):
    """NCC trong cửa sổ nhỏ: tâm mẫu đặt quanh (x, y) ± radius px. Trả (score_map, u0, v0) hoặc None.

    (u0, v0) = góc trên-trái (trong img) ứng với ô [0, 0] của score_map.
    """
    H, W = img.shape
    h, w = tpl.shape
    u_c, v_c = int(round(x - ccx)), int(round(y - ccy))
    u0, v0 = max(u_c - radius, 0), max(v_c - radius, 0)
    u1, v1 = min(u_c + radius, W - w), min(v_c + radius, H - h)
    if u1 < u0 or v1 < v0:
        return None
    sub = img[v0:v1 + h, u0:u1 + w]
    return ncc_map(sub, tpl, mask), u0, v0


class PatternMatchTool(Tool):
    """Tìm mẫu (vị trí + góc) trong vùng tìm (ROI; None = cả ảnh).

    Tham số
        template      ảnh mẫu 2D (từ train_template). Bắt buộc.
        min_score     điểm NCC tối thiểu để tính là "thấy" (0..1). 0.7 là mức khởi đầu hay dùng.
        max_results   số vật tối đa cần tìm
        min_distance  khoảng cách tối thiểu giữa hai kết quả (px); None = nửa cạnh ngắn của mẫu
        subpixel      "quad2d" (mặc định), "parabola" hoặc "none" (chỉ vị trí nguyên, góc theo lưới)
        expected_count  nếu đặt: passed = (số kết quả == expected_count). Không đặt: passed = tìm thấy ≥ 1.
        angle_min, angle_max  khoảng góc tìm (độ), mặc định 0..0 (không xoay, như buổi 7).
                      −180..180 = mọi hướng. Khoảng càng rộng càng chậm (tỉ lệ thuận số góc).
        levels        số cấp pyramid; None = tự chọn (auto_levels), 1 = không dùng pyramid (quét đủ ở ảnh gốc).
        smooth_sigma  làm mờ Gauss σ (px) CẢ ảnh tìm lẫn mẫu trước khi so; 0 = tắt. Mặc định 1.0.
                      Vì sao? Mẫu xoay phải nội suy ⇒ bị mờ một lượng phụ thuộc góc (0° không mờ, 45° mờ
                      nhất) và phụ thuộc phần lẻ vị trí; ảnh thật thì không. Độ mờ "lệch" đó kéo lệch đỉnh NCC
                      theo góc (đo được: rms 0.16°, max 0.37° trên camera.png). Làm mờ cả hai với σ ≈ 1 thì
                      mờ do nội suy trở nên nhỏ so với mờ chung ⇒ rms 0.02°. Vị trí (x, y) gần như không đổi.

    values: count, best_score, matches = [{id, x, y, angle, score, u, v, width, height, corners}],
            template_size (w, h), levels, angle_steps (bước góc mỗi cấp), n_angles_top (số góc quét ở cấp đỉnh).
            (x, y) = tâm mẫu tại chỗ khớp, tọa độ ảnh; angle (độ, > 0 = thuận kim đồng hồ);
            (u, v) = x − (w−1)/2, y − (h−1)/2; corners = 4 góc khung mẫu (biên ngoài pixel) đã xoay.
    """
    name = "PatternMatch"
    OUTPUTS = (Terminal("pose", POSE, "Tư thế", tip="Vị trí và góc của kết quả tốt nhất"),
               Terminal("best_score", NUMBER, tip="Điểm khớp cao nhất, 1 = giống hệt mẫu"),
               Terminal("count", NUMBER, tip="Số kết quả tìm được"), PASSED)
    REFINE_RADIUS = 3          # px, cửa sổ tìm quanh vị trí dự đoán khi xuống một cấp
    COARSE_MARGIN = 0.15       # ngưỡng ứng viên ở cấp đỉnh = min_score − 0.15 (cấp thô điểm hơi thấp hơn)

    PARAMS = (
        Param("min_score", "float", 0.7, label="Điểm tối thiểu", minimum=-1, maximum=1, step=0.05, decimals=3,
              tooltip="NCC ∈ [−1, 1]; 1 = giống hệt (sai khác sáng/tối tuyến tính vẫn = 1)"),
        Param("max_results", "int", 1, label="Số kết quả tối đa", minimum=1, maximum=1000),
        Param("min_distance", "float", None, label="Khoảng cách tối thiểu (px)", minimum=0, maximum=1e5,
              decimals=1, optional=True, none_text="Tự động",
              tooltip="Giữa hai kết quả. 0 = tự động (nửa cạnh ngắn của mẫu)"),
        Param("subpixel", "choice", "quad2d", label="Subpixel", choices=SUBPIXEL_MODES,
              tooltip="quad2d: mặt bậc hai 3×3 · parabola: parabol riêng x, y · none: vị trí nguyên"),
        Param("expected_count", "int", None, label="Số kết quả mong đợi", minimum=-1, maximum=1000, optional=True,
              tooltip="-1 = không kiểm (PASS khi thấy ≥ 1)"),
        Param("angle_min", "float", 0.0, label="Góc nhỏ nhất (°)", minimum=-360, maximum=360, step=5, decimals=1,
              tooltip="Khoảng góc tìm. 0..0 = không xoay (nhanh nhất). −180..180 = mọi hướng"),
        Param("angle_max", "float", 0.0, label="Góc lớn nhất (°)", minimum=-360, maximum=360, step=5, decimals=1,
              tooltip="> 0 = vật quay thuận chiều kim đồng hồ so với lúc train"),
        Param("levels", "int", None, label="Số cấp pyramid", minimum=0, maximum=MAX_LEVELS, optional=True,
              none_text="Tự động",
              tooltip="0 = tự chọn (mẫu ở cấp đỉnh còn ≥ 12 px) · 1 = không dùng pyramid (chậm, để so sánh)"),
        Param("smooth_sigma", "float", 1.0, label="Làm mờ σ (px)", minimum=0, maximum=5, step=0.25,
              tooltip="Làm mờ cả ảnh và mẫu trước khi so: giảm lệch góc do nội suy mẫu xoay. 0 = tắt"),
    )

    def __init__(self, template: np.ndarray | None = None, **params):
        """template không phải "tham số" (không chỉnh bằng ô số được) mà là dữ liệu đã DẠY: truyền riêng."""
        if template is None:
            raise ValueError("Chưa có mẫu: train mẫu trước (train_template)")
        template = np.asarray(template)
        if template.ndim != 2 or template.shape[0] < 3 or template.shape[1] < 3:
            raise ValueError("Mẫu phải là ảnh xám 2D, tối thiểu 3×3")
        self.template = template
        super().__init__(**params)

    def _configure(self):
        if self.angle_max < self.angle_min:
            raise ValueError("angle_max phải ≥ angle_min")
        h, w = self.template.shape
        # Giá trị DÙNG khi chạy (suy ra), tách khỏi tham số min_distance để get_params() vẫn trả None = "tự động".
        self._min_distance = self.min_distance if self.min_distance else min(h, w) / 2
        self.rotates = self.angle_max > self.angle_min
        self.full_circle = self.angle_max - self.angle_min >= 360 - 1e-9

    def _get_state(self) -> dict:
        return {"template": encode_image(self.template)}

    @classmethod
    def _from_parts(cls, params, state):
        if "template" not in state:
            raise ValueError("File thiếu mẫu (state.template) của PatternMatch")
        return cls(template=decode_image(state["template"]), **params)

    # ---------------------------------------------------------------------------------------------
    def _prepare(self, n_levels: int) -> list[_Level]:
        """Mẫu ở từng cấp: pyr_down liên tiếp; tâm mẫu cấp L = tâm cấp 0 / 2^L (cùng quy ước pyr_down)."""
        h, w = self.template.shape
        c0 = ((w - 1) / 2, (h - 1) / 2)
        # Viền mẫu bị bộ lọc "phản xạ" (không có hàng xóm thật): bỏ đi khỏi mặt nạ.
        #   làm mờ σ (kernel bán kính 3σ) ⇒ viền 3σ ở cấp 0; mỗi cấp pyramid thêm ~1 px (kernel 5 tap) rồi chia đôi.
        edge = float(np.ceil(3 * self.smooth_sigma))
        out = []
        for L, t in enumerate(build_pyramid(self._smooth(self.template), n_levels)):
            step = angle_step_for((h, w), L)
            margin = edge / 2 ** L + (1.0 if L > 0 else 0.0)
            out.append(_Level(t, (c0[0] / 2 ** L, c0[1] / 2 ** L), step, margin))
        return out

    def _smooth(self, a: np.ndarray) -> np.ndarray:
        a = a.astype(np.float64)
        if self.smooth_sigma <= 0:
            return a
        k = 2 * int(np.ceil(3 * self.smooth_sigma)) + 1        # cắt ở ±3σ (đuôi ngoài đó < 0.3 %)
        return cv2.GaussianBlur(a, (k, k), self.smooth_sigma, borderType=cv2.BORDER_REFLECT_101)

    def _render(self, lv: _Level, angle: float, canvas=None):
        t, m = rotate_template(lv.template, angle, lv.center, canvas, lv.margin)
        return t, m, canvas if canvas is not None else canvas_for(lv.template.shape, lv.center, [angle])

    def _process(self, image: np.ndarray, roi: ROI | None) -> ToolResult:
        if roi is not None:
            x0, y0, _, _ = roi.clipped_bbox(image.shape)
            region = roi.crop(image)
        else:
            x0 = y0 = 0
            region = image
        h, w = self.template.shape
        if h > region.shape[0] or w > region.shape[1]:
            raise ValueError(f"Mẫu {w}×{h} lớn hơn vùng tìm {region.shape[1]}×{region.shape[0]}")
        n_levels = self.levels or auto_levels((h, w), region.shape)
        tpls = self._prepare(n_levels)
        pyr = build_pyramid(self._smooth(region), n_levels)
        top = n_levels - 1

        # ---- 1. cấp đỉnh: quét mọi góc, xếp chồng bản đồ, max theo góc --------------------------
        lv = tpls[top]
        angles = sweep_angles(self.angle_min, self.angle_max, lv.step) if self.rotates else np.array([self.angle_min])
        canvas = canvas_for(lv.template.shape, lv.center, angles)
        if canvas[0] > pyr[top].shape[1] or canvas[1] > pyr[top].shape[0]:
            raise ValueError(f"Mẫu xoay (khung {canvas[0]}×{canvas[1]} ở cấp {top}) lớn hơn vùng tìm: "
                             "vẽ ROI tìm rộng hơn")
        best_map = None
        for k, a in enumerate(angles):
            t, m, _ = self._render(lv, a, canvas)
            S = ncc_map(pyr[top], t, m)
            if best_map is None:
                best_map, best_idx = S, np.zeros(S.shape, np.int32)
            else:
                better = S > best_map
                best_map = np.where(better, S, best_map)
                best_idx[better] = k
        coarse_thr = self.min_score - self.COARSE_MARGIN if n_levels > 1 else self.min_score
        n_cand = self.max_results if n_levels == 1 else 3 * self.max_results + 3
        peaks = find_peaks(best_map, coarse_thr, n_cand, max(self._min_distance / 2 ** top, 1.0))
        cands = [(u + canvas[2], v + canvas[3], float(angles[best_idx[v, u]]), s) for v, u, s in peaks]

        # ---- 2. đi xuống từng cấp: 3 góc × cửa sổ nhỏ quanh vị trí dự đoán --------------------
        for L in range(top - 1, -1, -1):
            lv = tpls[L]
            refined = []
            for (x, y, a, _) in cands:
                x, y = 2 * x, 2 * y
                trial = sorted({self._clamp(a - lv.step), a, self._clamp(a + lv.step)}) if self.rotates else (a,)
                best = None
                for aa in trial:
                    t, m, cv = self._render(lv, aa)
                    got = _local_best(pyr[L], t, m, cv[2], cv[3], x, y, self.REFINE_RADIUS)
                    if got is None:
                        continue
                    S, u0, v0 = got
                    v, u = divmod(int(np.argmax(S)), S.shape[1])
                    if best is None or S[v, u] > best[3]:
                        best = (u0 + u + cv[2], v0 + v + cv[3], aa, float(S[v, u]))
                if best is not None:
                    refined.append(best)
            cands = refined

        # ---- 3. cấp 0: subpixel góc + vị trí -------------------------------------------------
        lv = tpls[0]
        final = []
        for (x, y, a, _) in cands:
            got = self._fine(pyr[0], lv, a, x, y)
            if got is None:
                continue
            if self.rotates and self.subpixel != "none":
                # Leo đồi theo góc: đo 3 góc a − δ, a, a + δ; nếu đầu mút cao nhất thì dời sang đó và đo lại.
                # Khi giữa cao nhất: đỉnh thật trong (a − δ, a + δ) ⇒ parabol 3 điểm cho góc subpixel.
                cache = {0: got}
                k = 0
                kmin = int(np.floor((self.angle_min - a) / lv.step)) if not self.full_circle else -10
                kmax = int(np.ceil((self.angle_max - a) / lv.step)) if not self.full_circle else 10
                for _ in range(6):
                    for j in (k - 1, k + 1):
                        if j not in cache:
                            cache[j] = self._fine(pyr[0], lv, self._clamp(a + j * lv.step), x, y)
                    sc = [-2.0 if cache[j] is None else cache[j][2] for j in (k - 1, k, k + 1)]
                    if sc[1] >= sc[0] and sc[1] >= sc[2]:
                        break
                    nk = k - 1 if sc[0] > sc[2] else k + 1
                    if not kmin <= nk <= kmax:                  # chạm biên khoảng góc: dừng ở biên
                        break
                    k = nk
                off = _parabola(*sc) if sc[1] >= max(sc[0], sc[2]) else 0.0
                a = self._clamp(a + (k + off) * lv.step)
                got = self._fine(pyr[0], lv, a, x, y)
                if got is None:
                    continue
            final.append((got[0], got[1], a, got[3]))

        # ---- gộp trùng (hai ứng viên hội tụ về cùng vật), lọc min_score ---------------------
        final.sort(key=lambda m: -m[3])
        kept = []
        for f in final:
            if all(np.hypot(f[0] - k[0], f[1] - k[1]) >= self._min_distance for k in kept):
                kept.append(f)
        best_score = kept[0][3] if kept else (float(best_map.max()) if best_map.size else -1.0)
        kept = [k for k in kept if k[3] >= self.min_score][:self.max_results]

        matches = []
        for k, (x, y, a, s) in enumerate(kept):
            X, Y = x0 + x, y0 + y
            matches.append({"id": k, "x": X, "y": Y, "angle": a, "score": s,
                            "u": X - (w - 1) / 2, "v": Y - (h - 1) / 2, "width": w, "height": h,
                            "corners": self._corners(X, Y, a, w, h)})

        graphics = self._graphics(matches)
        if self.expected_count is not None:
            passed = len(matches) == self.expected_count
        else:
            passed = len(matches) > 0
        msg = ""
        if not matches:
            msg = f"Không thấy mẫu: điểm cao nhất {best_score:.3f} < min_score {self.min_score:.2f}"
        elif not passed:
            msg = f"Cần {self.expected_count} kết quả, tìm thấy {len(matches)}"
        values = {"count": len(matches), "best_score": best_score, "matches": matches, "template_size": (w, h),
                  "levels": n_levels, "angle_steps": [lv.step for lv in tpls],
                  "n_angles_top": len(angles)}
        pose = Transform2D(matches[0]["x"], matches[0]["y"], matches[0]["angle"]) if matches else None
        return ToolResult(self.name, passed=passed, values=values,
                          points=[(m["x"], m["y"]) for m in matches], pose=pose,
                          graphics=graphics, overlay=draw_graphics(image, graphics), message=msg)

    def _clamp(self, a: float) -> float:
        """Giữ góc trong [angle_min, angle_max]; đủ 360° thì quấn về (−180, 180]."""
        if self.full_circle:
            return float(-((-a + 180) % 360 - 180))
        return float(min(max(a, self.angle_min), self.angle_max))

    def _fine(self, img: np.ndarray, lv: _Level, angle: float, x: float, y: float):
        """Ở góc `angle`: tìm đỉnh NCC quanh (x, y) và trả (x_sub, y_sub, điểm_đỉnh_nội_suy, điểm_nguyên).

        Cửa sổ ±2 px; nếu max rơi đúng mép cửa sổ (đỉnh thật có thể ở ngoài) thì dời cửa sổ về đó, tối đa 3 lần.
        Đủ 3×3 quanh đỉnh thì mới tính subpixel được.
        """
        t, m, cv = self._render(lv, angle)
        for _ in range(3):
            got = _local_best(img, t, m, cv[2], cv[3], x, y, 2)
            if got is None:
                return None
            S, u0, v0 = got
            v, u = divmod(int(np.argmax(S)), S.shape[1])
            x, y = u0 + u + cv[2], v0 + v + cv[3]
            if 0 < v < S.shape[0] - 1 and 0 < u < S.shape[1] - 1:
                break
        du, dv = subpixel_peak(S, v, u, self.subpixel)
        val = peak_value(S, v, u) if self.subpixel != "none" else float(S[v, u])
        return x + du, y + dv, val, float(S[v, u])

    @staticmethod
    def _corners(x: float, y: float, angle: float, w: int, h: int) -> list[tuple[float, float]]:
        """4 góc khung mẫu (biên ngoài pixel: lệch ½ px so với tâm pixel góc) sau khi xoay quanh tâm (x, y)."""
        hw, hh = w / 2, h / 2
        p = _rot(angle) @ np.array([[-hw, hw, hw, -hw], [-hh, -hh, hh, hh]])
        return [(float(x + p[0, i]), float(y + p[1, i])) for i in range(4)]

    @staticmethod
    def _graphics(matches: list[dict]) -> list[Graphic]:
        g = []
        for m in matches:
            color = COLOR_MATCH if m["score"] >= 0.8 else COLOR_WEAK
            label = (f"#{m['id']} " if len(matches) > 1 else "") + f"điểm {m['score']:.3f}"
            if m["angle"]:
                label += f" · {m['angle']:+.2f}°"
            g.append(Graphic("polygon", m["corners"], color, label=label))
            g.append(Graphic("cross", [(m["x"], m["y"])], color))
            # mũi chỉ hướng trục +x của mẫu: từ tâm tới giữa cạnh phải ⇒ nhìn là biết vật quay bao nhiêu
            (x1, y1), (x2, y2) = m["corners"][1], m["corners"][2]
            g.append(Graphic("polyline", [(m["x"], m["y"]), ((x1 + x2) / 2, (y1 + y2) / 2)], color))
        return g
