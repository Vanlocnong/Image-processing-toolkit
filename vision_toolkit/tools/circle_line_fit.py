"""LineFinder và CircleFinder — tìm đường thẳng / đường tròn bằng N caliper + fit (giống Cognex FindLine/FindCircle).

Hai tầng, cố ý tách riêng:

    Tầng 1  hàm fit thuần NumPy: nhận mảng điểm (N, 2) tọa độ ảnh (x, y), không biết gì về ảnh.
            fit_line_tls, fit_circle_kasa, fit_circle_geometric, fit_circle, ransac
            → test được trên điểm giả lập có ground truth tuyệt đối; Gauge/Fixture sau này gọi lại trực tiếp.

    Tầng 2  Tool: đặt N caliper nhỏ dọc hình học kỳ vọng, gọi CaliperTool có sẵn, gom điểm, fit, đóng gói.

            ROI (RotatedRectROI / AnnulusROI)
                │  chia thành N RotatedRectROI nhỏ (mỗi cái là một caliper)
                ▼
            CaliperTool.run() × N  ──▶  mỗi caliper 1 điểm cạnh subpixel (hoặc không có)
                ▼
            RANSAC (loại ngoại lai: bụi, ba-via, bắt nhầm cạnh)  ──▶  fit LSQ trên inlier
                ▼
            ToolResult: mô hình (đường / tròn), chất lượng (rms, n_used), từng điểm, graphics

Vì sao nhiều caliper nhỏ thay vì một caliper to: nhiễu giảm theo 1/√N, đo được hình dạng (góc, tâm, bán kính),
và lỗi cục bộ chỉ làm hỏng 1–2 điểm, nhận ra được nhờ residual lớn.

Quy ước góc giống RotatedRectROI: đo từ trục +x, trục y ảnh hướng xuống nên góc dương = thuận chiều kim đồng hồ
trên màn hình.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..core.params import Param
from ..core.roi import ROI, AnnulusROI, RectROI, RotatedRectROI
from ..core.terminals import LINE, NUMBER, POINT, Terminal
from ..core.tool import Graphic, Tool, ToolResult, draw_graphics
from ..core.transform import Transform2D
from .caliper import DARK_TO_LIGHT, LIGHT_TO_DARK, POLARITIES, CaliperTool, peak_fit_param

# =====================================================================================================
# Tầng 1: hàm fit thuần NumPy
# =====================================================================================================


@dataclass
class LineFit:
    """Đường thẳng dạng điểm + hướng: P(t) = point + t·direction.

    point       trọng tâm các điểm đã fit (x, y)
    direction   vector đơn vị dọc đường, đã chuẩn hóa để angle_deg nằm trong (−90°, 90°]
    residuals   khoảng cách CÓ DẤU (vuông góc) của từng điểm tới đường, theo pháp tuyến normal
    """
    point: np.ndarray
    direction: np.ndarray
    residuals: np.ndarray
    rms: float

    @property
    def normal(self) -> np.ndarray:
        """Pháp tuyến đơn vị: direction quay +90° (cùng quy ước u → v của RotatedRectROI)."""
        return np.array([-self.direction[1], self.direction[0]])

    @property
    def angle_deg(self) -> float:
        return float(np.degrees(np.arctan2(self.direction[1], self.direction[0])))


@dataclass
class CircleFit:
    """Đường tròn tâm (cx, cy), bán kính r. residuals = dᵢ − r (dương = điểm nằm ngoài vòng)."""
    cx: float
    cy: float
    r: float
    residuals: np.ndarray
    rms: float


def _as_points(points, min_count: int) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(p) < min_count:
        raise ValueError(f"cần ít nhất {min_count} điểm, nhận được {len(p)}")
    if not np.all(np.isfinite(p)):
        raise ValueError("điểm chứa NaN/inf")
    return p


def normalize_line_angle(angle_deg: float) -> float:
    """Đưa góc của một đường thẳng về (−90°, 90°].

    Đường thẳng không có chiều: góc 95° và −85° là cùng một đường. Không chuẩn hóa thì cùng một cạnh
    có thể báo hai góc lệch nhau 180° tùy người dùng vẽ ROI từ trái sang hay từ phải sang.
    Lưu ý: đường gần thẳng đứng nằm ngay chỗ "nối" của khoảng này (89.99° hay −89.99°);
    khi so hai góc đường thẳng hãy dùng line_angle_diff, đừng trừ thẳng.
    """
    a = (angle_deg + 90.0) % 180.0 - 90.0        # về [−90, 90)
    return 90.0 if a == -90.0 else a


def line_angle_diff(a_deg: float, b_deg: float) -> float:
    """Độ lệch nhỏ nhất giữa hai góc đường thẳng (theo modulo 180°), kết quả trong [0, 90]."""
    d = abs(a_deg - b_deg) % 180.0
    return min(d, 180.0 - d)


def _unit_direction_normalized(d: np.ndarray) -> np.ndarray:
    """Lật dấu vector hướng (nếu cần) để góc của nó nằm trong (−90°, 90°]."""
    d = d / np.hypot(d[0], d[1])
    angle = np.degrees(np.arctan2(d[1], d[0]))      # (−180°, 180°]
    return -d if (angle > 90.0 or angle <= -90.0) else d


def line_residuals(model: LineFit, points) -> np.ndarray:
    """Khoảng cách có dấu từ mỗi điểm tới đường = (P − point) · normal."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    return (p - model.point) @ model.normal


def fit_line_tls(points) -> LineFit:
    """Fit đường thẳng tối thiểu tổng bình phương khoảng cách VUÔNG GÓC (Total Least Squares / PCA).

    Vì sao: hướng của đường chính là hướng mà các điểm trải rộng nhất. Trừ trọng tâm rồi lấy SVD:
    vector kỳ dị thứ nhất (trị lớn nhất) là hướng đường, vector thứ hai là pháp tuyến.
    Không có hệ số góc nên không hỏng khi đường thẳng đứng (khác y = ax + b của np.polyfit).
    """
    p = _as_points(points, 2)
    c = p.mean(axis=0)
    q = p - c
    _, s, vt = np.linalg.svd(q, full_matrices=False)
    if s[0] < 1e-12:
        raise ValueError("các điểm trùng nhau, không xác định được hướng đường")
    model = LineFit(point=c, direction=_unit_direction_normalized(vt[0]), residuals=np.empty(0), rms=0.0)
    model.residuals = line_residuals(model, p)
    model.rms = float(np.sqrt(np.mean(model.residuals ** 2)))
    return model


def circle_residuals(model: CircleFit, points) -> np.ndarray:
    """dᵢ − r: khoảng cách hình học (có dấu) từ điểm tới đường tròn."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    return np.hypot(p[:, 0] - model.cx, p[:, 1] - model.cy) - model.r


def _circle(cx, cy, r, p) -> CircleFit:
    m = CircleFit(float(cx), float(cy), float(r), np.empty(0), 0.0)
    m.residuals = circle_residuals(m, p)
    m.rms = float(np.sqrt(np.mean(m.residuals ** 2)))
    return m


def fit_circle_kasa(points) -> CircleFit:
    """Fit tròn đại số (Kåsa): một lần least squares tuyến tính, không cần điểm khởi tạo.

    Khai triển (x − a)² + (y − b)² = r²  ⇒  x² + y² = 2a·x + 2b·y + c,  với c = r² − a² − b².
    Ẩn (a, b, c) đều bậc nhất nên giải bằng lstsq. Cái giá: tối thiểu hóa sai số đại số
    x² + y² − (…) ≈ 2r·(dᵢ − r), không phải khoảng cách thật, nên với cung ngắn + nhiễu thì r bị kéo nhỏ.
    Dùng làm điểm khởi tạo cho fit_circle_geometric.
    """
    p = _as_points(points, 3)
    x, y = p[:, 0], p[:, 1]
    # Trừ trọng tâm trước khi giải: x² cỡ 10⁴–10⁵, trừ đi thì ma trận cân hơn (ít sai số làm tròn).
    mx, my = x.mean(), y.mean()
    u, v = x - mx, y - my
    A = np.column_stack([2 * u, 2 * v, np.ones_like(u)])
    rhs = u ** 2 + v ** 2
    sol, _, rank, sv = np.linalg.lstsq(A, rhs, rcond=None)
    if rank < 3 or sv[-1] < 1e-9 * max(sv[0], 1e-300):
        raise ValueError("các điểm thẳng hàng hoặc trùng nhau, không xác định được đường tròn")
    a, b, c = sol
    r2 = c + a * a + b * b
    if r2 <= 0:
        raise ValueError("nghiệm Kåsa không hợp lệ (r² ≤ 0)")
    return _circle(a + mx, b + my, np.sqrt(r2), p)


def fit_circle_geometric(points, init: CircleFit | None = None, max_iter: int = 50,
                         tol: float = 1e-9) -> CircleFit:
    """Fit tròn hình học: tối thiểu Σ(dᵢ − r)² bằng Gauss-Newton, xuất phát từ `init` (mặc định: Kåsa).

    Mỗi vòng tuyến tính hóa fᵢ = dᵢ − r quanh nghiệm hiện tại:
        ∂fᵢ/∂a = −(xᵢ − a)/dᵢ,   ∂fᵢ/∂b = −(yᵢ − b)/dᵢ,   ∂fᵢ/∂r = −1
    rồi giải J·Δ = −f bằng lstsq. Dừng khi bước cập nhật < tol (px).
    Cần khởi tạo đủ gần (vài px với r ~ 70 là ổn); Kåsa cho khởi tạo như vậy.
    """
    p = _as_points(points, 3)
    m = init if init is not None else fit_circle_kasa(p)
    a, b, r = m.cx, m.cy, m.r
    for _ in range(max_iter):
        dx, dy = p[:, 0] - a, p[:, 1] - b
        d = np.hypot(dx, dy)
        if np.any(d < 1e-12):
            raise ValueError("có điểm trùng tâm đường tròn, Gauss-Newton không tính được đạo hàm")
        f = d - r
        J = np.column_stack([-dx / d, -dy / d, -np.ones_like(d)])
        step, *_ = np.linalg.lstsq(J, -f, rcond=None)
        a, b, r = a + step[0], b + step[1], r + step[2]
        if np.hypot(*step[:2]) + abs(step[2]) < tol:
            break
    if not np.isfinite([a, b, r]).all() or r <= 0:
        raise ValueError("Gauss-Newton không hội tụ")
    return _circle(a, b, r, p)


def fit_circle(points) -> CircleFit:
    """Fit tròn chuẩn dùng trong Tool: Kåsa để khởi tạo, Gauss-Newton để tinh chỉnh."""
    return fit_circle_geometric(points, fit_circle_kasa(points))


def ransac(points, fit_fn: Callable, sample_size: int, residual_fn: Callable, inlier_tol: float = 0.5,
           iterations: int = 100, seed: int = 0, refit_fn: Callable | None = None):
    """RANSAC dùng chung cho đường và tròn. Trả về (model, inlier_mask).

    Mỗi vòng: chọn ngẫu nhiên `sample_size` điểm (đường: 2, tròn: 3) → fit_fn → đếm điểm có |residual| ≤ inlier_tol.
    Giữ mô hình nhiều inlier nhất (hòa thì lấy cái có tổng bình phương residual inlier nhỏ hơn).
    Sau đó fit lại bằng refit_fn (mặc định = fit_fn) trên TOÀN BỘ inlier: mô hình từ 2–3 điểm mẫu chỉ dùng
    để phân loại, không phải kết quả đo. Phân loại lại theo mô hình mới, lặp tới khi tập inlier không đổi
    (tối đa 5 lần).

    seed cố định ⇒ cùng điểm, cùng tham số luôn cho cùng kết quả tới từng chữ số: yêu cầu của tool đo sản xuất.
    Số vòng cần: k = log(1 − p) / log(1 − wˢ). Tròn (s = 3), w = 0.8, p = 0.999 → k ≈ 10; mặc định 100 cho an toàn.
    """
    p = np.asarray(points, np.float64).reshape(-1, 2)
    n = len(p)
    refit_fn = refit_fn or fit_fn
    if n < sample_size:
        raise ValueError(f"cần ít nhất {sample_size} điểm, nhận được {n}")
    rng = np.random.default_rng(seed)
    best_mask, best_score = None, (-1, 0.0)
    for _ in range(iterations if n > sample_size else 1):
        idx = rng.choice(n, sample_size, replace=False)
        try:
            model = fit_fn(p[idx])
        except (ValueError, np.linalg.LinAlgError):
            continue                       # mẫu suy biến (trùng / thẳng hàng): bỏ qua vòng này
        res = np.abs(residual_fn(model, p))
        mask = res <= inlier_tol
        score = (int(mask.sum()), -float(np.sum(res[mask] ** 2)))
        if score > best_score:
            best_mask, best_score = mask, score
    if best_mask is None or best_mask.sum() < sample_size:
        raise ValueError("RANSAC không tìm được mô hình đủ inlier")

    mask = best_mask
    for _ in range(5):
        model = refit_fn(p[mask])
        new_mask = np.abs(residual_fn(model, p)) <= inlier_tol
        if new_mask.sum() < sample_size or np.array_equal(new_mask, mask):
            break
        mask = new_mask
    return model, mask


def arc_shift(r: float, width: int) -> float:
    """Cung tròn làm caliper đo hụt bao nhiêu (px, ≥ 0) khi lấy trung bình `width` hàng song song với tia.

    Hàng cách tia t px gặp vòng tròn ở √(r² − t²) < r, nên trung bình các hàng lùi vào phía tâm ≈ mean(t²)/2r.
    """
    t = np.arange(width) - (width - 1) / 2
    return float(r - np.mean(np.sqrt(np.maximum(r * r - t * t, 0))))


def blur_variance(sigma: float, filter_sigma: float, r: float, width: int) -> float:
    """σ² do ẢNH mờ (ống kính + pixel + nội suy), tách từ độ rộng đỉnh gradient đo được.

    Phương sai cộng được với nhau, nên trừ đi ba phần do chính tool gây ra: lọc Gauss, sai phân trung tâm
    (g[i] = (p[i+1] − p[i−1])/2 tương đương lấy trung bình trên 2 px: 2²/12 = 1/3), và các hàng lệch nhau trên cung.
    """
    t = np.arange(width) - (width - 1) / 2
    rows = float(np.var(t * t)) / (4 * r * r)
    return max(sigma ** 2 - filter_sigma ** 2 - 1 / 3 - rows, 0.0)


def compensate_radius(r_raw: float, width: int, var_blur: float = 0.0) -> tuple[float, float, float]:
    """Bán kính đã bù: (r, phần bù cung cong, phần bù độ mờ).

    Làm mờ 2D một đĩa thì chỗ dốc nhất lùi vào tâm ≈ σ²/2r: phía ngoài cung cong "loãng" hơn phía trong. Đĩa sáng hay
    lỗ tối đều lùi vào như nhau. Hai phần bù phụ thuộc r thật (chưa biết) nên lặp vài lần, hội tụ rất nhanh vì ≪ r.
    """
    r = r_raw
    for _ in range(10):
        arc, blur = arc_shift(r, width), var_blur / (2 * r)
        r = r_raw + arc + blur
    return r, arc, blur


def _arc_coverage_deg(angles_deg: np.ndarray) -> float:
    """Độ dài cung mà các điểm phủ được = 360° − khe trống lớn nhất giữa hai điểm kề nhau."""
    if len(angles_deg) < 2:
        return 0.0
    a = np.sort(np.mod(angles_deg, 360.0))
    gaps = np.diff(np.concatenate([a, [a[0] + 360.0]]))
    return float(360.0 - gaps.max())


# =====================================================================================================
# Tầng 2: Tool
# =====================================================================================================

EDGE_PICKS = ("strongest", "first")
OUTLIER_MODES = ("ransac", "none")
R_COMPS = ("arc_blur", "arc", "none")

COLOR_ROI = (242, 169, 59)
COLOR_CALIPER = (130, 130, 130)
COLOR_FIT = (60, 170, 255)
COLOR_INLIER = (60, 200, 80)
COLOR_OUTLIER = (230, 60, 60)


def _finder_params(n_default: int, n_min: int, min_points_default: int, scan: tuple = ()) -> tuple[Param, ...]:
    """Tham số chung của hai Finder. n_min: đường thẳng cần ≥ 2 điểm, đường tròn ≥ 3."""
    return (
        Param("n_calipers", "int", n_default, label="Số caliper", minimum=n_min, maximum=720),
        *scan,
        Param("caliper_width", "float", 5.0, label="Bề dày caliper (px)", minimum=1, maximum=1000, decimals=1,
              tooltip="Số hàng lấy trung bình trong mỗi caliper"),
        Param("polarity", "choice", "any", label="Polarity", choices=("any", DARK_TO_LIGHT, LIGHT_TO_DARK),
              tooltip="Theo chiều quét. Vật sáng trên nền tối, CircleFinder quét outward gặp cạnh sáng→tối"),
        Param("edge_pick", "choice", "strongest", label="Chọn cạnh", choices=EDGE_PICKS,
              tooltip="strongest: tương phản lớn nhất · first: gặp đầu tiên theo chiều quét"),
        Param("outliers", "choice", "ransac", label="Loại ngoại lai", choices=OUTLIER_MODES),
        Param("inlier_tol", "float", 0.5, label="Ngưỡng inlier (px)", minimum=0.01, maximum=100, step=0.1,
              used_when=("outliers", "ransac")),
        Param("filter_sigma", "float", 1.0, label="Lọc Gauss σ (px)", minimum=0, maximum=10, step=0.1),
        Param("contrast_threshold", "float", 10.0, label="Ngưỡng tương phản", minimum=0, maximum=65535,
              decimals=1),
        peak_fit_param(),
        # Tham số kỹ thuật: không hiện trên viewer nhưng vẫn lưu vào JSON.
        Param("min_points", "int", min_points_default, label="Số điểm tối thiểu", minimum=n_min, maximum=720,
              hidden=True),
        Param("ransac_iterations", "int", 100, label="Số vòng RANSAC", minimum=1, maximum=100000, hidden=True),
        Param("seed", "int", 0, label="Seed ngẫu nhiên", minimum=0, maximum=2 ** 31 - 1, hidden=True),
    )


class _FinderBase(Tool):
    """Phần chung của hai Finder: chạy từng caliper, chọn cạnh, đóng gói điểm. Không đặt `name` ⇒ không đăng ký."""
    OLD_FILE_PARAMS = CaliperTool.OLD_FILE_PARAMS

    def _configure(self):
        # Caliper con dựng lại mỗi khi tham số đổi (set_params), để không bao giờ dùng giá trị cũ.
        self._caliper = CaliperTool(direction="x", polarity=self.polarity, filter_sigma=self.filter_sigma,
                                    contrast_threshold=self.contrast_threshold, subpixel=self.subpixel,
                                    mode="edges")

    def _measure(self, image, rois: list[RotatedRectROI]) -> list[dict | None]:
        """Chạy caliper trên từng ROI con, trả về điểm cạnh được chọn (hoặc None nếu không thấy cạnh)."""
        found = []
        for k, sub in enumerate(rois):
            r = self._caliper.run(image, sub)
            if not r.success:      # thường là ROI thò ra ngoài ảnh: báo lỗi, không đo trên dữ liệu bịa
                raise ValueError(f"caliper {k}: {r.message}")
            edges = r.values["edges"]
            if not edges:
                found.append(None)
                continue
            # "first" = cạnh đầu tiên theo chiều quét (pos nhỏ nhất); "strongest" = tương phản lớn nhất
            e = edges[0] if self.edge_pick == "first" else max(edges, key=lambda e: e["contrast"])
            found.append({"x": e["x"], "y": e["y"], "pos": e["pos"], "contrast": e["contrast"],
                          "polarity": e["polarity"], "sigma": e["sigma"]})
        return found

    def _fit(self, found, fit_fn, sample_size, residual_fn, refit_fn):
        """Fit trên các điểm tìm được. Trả về (model, inlier_mask trên các điểm tìm được) hoặc thông báo lỗi."""
        pts = np.array([[f["x"], f["y"]] for f in found if f is not None], np.float64).reshape(-1, 2)
        if len(pts) < self.min_points:
            return None, None, pts, f"Chỉ tìm thấy {len(pts)} điểm cạnh, cần ít nhất {self.min_points}"
        try:
            if self.outliers == "ransac":
                model, mask = ransac(pts, fit_fn, sample_size, residual_fn, self.inlier_tol,
                                     self.ransac_iterations, self.seed, refit_fn)
            else:
                model, mask = refit_fn(pts), np.ones(len(pts), bool)
        except (ValueError, np.linalg.LinAlgError) as exc:
            return None, None, pts, f"Không fit được: {exc}"
        if mask.sum() < self.min_points:
            return None, None, pts, f"Chỉ {int(mask.sum())} điểm inlier, cần ít nhất {self.min_points}"
        return model, mask, pts, ""

    @staticmethod
    def _points_table(found, residuals_all, mask) -> list[dict | None]:
        """values["points"]: mỗi caliper một dòng {x, y, residual, inlier, contrast} hoặc None."""
        out, j = [], 0
        for f in found:
            if f is None:
                out.append(None)
                continue
            row = dict(f)
            row["residual"] = float(residuals_all[j]) if residuals_all is not None else None
            row["inlier"] = bool(mask[j]) if mask is not None else False
            out.append(row)
            j += 1
        return out

    @staticmethod
    def _point_graphics(points) -> list[Graphic]:
        inl = [(p["x"], p["y"]) for p in points if p is not None and p["inlier"]]
        outl = [(p["x"], p["y"]) for p in points if p is not None and not p["inlier"]]
        g = []
        if inl:
            g.append(Graphic("cross", inl, COLOR_INLIER))
        if outl:
            g.append(Graphic("xmark", outl, COLOR_OUTLIER))
        return g


class LineFinderTool(_FinderBase):
    """Tìm một đường thẳng: N caliper rải đều dọc trục v của ROI, mỗi caliper quét theo trục u.

    ROI: RotatedRectROI (hoặc RectROI, coi như góc 0). Vẽ ROI cắt ngang cạnh như với Caliper:
    trục u (width) = hướng quét, trục v (height) = dọc theo cạnh cần tìm.

    n_calipers          số caliper (≥ 2)
    caliper_width       bề dày mỗi caliper theo trục v (px): số hàng được lấy trung bình
    polarity            "any", "dark_to_light", "light_to_dark" (theo chiều quét +u)
    edge_pick           "strongest" (tương phản lớn nhất) hoặc "first" (gặp đầu tiên theo chiều quét)
    outliers            "ransac" (mặc định) hoặc "none" (LSQ trên mọi điểm)
    subpixel            cách fit đỉnh của từng caliper, xem CaliperTool
    inlier_tol          RANSAC: |residual| ≤ inlier_tol (px) mới là inlier
    min_points          ít hơn số điểm dùng được này thì success = False

    values: point (x, y) = hình chiếu tâm ROI lên đường fit, angle_deg ∈ (−90°, 90°], direction (dx, dy),
            rms, max_residual (trên điểm dùng), n_used, n_found, n_calipers,
            points = [{x, y, residual, inlier, ...} | None] theo thứ tự caliper (−v → +v).
    """
    name = "LineFinder"
    OUTPUTS = (Terminal("pose", LINE, "Đường thẳng", tip="Một điểm trên đường và góc của đường"),
               Terminal("angle_deg", NUMBER, unit="°", tip="Góc của đường so với trục x của ảnh"),
               Terminal("rms", NUMBER, unit="px", tip="Độ lệch điển hình của các điểm so với đường đã fit"))
    ROI_TYPES = (RectROI, RotatedRectROI)
    PARAMS = _finder_params(10, 2, 3)

    def caliper_rois(self, roi: RotatedRectROI) -> list[RotatedRectROI]:
        """N ROI con cùng góc, cùng bề rộng (chiều quét), xếp đều dọc trục v, không chồng lên nhau."""
        span = roi.height - self.caliper_width
        if span < 0:
            raise ValueError(f"ROI cao {roi.height:.1f} px, nhỏ hơn caliper_width {self.caliper_width:.1f} px")
        vs = np.linspace(-span / 2, span / 2, self.n_calipers)
        cxs, cys = roi.to_image(np.zeros_like(vs), vs)
        return [RotatedRectROI(float(x), float(y), roi.width, self.caliper_width, roi.angle_deg)
                for x, y in zip(cxs, cys)]

    def _process(self, image, roi: ROI | None) -> ToolResult:
        roi = _as_rotated(roi, image)
        subs = self.caliper_rois(roi)
        found = self._measure(image, subs)
        model, mask, pts, msg = self._fit(found, fit_line_tls, 2, line_residuals, fit_line_tls)

        graphics = [Graphic("polygon", [tuple(map(float, c)) for c in roi.corners()], COLOR_ROI)]
        graphics += [Graphic("polygon", [tuple(map(float, c)) for c in s.corners()], COLOR_CALIPER)
                     for s in subs]
        values = {"n_calipers": self.n_calipers, "n_found": len(pts)}
        if model is None:
            values["points"] = self._points_table(found, None, None)
            graphics += self._point_graphics(values["points"])
            return ToolResult(self.name, success=False, values=values, graphics=graphics,
                              overlay=draw_graphics(image, graphics), message=msg)

        res_all = line_residuals(model, pts)
        d = model.direction
        # Điểm đại diện: hình chiếu tâm ROI lên đường (không phụ thuộc caliper nào bị loại).
        c = np.array([roi.cx, roi.cy])
        p0 = model.point + np.dot(c - model.point, d) * d
        # Hai đầu đoạn vẽ: hình chiếu hai đầu trục v của ROI lên đường.
        ends = [model.point + np.dot(np.array(roi.to_image(0, s * roi.height / 2)) - model.point, d) * d
                for s in (-1, 1)]
        values.update({
            "point": (float(p0[0]), float(p0[1])),
            "angle_deg": normalize_line_angle(model.angle_deg),
            "direction": (float(d[0]), float(d[1])),
            "rms": model.rms,
            "max_residual": float(np.abs(res_all[mask]).max()),
            "n_used": int(mask.sum()),
            "points": self._points_table(found, res_all, mask),
        })
        graphics.append(Graphic("polyline", [tuple(map(float, e)) for e in ends], COLOR_FIT,
                                label=f"{values['angle_deg']:.3f}°"))
        graphics += self._point_graphics(values["points"])
        message = "" if values["n_used"] == values["n_found"] else \
            f"Loại {values['n_found'] - values['n_used']} điểm ngoại lai"
        return ToolResult(self.name, values=values,
                          points=[(p["x"], p["y"]) for p in values["points"] if p and p["inlier"]],
                          pose=Transform2D(values["point"][0], values["point"][1], values["angle_deg"]),
                          graphics=graphics, overlay=draw_graphics(image, graphics), message=message)


class CircleFinderTool(_FinderBase):
    """Tìm một đường tròn: N caliper đặt theo các tia trên vành khuyên AnnulusROI.

    Caliper thứ k nằm ở góc θk (giữa cung con thứ k), trục quét dọc tia bán kính:
    scan="outward" quét từ r_inner ra r_outer, "inward" quét từ ngoài vào. Đó chính là
    RotatedRectROI(angle_deg = θk) (hoặc θk + 180° khi quét vào), không cần code lấy mẫu mới.

    Tham số như LineFinderTool, thêm scan. min_points mặc định 5 (fit tròn cần ≥ 3, thêm dư để RANSAC có nghĩa).

    r_comp: bù phần bán kính bị đo hụt do cạnh cong (buổi 16).
        "arc_blur"  bù cả cung cong lẫn độ mờ của ảnh; độ mờ tự đo từ độ rộng cạnh, không cần hiệu chuẩn
        "arc"       chỉ bù cung cong (thuần hình học)
        "none"      không bù, đúng cách đo trước buổi 16
    Mọi điểm lùi vào tâm như nhau nên tâm (cx, cy) không cần bù. residual tính với vòng CHƯA bù (r_raw).

    values: r_raw (trước khi bù), comp_arc, comp_blur (r = r_raw + comp_arc + comp_blur), blur_sigma (độ mờ đo được, px),
            cx, cy, r, rms, max_residual, n_used, n_found, n_calipers,
            arc_deg (độ dài cung mà các điểm dùng được phủ: cung ngắn ⇒ r kém tin cậy),
            points = [{x, y, residual, inlier, ...} | None] theo thứ tự caliper.
    """
    name = "CircleFinder"
    OUTPUTS = (Terminal("pose", POINT, "Tâm", tip="Tâm đường tròn"),
               Terminal("r", NUMBER, unit="px", tip="Bán kính"),
               Terminal("rms", NUMBER, unit="px", tip="Độ lệch điển hình của các điểm so với đường tròn đã fit"))
    ROI_TYPES = (AnnulusROI,)
    ROI_REQUIRED = True
    OLD_FILE_PARAMS = {**_FinderBase.OLD_FILE_PARAMS, "r_comp": "none"}      # file cũ: bán kính ra đúng số cũ
    PARAMS = _finder_params(24, 3, 5, scan=(
        Param("scan", "choice", "outward", label="Chiều quét", choices=("outward", "inward"),
              tooltip="outward: từ vòng trong ra vòng ngoài · inward: ngược lại"),
        Param("r_comp", "choice", "arc_blur", label="Bù bán kính", choices=R_COMPS,
              tooltip="arc_blur: bù cung cong và độ mờ của ảnh · arc: chỉ bù cung cong · none: không bù (cách cũ)"),))

    def caliper_angles(self, roi: AnnulusROI) -> np.ndarray:
        """Góc θk (độ) của từng caliper: giữa N cung con bằng nhau của [start, start + span]."""
        return roi.start_deg + roi.span_deg * (np.arange(self.n_calipers) + 0.5) / self.n_calipers

    def caliper_rois(self, roi: AnnulusROI) -> list[RotatedRectROI]:
        r_mid = (roi.r_inner + roi.r_outer) / 2
        length = roi.r_outer - roi.r_inner
        out = []
        for t in self.caliper_angles(roi):
            a = np.deg2rad(t)
            cx, cy = roi.cx + r_mid * np.cos(a), roi.cy + r_mid * np.sin(a)
            ang = t if self.scan == "outward" else t + 180.0
            out.append(RotatedRectROI(float(cx), float(cy), length, self.caliper_width, float(ang)))
        return out

    def _compensate(self, r_raw: float, points: list[dict | None]) -> dict:
        """Các số liên quan tới bán kính. Độ mờ lấy trung vị trên các điểm inlier nên vài cạnh lạ không kéo lệch."""
        width = max(int(round(self.caliper_width)), 1)          # số hàng thật sự lấy mẫu (RotatedRectROI.sample_grid)
        sigmas = [p["sigma"] for p in points if p and p["inlier"] and p["sigma"] is not None]
        var = blur_variance(float(np.median(sigmas)), self.filter_sigma, r_raw, width) if sigmas else None
        blur_sigma = None if var is None else float(np.sqrt(var))
        if self.r_comp == "none":
            return {"r": r_raw, "r_raw": r_raw, "comp_arc": 0.0, "comp_blur": 0.0, "blur_sigma": blur_sigma}
        r, arc, blur = compensate_radius(r_raw, width, (var or 0.0) if self.r_comp == "arc_blur" else 0.0)
        return {"r": r, "r_raw": r_raw, "comp_arc": arc, "comp_blur": blur, "blur_sigma": blur_sigma}

    def _process(self, image, roi: ROI | None) -> ToolResult:
        subs = self.caliper_rois(roi)
        found = self._measure(image, subs)
        model, mask, pts, msg = self._fit(found, fit_circle_kasa, 3, circle_residuals, fit_circle)

        graphics = [Graphic("polyline", roi.outline(r), COLOR_ROI) for r in (roi.r_inner, roi.r_outer)]
        graphics += [Graphic("polygon", [tuple(map(float, c)) for c in s.corners()], COLOR_CALIPER)
                     for s in subs]
        values = {"n_calipers": self.n_calipers, "n_found": len(pts)}
        if model is None:
            values["points"] = self._points_table(found, None, None)
            graphics += self._point_graphics(values["points"])
            return ToolResult(self.name, success=False, values=values, graphics=graphics,
                              overlay=draw_graphics(image, graphics), message=msg)

        res_all = circle_residuals(model, pts)
        used = pts[mask]
        angles = np.degrees(np.arctan2(used[:, 1] - model.cy, used[:, 0] - model.cx))
        values.update({
            "cx": model.cx, "cy": model.cy,
            "rms": model.rms,
            "max_residual": float(np.abs(res_all[mask]).max()),
            "n_used": int(mask.sum()),
            "arc_deg": _arc_coverage_deg(angles),
            "points": self._points_table(found, res_all, mask),
        })
        values.update(self._compensate(model.r, values["points"]))
        r = values["r"]
        t = np.linspace(0, 2 * np.pi, 181)
        graphics.append(Graphic("polygon", [(model.cx + r * np.cos(a), model.cy + r * np.sin(a)) for a in t[:-1]],
                                COLOR_FIT, label=f"r = {r:.3f} px\ntâm ({model.cx:.3f}, {model.cy:.3f})"
                                + (f"\nđã bù {r - model.r:+.3f} px" if self.r_comp != "none" else "")))
        graphics.append(Graphic("cross", [(model.cx, model.cy)], COLOR_FIT))
        graphics += self._point_graphics(values["points"])
        message = "" if values["n_used"] == values["n_found"] else \
            f"Loại {values['n_found'] - values['n_used']} điểm ngoại lai"
        return ToolResult(self.name, values=values,
                          points=[(p["x"], p["y"]) for p in values["points"] if p and p["inlier"]],
                          pose=Transform2D(model.cx, model.cy),           # tâm tròn: chỉ vị trí, không có góc
                          graphics=graphics, overlay=draw_graphics(image, graphics), message=message)


def _as_rotated(roi: ROI | None, image: np.ndarray) -> RotatedRectROI:
    """LineFinder làm việc trên RotatedRectROI; RectROI (hoặc không có ROI) đổi sang ROI xoay góc 0 cùng vùng."""
    if isinstance(roi, RotatedRectROI):
        return roi
    if roi is None:
        roi = RectROI(0, 0, image.shape[1], image.shape[0])
    if isinstance(roi, RectROI):
        x, y, w, h = roi.clipped_bbox(image.shape)
        # Tâm pixel là số nguyên: pixel x..x+w−1 có tâm vùng ở x + (w−1)/2. Lưới lấy mẫu của ROI xoay
        # rộng w có đúng w điểm cách 1 px, trùng tâm các pixel x..x+w−1 (không nội suy, không thò ra ngoài).
        return RotatedRectROI(x + (w - 1) / 2, y + (h - 1) / 2, float(w), float(h), 0.0)
    raise TypeError(f"LineFinder cần RotatedRectROI hoặc RectROI, nhận được {type(roi).__name__}")


__all__ = [
    "LineFit", "CircleFit", "normalize_line_angle", "line_angle_diff", "line_residuals", "circle_residuals",
    "arc_shift", "blur_variance", "compensate_radius",
    "fit_line_tls", "fit_circle_kasa", "fit_circle_geometric", "fit_circle", "ransac",
    "LineFinderTool", "CircleFinderTool",
]
