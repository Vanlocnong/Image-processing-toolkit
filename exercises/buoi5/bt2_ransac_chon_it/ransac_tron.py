"""Bài tập buổi 5 — bt2. File này CỐ Ý CÓ LỖI. Code đúng nằm ở vision_toolkit/tools/circle_line_fit.py.

Một bạn tự viết hàm sai số cho RANSAC tròn "cho nhanh, khỏi khai căn".
Phần RANSAC và fit dùng lại hàm đúng của dự án; chỉ có sai_so_tron là của bạn ấy.
"""
import numpy as np

from vision_toolkit.tools.circle_line_fit import CircleFit, fit_circle, fit_circle_kasa, ransac


def sai_so_tron(model: CircleFit, points) -> np.ndarray:
    """Sai số của từng điểm so với đường tròn (càng gần 0 càng nằm sát vòng)."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    d2 = (p[:, 0] - model.cx) ** 2 + (p[:, 1] - model.cy) ** 2
    # LỜI GIẢI: sai số phải tính bằng px để so với inlier_tol (px). d² − r² = (d − r)(d + r) ≈ 2r·(d − r),
    # tức phóng đại ~141 lần với r = 70.5. Dùng |d − r|.
    return np.abs(np.sqrt(d2) - model.r)


def tim_tron_ransac(points, inlier_tol: float = 0.5, seed: int = 0):
    """RANSAC tròn: trả về (CircleFit, inlier_mask). inlier_tol tính bằng px."""
    return ransac(points, fit_circle_kasa, 3, sai_so_tron, inlier_tol, seed=seed, refit_fn=fit_circle)
