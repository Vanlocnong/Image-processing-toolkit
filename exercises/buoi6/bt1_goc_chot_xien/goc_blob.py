"""Góc trục chính của một blob từ các mômen trung tâm bậc 2 (đã chuẩn hóa theo diện tích).

THỬ THÁCH buổi 6 — bài 1: file này CỐ Ý có lỗi. Đọc README.md cùng thư mục.
"""
import math


def goc_truc_chinh(mu20: float, mu02: float, mu11: float) -> float:
    """Góc (độ) của trục dài nhất, đo từ +x, dương = thuận chiều kim đồng hồ trên màn hình, trong (−90°, 90°].

    Công thức: tan(2θ) = 2·μ11 / (μ20 − μ02).
    """
    # LỜI GIẢI: atan(tử/mẫu) mất dấu riêng của tử và mẫu ⇒ có thể trả trục NGẮN (lệch 90°).
    # atan2 giữ đủ dấu nên chọn đúng trục dài; sau đó đưa về (−90°, 90°].
    a = math.degrees(0.5 * math.atan2(2 * mu11, mu20 - mu02))
    return 90.0 if a == -90.0 else a
