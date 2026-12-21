"""THỬ THÁCH 2 — file này CỐ Ý có bug. Xem README.md cùng thư mục."""
from dataclasses import replace

from vision_toolkit.gui.roi_edit import RoiShape


def keo_tay_nam(start: RoiShape, handle: tuple[int, int], p0, p1, min_size: float = 3.0) -> RoiShape:
    """Kéo tay nắm đổi kích thước (su, sv) từ điểm p0 tới p1 (tọa độ ảnh). Cạnh đối diện phải đứng yên."""
    su, sv = handle
    # LỜI GIẢI: đổi đoạn kéo sang hệ (u, v) của ROI; width/height đo theo u, v chứ không theo x, y của ảnh.
    u0, v0 = start.to_local(*p0)
    u1, v1 = start.to_local(*p1)
    dx, dy = u1 - u0, v1 - v0
    w = max(start.width + su * dx, min_size) if su else start.width
    h = max(start.height + sv * dy, min_size) if sv else start.height
    # Tâm dời nửa phần tăng thêm, về phía tay nắm được kéo.
    cx, cy = start.to_image(su * (w - start.width) / 2, sv * (h - start.height) / 2)
    return replace(start, cx=cx, cy=cy, width=w, height=h)
