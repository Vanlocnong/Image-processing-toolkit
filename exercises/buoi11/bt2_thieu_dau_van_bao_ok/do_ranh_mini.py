"""Thử thách buổi 11, bài 2. File này CỐ Ý CÓ LỖI (lỗi thiết kế, không phải lỗi công thức).

Một "pipeline mini" 2 bước: PatternMatch tìm dấu F → Fixture → Caliper đo bề rộng rãnh theo ROI đã dời.
Chỉ sửa lớp DoRanh. Không cần đụng tới vision_toolkit/.
"""
from vision_toolkit.core import RotatedRectROI, Transform2D
from vision_toolkit.tools import CaliperTool
from vision_toolkit.tools.pattern_match import PatternMatchTool


class DoRanh:
    def __init__(self, dinh_vi: PatternMatchTool, pose_train: Transform2D, roi_train: RotatedRectROI):
        self.dinh_vi = dinh_vi
        self.pose_train = pose_train
        self.roi_train = roi_train
        self.caliper = CaliperTool(mode="pair", polarity="light_to_dark")
        # LỜI GIẢI: không giữ self._T giữa các ảnh. Chỉ pose_train (đo lúc train) mới cần nhớ.

    def chay(self, anh) -> dict:
        """Trả về {"ok": bool, "width": float | None, "roi": ROI đã dùng | None, "ly_do": str}."""
        r = self.dinh_vi.run(anh)
        if r.pose is None:               # fail-safe: không định vị được ⇒ không đo gì, báo đúng lý do
            return {"ok": False, "width": None, "roi": None,
                    "ly_do": f"Không định vị được (dấu F): {r.message}"}
        T = r.pose @ self.pose_train.inverse()   # tính lại cho TỪNG ảnh
        roi = self.roi_train.transformed(T)
        kq = self.caliper.run(anh, roi)
        width = kq.values.get("width") if kq.success else None
        return {"ok": width is not None, "width": width, "roi": roi, "ly_do": kq.message}
