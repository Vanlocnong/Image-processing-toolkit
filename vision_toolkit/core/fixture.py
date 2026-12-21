"""Fixture — hệ tọa độ bám theo vật, bù lệch vị trí giữa các lần chụp (buổi 11, Giai đoạn 4).

Bài toán: lúc dạy (train), ta vẽ ROI của Caliper/Finder/Blob trên ẢNH TRAIN. Lần chụp sau vật bị dời + xoay
vài độ trên băng tải ⇒ ROI đứng yên sẽ đo hụt hoặc đo nhầm chỗ (buổi 10: hụt 12–22/24 lần).

Ý tưởng: tìm "tư thế" (pose) của vật bằng một tool định vị (PatternMatch, hai lỗ tròn...) ở CẢ hai ảnh:

    pose_train : tư thế vật trong ảnh train   (đo một lần lúc dạy, lưu lại)
    pose_now   : tư thế vật trong ảnh hiện tại (đo mỗi lần chạy)

Một pose là một Transform2D đi từ hệ tọa độ GẮN VÀO VẬT (gốc = điểm mốc, trục x = hướng của vật) sang hệ ảnh.
Điểm p_train trên ảnh train ⇒ tọa độ trên vật = pose_train⁻¹(p_train) ⇒ trên ảnh hiện tại = pose_now(...). Gộp lại:

    T = pose_now @ pose_train⁻¹          ROI_hiện_tại = ROI_train.transformed(T)

Kiểm tra nhanh: ảnh hiện tại chính là ảnh train ⇒ pose_now = pose_train ⇒ T = I (ROI giữ nguyên). Đúng.

Vì sao lưu ROI theo tọa độ ẢNH TRAIN (+ pose_train), không lưu theo tọa độ trên vật như VisionPro:
    hai cách tương đương về toán (ROI_vật = pose_train⁻¹(ROI_train)), nhưng tọa độ ảnh train là thứ ta nhìn thấy
    và vẽ trên viewer, sửa tay trong JSON được; đổi điểm mốc (train lại pose) không phải vẽ lại ROI.
    Đổi lại: phải lưu kèm pose_train, và ảnh train phải "đúng" (vật nằm trọn, tool định vị tìm được).

Hai cách lấy pose (pose_from_result, pose_from_points):
    - một tool cho cả vị trí + góc (PatternMatch): đơn giản, một bước; góc đo trên mẫu nhỏ ⇒ sai số góc lớn hơn.
    - hai điểm xa nhau (hai lỗ tròn, hai dấu chữ thập): gốc = điểm 1, trục x hướng về điểm 2. Góc = atan2 của
      vector nối ⇒ sai số góc ≈ sai số vị trí / khoảng cách: hai lỗ cách 250 px, tâm sai 0.01 px ⇒ 0.002°.
      "Cánh tay đòn" dài là lý do nhà máy hay dùng 2 dấu fiducial ở hai góc tấm PCB.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .tool import ToolResult
from .transform import Transform2D


class FixtureError(RuntimeError):
    """Không đặt được Fixture (tool nguồn không tìm thấy vật...). Pipeline bắt lỗi này và BỎ QUA các bước phụ thuộc."""


def pose_from_result(result: ToolResult) -> Transform2D:
    """Pose của vật lấy từ kết quả một tool định vị (ToolResult.pose). Không có ⇒ FixtureError."""
    if not result.success:
        raise FixtureError(f"{result.tool_name} chạy lỗi: {result.message}")
    if result.pose is None:
        msg = f": {result.message}" if result.message else ""
        raise FixtureError(f"{result.tool_name} không cho vị trí vật (không tìm thấy hoặc tool không định vị){msg}")
    return result.pose


def pose_from_points(p1: tuple[float, float], p2: tuple[float, float]) -> Transform2D:
    """Pose từ hai điểm mốc: gốc tại p1, trục x hướng từ p1 tới p2.

    Góc = atan2(dy, dx). Trục y ảnh hướng xuống nên atan2 > 0 = quay thuận chiều kim đồng hồ trên màn hình:
    cùng quy ước với Transform2D và RotatedRectROI, không cần đổi dấu.
    """
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    if math.hypot(dx, dy) < 1.0:
        raise FixtureError("Hai điểm mốc trùng nhau (cách < 1 px): không xác định được góc")
    return Transform2D(float(p1[0]), float(p1[1]), math.degrees(math.atan2(dy, dx)))


@dataclass
class Fixture:
    """Giữ pose_train; biến pose_now thành phép T đưa mọi thứ vẽ trên ảnh train sang ảnh hiện tại.

        fx = Fixture(pose_train)
        T = fx.transform(pose_now)          # = pose_now @ pose_train⁻¹
        roi_now = roi_train.transformed(T)
        x_train, y_train = T.inverse().apply(x_now, y_now)    # kết quả đo trả về hệ ảnh train
    """
    train_pose: Transform2D | None = None

    @property
    def trained(self) -> bool:
        return self.train_pose is not None

    def transform(self, pose_now: Transform2D) -> Transform2D:
        if self.train_pose is None:
            raise FixtureError("Fixture chưa train: chạy Pipeline.train(ảnh_train) trước")
        return pose_now @ self.train_pose.inverse()


def offset_from_train(T: Transform2D, train_pose: Transform2D) -> tuple[float, float, float]:
    """Vật đã dời bao nhiêu so với lúc train, tính tại ĐIỂM MỐC (gốc fixture): (dx, dy, dθ).

    Không dùng thẳng (T.tx, T.ty): đó là chỗ gốc ảnh (0, 0) bị đưa tới, xoay 10° thì gốc ảnh "dời" cả trăm px
    dù điểm mốc chỉ dời 2 px. Người vận hành cần con số tại vật.
    """
    x, y = T.apply(train_pose.tx, train_pose.ty)
    da = -((-T.angle_deg + 180) % 360 - 180)        # về (−180, 180]
    return float(x - train_pose.tx), float(y - train_pose.ty), float(da)
