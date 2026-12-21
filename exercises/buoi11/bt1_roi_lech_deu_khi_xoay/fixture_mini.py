"""Thử thách buổi 11, bài 1. File này CỐ Ý CÓ LỖI. Chỉ sửa hàm tinh_T.

pose_train, pose_now: Transform2D đi từ hệ tọa độ GẮN VÀO VẬT sang hệ ảnh (ảnh train / ảnh hiện tại).
tinh_T phải trả về phép T đưa một điểm vẽ trên ảnh train tới đúng chỗ đó TRÊN VẬT ở ảnh hiện tại.
Nhớ quy ước của Transform2D:  (A @ B)(p) = A(B(p))  — làm B trước rồi mới tới A.
"""
from vision_toolkit.core import Transform2D


def tinh_T(pose_train: Transform2D, pose_now: Transform2D) -> Transform2D:
    return pose_train.inverse() @ pose_now
