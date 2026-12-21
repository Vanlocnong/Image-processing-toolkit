# Thử thách 1 — ROI lệch đều khi vật xoay (mức: nhỏ)

## Triệu chứng

`tinh_T()` (file `fixture_mini.py`) tính phép T mà Fixture dùng để dời ROI theo vật. Vật chỉ **dời** thì ROI
đặt đúng chỗ. Vật **xoay** thì ROI lệch, và lạ ở chỗ:

- mọi ROI trên vật lệch **cùng một vector** (tâm rãnh, lỗ trái, lỗ phải đều lệch y như nhau);
- dấu F nằm gần góc trên-trái ảnh (gần gốc (0, 0)) thì lệch **ít**, dấu F nằm giữa ảnh thì lệch **nhiều**;
- vật không dời mà chỉ xoay tại chỗ vẫn lệch.

Xem tận mắt:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi11\bt1_roi_lech_deu_khi_xoay\xem_trieu_chung.py
```

Kiểm tra lời giải:

```powershell
python -m pytest exercises\buoi11\bt1_roi_lech_deu_khi_xoay -q
```

Chỉ sửa hàm `tinh_T`. Đừng mở `vision_toolkit/core/fixture.py` trước khi thử (lời giải ở đó).

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Đọc biểu thức trong `tinh_T` từ PHẢI sang TRÁI như một chuỗi bước áp lên điểm p vẽ trên ảnh train.
Bước đầu tiên nhận vào một điểm thuộc hệ nào? p đang thuộc hệ nào?
</details>

<details><summary>Tầng 2</summary>

Muốn đi: ảnh train → hệ vật → ảnh mới. Bước 1 (ảnh train → vật) là phép nào trong hai phép `pose_train`,
`pose_train.inverse()`? Bước 2 (vật → ảnh mới) là phép nào? Viết bằng `@` thì bước làm trước đứng bên nào?
</details>

<details><summary>Tầng 3</summary>

Phép nhân ma trận (và phép ghép biến đổi) không giao hoán: A @ B ≠ B @ A khi có xoay. Chỉ dời (không xoay)
thì hai thứ tự cho cùng kết quả — đó là lý do bug "trốn" được ở ảnh chỉ dời. Thử tính tay bản sai với
pose_train = (mx, my, 0°), pose_now = (mx, my, θ): bạn sẽ thấy độ lệch = R(θ)·m − m, chỉ phụ thuộc vị trí dấu F m.
</details>
