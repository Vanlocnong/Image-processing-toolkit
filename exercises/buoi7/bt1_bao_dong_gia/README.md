# Thử thách 1 — Báo động giả: chỗ nào cũng "giống mẫu" (mức: nhỏ)

## Triệu chứng

Hàm `diem_khop()` (file `diem_khop.py`) chấm điểm một cửa sổ ảnh so với mẫu. Tìm chân máy ảnh trên
`camera.png`: vị trí đúng được ~0.996, nghe ổn. Nhưng điểm TRUNG BÌNH của cả vùng tìm (toàn cỏ, áo, nền)
là ~0.89 và gần như mọi vị trí đều vượt `min_score = 0.8`. Trên máy thật, tool sẽ báo "có vật" ngay cả
khi khay rỗng.

Xem tận mắt:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi7\bt1_bao_dong_gia\xem_trieu_chung.py
```

Kiểm tra lời giải:

```powershell
python -m pytest exercises\buoi7\bt1_bao_dong_gia -q
```

Chỉ sửa hàm `diem_khop` trong `diem_khop.py`.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Mọi pixel đều dương (0..255). Lấy hai vector toàn số dương bất kỳ (vd. hai mảng ảnh), góc giữa chúng
lớn được bao nhiêu? cos của góc đó nhỏ được tới đâu? Thử `diem_khop(np.full((60, 60), 200.0), mau)`.
</details>

<details><summary>Tầng 2</summary>

So công thức trong code với công thức NCC trong docstring của `ncc_at` (`vision_toolkit/tools/pattern_match.py`).
Thiếu một bước làm cho phần "độ sáng chung" của cửa sổ (thành phần DC) chiếm gần hết điểm số.
Test `test_bat_bien_do_sang` với `b = 60` cho bạn biết điều gì?
</details>

<details><summary>Tầng 3</summary>

Đây là "cosine similarity" (OpenCV gọi là `TM_CCORR_NORMED`): bất biến với gain `a` nhưng KHÔNG với offset `b`,
và hai vùng sáng đều bất kỳ cũng gần 1. Muốn bất biến cả `b` và chỉ so "hình dạng" sáng tối thì phải trừ
trung bình của MỖI bên trước khi nhân. Nhớ: trung bình của cửa sổ, không phải của cả ảnh.
</details>
