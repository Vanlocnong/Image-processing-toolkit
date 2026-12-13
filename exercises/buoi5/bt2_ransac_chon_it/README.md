# Thử thách 2 — RANSAC "kén chọn" quá mức (mức: vừa)

## Triệu chứng

Một bạn viết lại hàm sai số cho RANSAC tròn (`sai_so_tron` trong `ransac_tron.py`), "khỏi khai căn cho nhanh".
Trên 24 điểm caliper của `circle_defect.png` (chỉ có 3 điểm nằm trên bụi/ba-via):

- với `inlier_tol = 0.5` px, RANSAC chỉ giữ **6–7 trên 24 điểm**, và tâm nhảy vài phần trăm px khi đổi `seed`;
- nâng `inlier_tol` lên 5 thì giữ 17 điểm; lên tận **50** thì "hết bệnh": giữ đúng 21 điểm, tâm chuẩn.

Nhưng 50 px là cả một phần ba bán kính: một ba-via 8 px lẽ ra phải bị loại lại lọt qua dễ dàng nếu nó gần hơn chút.
"Chỉnh tham số cho tới khi chạy" ở đây là che bệnh, không phải chữa bệnh.

Xem tận mắt:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi5\bt2_ransac_chon_it\xem_trieu_chung.py
```

Kiểm tra lời giải:

```powershell
python -m pytest exercises\buoi5\bt2_ransac_chon_it -q
```

Chỉ sửa hàm `sai_so_tron`.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

`inlier_tol` có đơn vị là px. Hàm `sai_so_tron` trả về con số có đơn vị gì?
Thử tính tay: một điểm nằm ngoài vòng r = 70.5 đúng 0.03 px (cỡ nhiễu caliper) thì `sai_so_tron` cho bao nhiêu?
</details>

<details><summary>Tầng 2</summary>

Khai triển d² − r² = (d − r)(d + r). Khi điểm nằm gần vòng, d + r ≈ ? Vậy hàm đang phóng đại sai số lên
khoảng bao nhiêu lần, và vì sao "phải" nâng `inlier_tol` lên cỡ 50 mới hết bệnh?
</details>

<details><summary>Tầng 3</summary>

So với `circle_residuals` trong `vision_toolkit/tools/circle_line_fit.py`. Đây cũng chính là lý do
Kåsa (tối thiểu x² + y² − …) bị lệch với cung ngắn: nó đo sai số bằng "đơn vị bình phương", không phải px.
Tự hỏi thêm: vì sao lỗi này làm kết quả phụ thuộc seed?
</details>
