# Thử thách 1 — Trả điểm về hệ train thì lệch (mức: nhỏ)

## Triệu chứng

`nghich_dao()` (file `bien_doi.py`) tính phép biến đổi NGƯỢC, thứ Fixture dùng để đổi điểm đo trên ảnh mới về
hệ tọa độ lúc train. Vật chỉ **dời** (góc 0°) thì điểm về đúng chỗ. Vật dời **và xoay 5°** thì điểm về lệch
vài pixel; xoay 30° lệch hàng chục pixel. Lệch tăng theo góc VÀ theo độ lớn của phép dời.

Xem tận mắt:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi10\bt1_roi_ve_sai_cho\xem_trieu_chung.py
```

Kiểm tra lời giải:

```powershell
python -m pytest exercises\buoi10\bt1_roi_ve_sai_cho -q
```

Chỉ sửa hàm `nghich_dao` trong `bien_doi.py`. Không nhìn `vision_toolkit/core/transform.py` trước khi thử (lời giải ở đó).

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Thử bằng tay với T = (10, 0, 90°): điểm (0, 0) đi tới đâu? Giờ áp "phép ngược" (−10, 0, −90°) lên điểm đó:
xoay trước hay trừ t trước? Kết quả có về (0, 0) không?
</details>

<details><summary>Tầng 2</summary>

Viết p' = R·p + t rồi GIẢI ra p (như giải phương trình bậc nhất, nhưng R là ma trận). Bước nào phải làm trước:
trừ t hay nhân R⁻¹?
</details>

<details><summary>Tầng 3</summary>

p = R⁻¹·(p' − t) = R(−θ)·p' − R(−θ)·t. Vậy phép ngược có góc −θ và phần dời là −R(−θ)·t, chứ không phải −t:
vector dời cũng phải xoay ngược. Có thể dùng chính `ap_dung((0, 0, -goc), tx, ty)` để xoay t.
</details>
