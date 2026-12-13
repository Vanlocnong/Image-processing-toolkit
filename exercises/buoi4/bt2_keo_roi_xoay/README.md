# Thử thách 2 — Kéo tay nắm ROI xoay thì ROI "không nghe lời" (mức: nhỏ–vừa)

## Triệu chứng

Một bạn viết lại hàm kéo tay nắm đổi kích thước ROI (`keo_roi.py`) cho gọn hơn bản trong viewer.
Với ROI thẳng (góc 0°) mọi thứ bình thường. Với ROI xoay thì lạ:

- ROI xoay 90° (quét từ trên xuống): nắm tay nắm ở cuối trục quét, kéo **xuống dưới** thì ROI không dài ra.
  Kéo **sang ngang** thì nó lại dài ra.
- ROI xoay 30°: kéo dọc đúng trục quét 15 px thì ROI chỉ dài thêm khoảng 13 px.
- ROI xoay 180°: kéo tay nắm ra xa thì ROI lại **co** vào.

Xem bảng số:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi4\bt2_keo_roi_xoay\xem_trieu_chung.py
```

Kiểm tra lời giải:

```powershell
python -m pytest exercises\buoi4\bt2_keo_roi_xoay -q
```

Chỉ sửa hàm `keo_tay_nam` trong `keo_roi.py`. Đừng mở `vision_toolkit\gui\roi_edit.py` vội: bản đúng nằm ở đó.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Bug chỉ hiện khi góc khác 0. Trong hàm, đại lượng nào được tính theo trục x, y của **ảnh**,
trong khi width/height lại đo theo trục u, v của **ROI**?
</details>

<details><summary>Tầng 2</summary>

`dx`, `dy` là đoạn chuột đi theo trục ảnh. Width của ROI xoay 90° nằm dọc trục y của ảnh, nên kéo dọc
thì `dx = 0`. Cần đổi đoạn kéo sang hệ (u, v) của ROI trước khi cộng vào width/height.
Buổi 3 đã có sẵn công cụ cho việc đó.
</details>

<details><summary>Tầng 3</summary>

`RoiShape.to_local(x, y)` cho (u, v) của một điểm ảnh. Chiếu đoạn kéo lên trục u: `du = u(p1) − u(p0)`,
tương tự `dv`. Hoặc làm như viewer: lấy thẳng u của chuột, cạnh đối diện ở `−su·width/2` đứng yên.
Tự hỏi thêm: vì sao bản lỗi vẫn qua được mọi test ở góc 0°? Đó là lý do test nên có nhiều góc.
</details>
