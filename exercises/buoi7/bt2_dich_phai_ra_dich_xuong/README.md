# Thử thách 2 — Dịch sang phải, tool báo dịch xuống (mức: vừa)

## Triệu chứng

`dinh_subpixel()` (file `dinh_subpixel.py`) tìm đỉnh lẻ của bản đồ điểm NCC. Dịch ảnh SANG PHẢI 0.3 px,
tool lại báo vật đi XUỐNG ~0.26 px và không đi ngang. Vị trí nguyên thì vẫn đúng, nên khi chỉ test
"khớp đúng chỗ train" mọi thứ xanh hết. Robot bù lệch theo kết quả này sẽ bù sai trục.

Xem tận mắt:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi7\bt2_dich_phai_ra_dich_xuong\xem_trieu_chung.py
```

Kiểm tra lời giải:

```powershell
python -m pytest exercises\buoi7\bt2_dich_phai_ra_dich_xuong -q
```

Chỉ sửa hàm `dinh_subpixel` trong `dinh_subpixel.py`. Sửa đúng rồi, dịch (0.3, 0) sẽ đo ra khoảng
(+0.26, 0.00): phần hụt ~0.04 px còn lại là "pixel locking" của parabol (xem slide buổi 7), không phải bug.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

In `np.mgrid[-1:2, -1:2]` ra màn hình. Mảng đầu tiên thay đổi theo hàng hay theo cột? Trong ảnh,
"hàng" là trục x hay trục y?
</details>

<details><summary>Tầng 2</summary>

`z = S[v-1:v+2, u-1:u+2]`: chỉ số đầu của z là hàng (y), chỉ số sau là cột (x). Lưới tọa độ (x, y) dùng để fit
phải xếp CÙNG thứ tự với z. Nếu đặt nhầm tên, mặt fit được vẫn đúng hình dạng, chỉ là... trục nào được gọi là x?
</details>

<details><summary>Tầng 3</summary>

`np.mgrid[a, b]` (và `np.indices`) trả về (chỉ số hàng, chỉ số cột) = (y, x). `np.meshgrid(xs, ys)` thì mặc định
ngược lại, trả về (x, y). Đây là bug "đổi trục" kinh điển của xử lý ảnh. So với `subpixel_peak` trong
`vision_toolkit/tools/pattern_match.py`.
</details>
