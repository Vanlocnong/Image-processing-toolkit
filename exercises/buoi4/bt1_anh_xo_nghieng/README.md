# Thử thách 1 — Ảnh bị xô nghiêng trong viewer (mức: vừa)

## Triệu chứng

Một bạn viết hàm đổi ảnh NumPy → `QImage` để hiển thị (`hien_thi.py`). Thử với ảnh 320×240 thì đẹp.
Mở ảnh 321×240 thì ảnh bị **xô nghiêng**: một vạch sáng thẳng đứng biến thành mấy vạch chéo song song,
mỗi hàng lệch thêm một chút sang trái, ra khỏi mép trái thì hiện lại ở mép phải. Ảnh rộng 324 px lại bình thường.

Thuật toán đo không sai: Caliper vẫn đo đúng trên mảng NumPy. Chỉ ảnh **hiển thị** bị sai.
Nhưng nếu vẽ ROI theo ảnh hiển thị sai thì ROI sẽ đặt nhầm chỗ.

Xem tận mắt:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi4\bt1_anh_xo_nghieng\xem_trieu_chung.py
```

Kiểm tra lời giải:

```powershell
python -m pytest exercises\buoi4\bt1_anh_xo_nghieng -q
```

Chỉ sửa hàm `gray_to_qimage` trong `hien_thi.py`. Hàm `_ban_sao_an_toan` chỉ là phần đệm để bản lỗi
không đọc tràn bộ nhớ, không chứa bug.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Vì sao rộng 320 và 324 thì đúng, 321 thì sai? 320 và 324 có điểm chung gì mà 321 không có?
Mỗi hàng xuống dưới thì vạch lệch thêm bao nhiêu pixel?
</details>

<details><summary>Tầng 2</summary>

Ảnh trong bộ nhớ là một dãy byte dài, các hàng nằm nối đuôi nhau. Để biết hàng `r` bắt đầu ở byte thứ mấy,
Qt cần biết **mỗi hàng dài bao nhiêu byte**. Hàm đang không nói điều đó cho Qt. Qt tự đoán thế nào?
Tra tài liệu constructor `QImage(data, width, height, ..., format)`.
</details>

<details><summary>Tầng 3</summary>

Có một constructor `QImage` nhận thêm tham số `bytesPerLine`. Với mảng NumPy, số byte mỗi hàng nằm ở
`a.strides[0]`. Tự giải thích: lệch 3 px mỗi hàng ở ảnh 321 px là từ đâu ra?
</details>
