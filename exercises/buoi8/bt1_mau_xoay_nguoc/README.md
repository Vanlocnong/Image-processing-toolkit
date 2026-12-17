# Thử thách 1 — Mẫu xoay ngược chiều (mức: nhỏ)

## Triệu chứng

`xoay_mau()` (file `xoay_mau.py`) tạo mẫu xoay để quét góc. Đặt vật xoay **+25°** (thuận chiều kim đồng hồ),
quét từ −40° đến +40°: điểm NCC cao nhất lại rơi vào **−25°**. Biên độ đúng, dấu sai. Nếu kết quả này đi
vào Fixture (buổi sau), mọi ROI phía sau sẽ xoay ngược với vật: lệch gấp đôi thay vì được bù.

Xem tận mắt:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi8\bt1_mau_xoay_nguoc\xem_trieu_chung.py
```

Kiểm tra lời giải:

```powershell
python -m pytest exercises\buoi8\bt1_mau_xoay_nguoc -q
```

Chỉ sửa hàm `xoay_mau` trong `xoay_mau.py`.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Lấy một điểm ở bên phải tâm, ví dụ p' − c = (3, 0). Tính tay (sx, sy) mà code hỏi lấy giá trị, với góc 90°.
Pixel ĐÍCH đó lấy màu từ đâu? Vậy điểm NGUỒN nằm bên phải tâm đã đi tới đâu?
</details>

<details><summary>Tầng 2</summary>

Có hai chiều ánh xạ: xuôi (nguồn → đích: p' = R·(p − c) + c) và ngược (đích → nguồn). Code đang viết công
thức nào, nhưng lại dùng nó cho chiều nào?
</details>

<details><summary>Tầng 3</summary>

Ánh xạ ngược phải dùng phép xoay NGHỊCH ĐẢO: p = R(−a)·(p' − c) + c. Ma trận xoay trực giao nên R(−a) = Rᵀ:
chỉ cần đổi dấu hai số hạng sin. So với `rotate_template` trong `vision_toolkit/tools/pattern_match.py`.
</details>
