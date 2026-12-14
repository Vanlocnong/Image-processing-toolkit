# Thử thách 1 — Chốt xiên bị đo "nằm ngang" (mức: nhỏ)

## Triệu chứng

Hàm `goc_truc_chinh()` (file `goc_blob.py`) tính góc trục chính của blob từ mômen bậc 2.
Trên `parts.png`, chốt oval nghiêng 25° đo ra đúng 25°. Nhưng chốt xiên −60° lại đo ra một góc khác hẳn,
và lệch đúng một lượng rất "tròn". Robot gắp theo góc này sẽ kẹp vào cạnh NGẮN của chốt.

Xem tận mắt:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi6\bt1_goc_chot_xien\xem_trieu_chung.py
```

Kiểm tra lời giải:

```powershell
python -m pytest exercises\buoi6\bt1_goc_chot_xien -q
```

Chỉ sửa hàm `goc_truc_chinh` trong `goc_blob.py`.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Góc sai lệch với góc đúng bao nhiêu độ? Góc đó là trục nào của elip: dài hay ngắn?
Thử in `mu20` và `mu02` của hai chốt: chốt nào có `mu20 > mu02`, chốt nào ngược lại?
</details>

<details><summary>Tầng 2</summary>

`tan(2θ)` có chu kỳ 180°, nên từ một giá trị tan có HAI nghiệm 2θ cách nhau 180° (tức θ cách nhau 90°):
một nghiệm là trục dài, nghiệm kia là trục ngắn. Hàm `atan` chỉ trả về một nghiệm trong (−90°, 90°),
nó không biết tử số và mẫu số riêng lẻ mang dấu gì. Thông tin bị mất ở chỗ nào trong biểu thức?
</details>

<details><summary>Tầng 3</summary>

So với `weighted_moments` trong `vision_toolkit/tools/blob.py`. Cùng một lý do đã gặp ở buổi 5
(góc đường thẳng): một con số đo cần một cách biểu diễn duy nhất. Nhớ kiểm tra cả điều kiện (−90°, 90°].
</details>
