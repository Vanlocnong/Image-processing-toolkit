# Thử thách 2 — Đo "mềm" mà lại hụt diện tích (mức: vừa)

## Triệu chứng

`dien_tich_mem()` (file `dien_tich_mem.py`) là bản rút gọn của phép đo diện tích subpixel trong BlobTool.
Trên ảnh tổng hợp KHÔNG nhiễu nó đo rất đúng. Thêm nhiễu σ = 3 (như ảnh thật) thì diện tích luôn **hụt**,
và vật càng to hụt càng nhiều: đĩa r = 70 hụt hơn 100 px² (−0.7 %), tệ hơn cả cách đếm pixel thô.
Lạ ở chỗ nhiễu là ngẫu nhiên, trung bình bằng 0, vậy mà sai lại luôn cùng một dấu.

Xem tận mắt:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi6\bt2_dien_tich_mem_hut\xem_trieu_chung.py
```

Kiểm tra lời giải:

```powershell
python -m pytest exercises\buoi6\bt2_dien_tich_mem_hut -q
```

Chỉ sửa trong `dien_tich_mem.py`.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Sai số tỉ lệ với **diện tích** hay với **chu vi**? Thử chia sai số cho πr² và cho 2πr với vài bán kính.
Con số nào gần như không đổi? Nó gợi ý lỗi nằm ở pixel trong lõi vật hay ở pixel biên?
</details>

<details><summary>Tầng 2</summary>

Một pixel trong lõi vật có mức xám 200 ± 3. Trọng số của nó là bao nhiêu khi nhiễu +3? Khi nhiễu −3?
Sau `np.clip(w, 0, 1)` thì sao? Trung bình của trọng số đó còn bằng 1 không? (Tính E[min(0, n)] với n ~ N(0, σ²).)
</details>

<details><summary>Tầng 3</summary>

Pixel trong lõi chắc chắn là vật, pixel nền xa chắc chắn là nền: chỉ dải biên mới cần đo mềm.
Xem `BlobTool._process` trong `vision_toolkit/tools/blob.py` (biến `core`) và chú thích `SOFT_MARGIN`.
</details>
