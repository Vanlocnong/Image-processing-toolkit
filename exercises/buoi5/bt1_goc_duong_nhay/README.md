# Thử thách 1 — Góc đường thẳng "nhảy" khi vẽ ROI ngược chiều (mức: nhỏ)

## Triệu chứng

Một bạn viết hàm `goc_duong()` (file `goc_duong.py`) để báo góc của đường mà LineFinder tìm được.
Trên `edge_slanted.png`, vẽ ROI cắt ngang cạnh **từ trái sang phải** thì góc đúng.
Vẽ **từ phải sang trái** (cùng cạnh, cùng chỗ) thì góc sai một lượng rất "tròn".
Lạ là điểm trên đường vẫn y hệt, và đường vẽ lên ảnh vẫn nằm đúng chỗ.

Người vận hành ngoài chuyền sẽ vẽ ROI theo chiều nào cũng được, nên con số này phải không phụ thuộc chiều vẽ.

Xem tận mắt:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi5\bt1_goc_duong_nhay\xem_trieu_chung.py
```

Kiểm tra lời giải:

```powershell
python -m pytest exercises\buoi5\bt1_goc_duong_nhay -q
```

Chỉ sửa hàm `goc_duong` trong `goc_duong.py`. Kết quả phải theo đúng quy ước của `LineFinderTool`.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Hai góc in ra lệch nhau đúng bao nhiêu độ? Một đường thẳng (không phải tia, không phải vector) có "chiều" không?
Hai góc đó có mô tả cùng một đường không?
</details>

<details><summary>Tầng 2</summary>

Kết quả không sai về hình học, chỉ sai về **cách biểu diễn**: cùng một đường có hai cách viết góc.
Khi ROI quay 180°, trục v của ROI đổi chiều. Hàm đang cho hướng đường đi theo trục v. Một con số đo
cần một cách viết duy nhất. Docstring của `LineFinderTool` nói góc nằm trong khoảng nào?
</details>

<details><summary>Tầng 3</summary>

Đọc `normalize_line_angle` trong `vision_toolkit/tools/circle_line_fit.py`. Tự giải thích vì sao
khoảng là (−90°, 90°] chứ không phải (−180°, 180°], và vì sao đường thẳng đứng lại là chỗ phải cẩn thận
khi so hai góc (gợi ý: `line_angle_diff`).
</details>
