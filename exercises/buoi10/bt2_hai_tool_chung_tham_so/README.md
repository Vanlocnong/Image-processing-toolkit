# Thử thách 2 — Hai tool "dùng chung" một tham số (mức: vừa)

## Triệu chứng

Job có hai Blob tool (`BlobMini` trong `tool_mini.py`): một tìm vết bẩn nhỏ (`min_area=5`), một đếm linh kiện
lớn (`min_area=500`). Chạy riêng từng tool thì đúng. Tạo cả hai trong cùng chương trình thì **cả hai đều dùng
500**: bộ tìm vết bẩn bỏ sót hết vết bẩn. Đổi tham số của tool này, tool kia đổi theo. Tạo một tool mới tinh thì nó
không bắt đầu từ mặc định 10 mà từ giá trị của tool tạo trước đó.

Xem tận mắt:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi10\bt2_hai_tool_chung_tham_so\xem_trieu_chung.py
```

Kiểm tra lời giải:

```powershell
python -m pytest exercises\buoi10\bt2_hai_tool_chung_tham_so -q
```

Chỉ sửa lớp `ToolMini` trong `tool_mini.py`.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Sau khi tạo hai tool `a`, `b`, chạy `print(a._params is b._params)` và `print(a._params is ToolMini._params)`.
Có bao nhiêu cái dict `_params` trong chương trình?
</details>

<details><summary>Tầng 2</summary>

Một biến khai báo ngay trong thân `class` (không qua `self.`) là thuộc tính của LỚP: mọi đối tượng cùng nhìn
vào một bản. Đọc `self._params` mà đối tượng chưa có bản riêng thì Python tìm lên lớp. Còn `self._params[k] = v`
là SỬA cái dict đó tại chỗ, không tạo bản riêng.
</details>

<details><summary>Tầng 3</summary>

Mỗi đối tượng cần một dict của riêng nó, tạo trong `__init__`: `self._params = dict(self.DEFAULTS)` (bản SAO,
không phải chính `DEFAULTS`). So với `Tool.__init__` trong `vision_toolkit/core/tool.py`: giá trị được gán bằng
`setattr(self, ...)` nên luôn nằm trên đối tượng. `DEFAULTS` / `PARAMS` thì để ở lớp được, vì không ai sửa chúng.
</details>
