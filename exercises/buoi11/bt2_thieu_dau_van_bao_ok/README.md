# Thử thách 2 — Thiếu dấu định vị mà vẫn báo OK (mức: vừa)

## Triệu chứng

`DoRanh` (file `do_ranh_mini.py`) là một pipeline mini: PatternMatch tìm dấu F → Fixture → Caliper đo rãnh.
Chạy lần lượt ba tấm như trên dây chuyền:

| ảnh | thực tế | `DoRanh` báo |
|---|---|---|
| tốt, xoay 12° | tấm đúng | ok, 24.008 px |
| **thiếu dấu F**, cùng tư thế | tấm lỗi (thiếu khắc dấu) | **ok, 24.007 px** ← nguy hiểm |
| thiếu dấu F, xoay −30° | tấm lỗi | không ok, "Không tìm thấy cặp cạnh" (lý do sai) |

Tấm thiếu dấu F bị cho qua chỉ vì nó tình cờ nằm giống tấm trước. Còn khi bị loại thì lý do in ra là
"không tìm thấy cặp cạnh", người vận hành sẽ đi chỉnh Caliper thay vì nhìn ra tấm thiếu dấu.

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi11\bt2_thieu_dau_van_bao_ok\xem_trieu_chung.py
python -m pytest exercises\buoi11\bt2_thieu_dau_van_bao_ok -q
```

Chỉ sửa lớp `DoRanh`. Yêu cầu khi thiếu dấu: `ok = False`, `width = None`, `roi = None` (không đo gì cả) và
`ly_do` nói rõ là không định vị được. Ảnh tốt phía sau phải đo đúng lại bình thường.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Khi `r.pose is None`, dòng `roi = self.roi_train.transformed(self._T)` dùng `self._T` của ảnh NÀO?
</details>

<details><summary>Tầng 2</summary>

`self._T` là "trạng thái" sống qua nhiều lần `chay()`. Phép T có cần nhớ từ ảnh trước không, hay mỗi ảnh tự
tính lại được từ đầu? Biến nào thật sự phải giữ giữa các lần chạy (chỉ thứ đo lúc train)?
</details>

<details><summary>Tầng 3</summary>

Bỏ `self._T`; tính `T` là biến cục bộ trong `chay()`. Không có pose ⇒ `return` sớm với `ok=False`,
`roi=None` và lý do lấy từ `r.message` của PatternMatch. Đây đúng là nguyên tắc của `core/pipeline.py`:
Fixture lỗi ⇒ BỎ QUA các bước phụ thuộc, pipeline không giữ trạng thái giữa hai ảnh (trừ pose_train).
</details>
