# Thử thách (bài tập tìm bug)

> **Đã có lời giải (21/12):** cả 16 bài buổi 4–11 đã được sửa ngay trong các file dưới đây (tìm chú thích `LỜI GIẢI`),
> test của từng bài đều xanh. Giải thích nguyên nhân gốc từng bài: [`docs/loi_giai_thu_thach_buoi4-11.pdf`](../docs/loi_giai_thu_thach_buoi4-11.pdf).
> Bản có bug gốc vẫn xem được trong lịch sử git (commit trước lời giải). Từ buổi 12 **tạm dừng** tạo bài Thử thách mới.

Mỗi buổi có 1–2 bài tập nhỏ: một đoạn code **cố ý có lỗi**, tách riêng trong `exercises/`.
Code chính trong `vision_toolkit/` và kết quả đo trong slide luôn là bản đúng, không có bug giấu.

Mỗi bài gồm:

- `README.md`: triệu chứng (như khi gặp ngoài đời) và gợi ý theo 3 tầng, mở dần khi bí.
- một file `.py` chứa bug, là chỗ bạn sửa.
- một file `test_*.py`: đỏ khi còn bug, xanh khi sửa đúng.

`pytest` thường (chạy thư mục `tests/`) không chạy các bài này, nên test bài tập đỏ không làm đỏ cả dự án.

Chạy một bài (PowerShell):

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python -m pytest exercises\buoi4\bt1_anh_xo_nghieng -q
```

Danh sách:

| Buổi | Bài | Mức |
|---|---|---|
| 4 | `bt1_anh_xo_nghieng`: ảnh xô nghiêng trong viewer | vừa |
| 4 | `bt2_keo_roi_xoay`: kéo ROI xoay bị lệch | vừa |
| 5 | `bt1_goc_duong_nhay`: góc đường thẳng nhảy khi vẽ ROI ngược chiều | nhỏ |
| 5 | `bt2_ransac_chon_it`: RANSAC chỉ giữ vài điểm | vừa |
| 6 | `bt1_goc_chot_xien`: chốt xiên bị đo "nằm ngang" | nhỏ |
| 6 | `bt2_dien_tich_mem_hut`: đo mềm mà lại hụt diện tích | vừa |
| 7 | `bt1_bao_dong_gia`: chỗ nào cũng "giống mẫu" | nhỏ |
| 7 | `bt2_dich_phai_ra_dich_xuong`: dịch sang phải, tool báo dịch xuống | vừa |
| 8 | `bt1_mau_xoay_nguoc`: vật xoay +25°, tool báo −25° | nhỏ |
| 8 | `bt2_goc_trung_binh_ve_0`: vật quanh 180°, góc trung bình ra ~0° | vừa |
| 9 | `bt1_chay_rieng_thi_dung`: chạy riêng thì đúng, import vào thì sai | nhỏ |
| 9 | `bt2_xung_dot_merge`: gỡ xung đột merge trong repo nháp (cần git) | vừa |
| 10 | `bt1_roi_ve_sai_cho`: trả điểm về hệ train thì lệch khi vật xoay | nhỏ |
| 10 | `bt2_hai_tool_chung_tham_so`: hai Blob tool dùng chung một min_area | vừa |
| 11 | `bt1_roi_lech_deu_khi_xoay`: chỉ dời thì đúng, xoay thì mọi ROI lệch cùng một vector | nhỏ |
| 11 | `bt2_thieu_dau_van_bao_ok`: tấm thiếu dấu định vị mà vẫn báo OK | vừa |

Quy ước cũ: tự tìm trước, bí thì hỏi. Nay toàn bộ lời giải nằm trong file PDF ở trên.
