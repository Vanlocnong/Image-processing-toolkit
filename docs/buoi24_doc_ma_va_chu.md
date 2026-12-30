# Buổi 24: đọc mã và đọc chữ in

![Đọc mã, đọc chữ, so hai chuỗi](images/code_ocr_concept.png)

## 1. Bài toán

Trên nhãn của một sản phẩm thường có cùng một số sê-ri ở nhiều chỗ: trong mã 2D, trong mã vạch, và in bằng chữ. Cần ba thứ:

| Cần gì | Tool | Tương ứng trong VisionPro |
|---|---|---|
| Đọc mã vạch 1D, QR, Data Matrix, PDF417, Aztec | **CodeReader** (mới) | ID Tool |
| Đọc dòng chữ in | **Ocr** (mới) | OCRMax |
| Mã và chữ in có khớp nhau không | **Gauge**, chế độ “So hai chuỗi” (mới) | so chuỗi trong ToolBlock |

Job mẫu `buoi24_ma_va_chu.json` làm cả ba trên nhãn giả lập. Mọi số sê-ri là số tự đặt (`VT…`).

## 2. Vì sao mã đáng tin hơn chữ

**Mã được thiết kế cho máy đọc.** Data Matrix và QR mang thêm các ô dư theo mã sửa lỗi Reed–Solomon. Hỏng ít thì tính ngược ra được ô đúng, hỏng quá thì phép kiểm tra
không khớp và máy biết là mình không đọc được. Mã vạch 1D không sửa được lỗi, nhưng Code 128 có một ký tự kiểm tra.

**Chữ in không có gì để tự kiểm tra.** 8 mờ đi một chút trông giống B, và không có phép tính nào nói rằng đọc sai. Vì vậy tool Ocr được dựng quanh một luật:

> **Thà ghi `?` còn hơn đoán.** Không đọc được thì hàng bị loại ra xem lại. Đọc sai thì hàng sai đi tiếp mà không ai biết.

## 3. Cách hoạt động

**CodeReader**

1. ROI xoay được nắn thành ảnh thẳng.
2. Thư viện zxing-cpp giải mã.
3. Không đọc được thì phóng to ×2 kèm làm nét, rồi tìm hướng của các vạch và xoay lại. Tắt được bằng ô *Cố đọc mã khó*.
4. Đo chất lượng: px mỗi ô, độ tương phản, và **phần sửa lỗi còn dư** (`uec`). Mã xước nhẹ vẫn đọc đúng, nhưng `uec` tụt xuống. Theo dõi số này qua từng ngày thì
   biết máy in sắp hỏng *trước khi* có hàng không đọc được.

**Ocr**

1. **Tách mực:** lấy nền giấy trừ đi ảnh, nên chỗ sáng chỗ tối vẫn tách được chữ.
2. **Cắt ký tự:** mỗi mảng mực liền nhau là một ký tự.
3. **Đưa về ô 32 × 32**, thu theo chiều cao của cả *dòng*. Nếu kéo từng ký tự cho đầy ô thì `-`, `.` và `1` thành ô đặc như nhau.
4. **So với mẫu đã dạy** bằng NCC (tương quan chuẩn hóa, giống PatternMatch), thử dịch từng nửa pixel.
5. **Hai điều kiện để nhận:** đủ giống (*Điểm tối thiểu*), và đủ nghiêng về một chữ (*Cách biệt tối thiểu*).

Vì sao cần điều kiện thứ hai? Ảnh nằm đúng giữa 8 và B thì giống cả hai trên 0.95. Điểm cao mà vẫn không biết là chữ nào. Độ cách biệt được chia cho mức khác nhau của
chính hai mẫu: 1 nghĩa là giống hệt chữ đã chọn, 0 nghĩa là đứng đúng giữa.

**Mẫu chuỗi** dùng cho cả hai tool: `#` một chữ số, `@` một chữ in hoa, `?` một ký tự bất kỳ, `*` đoạn bất kỳ. Ví dụ `VT##@#####`. Với Ocr nó còn cho biết vị trí nào là số.

## 4. Lựa chọn và đánh đổi

| Vấn đề | Các cách | Đã chọn | Vì sao và cái giá |
|---|---|---|---|
| Giải mã | Tự viết | | Mỗi loại mã là một chuẩn dài hàng trăm trang. Sai một chi tiết là đọc sai |
| | pyzbar + pylibdmtx | | Hai thư viện cho 1D/QR và Data Matrix, cần kèm DLL khi đóng gói |
| | **zxing-cpp** | ✔ | Một thư viện khoảng 2 MB, chạy ngoại tuyến, giấy phép Apache 2.0. Cái giá: đây là phần **không tự viết** |
| Đọc chữ | Tesseract | | Tốt cho văn bản, nặng, khó nói vì sao đọc sai một ký tự |
| | Mạng nơ-ron | | Nhiều font, chữ khó. Cần dữ liệu, khó giải thích, gói cài lớn |
| | **Dạy bộ chữ** (tự viết) | ✔ | Một máy in chỉ có một font. Sai thì nhìn được điểm và chữ dễ nhầm. Cái giá: đổi font phải dạy lại |
| Mã không đọc được, so chuỗi ra gì | KHÔNG ĐẠT | | Lẫn với lỗi in nhầm |
| | **LỖI** | ✔ | Không có gì để so thì không kết luận. Cả hai đều không bao giờ là ĐẠT |

Hai loại mã ITF và Codabar không nằm trong *auto*, vì chúng gần như không tự kiểm tra và dễ đọc ra từ vân ảnh. Cần thì chọn đích danh.

## 5. Kiểm chứng

![Kết quả đo](images/validate_code_ocr.png)

Chạy lại: `python scripts\validate_code_ocr.py`, khoảng 1 phút.

**Mã** (mỗi điểm 24 góc xoay):

- Data Matrix và QR từ **1.6 px mỗi ô** trở lên: đọc đúng 24/24. Data Matrix dưới mức đó: 0/24. Khi chọn camera nên lấy ít nhất 3 px mỗi ô để có dự phòng.
- Code 128 từ 1.4 px mỗi vạch: 24/24. Tắt *Cố đọc mã khó* thì chỉ còn các góc gần thẳng.
- Đọc sai: **0 / 1152** lần chạy.

**Chữ** (hai font, chữ cao 14 và 18 px, khoảng 1200 ký tự cho mỗi kiểu ảnh và mỗi cách dạy):

- Dạy ba mẫu lệch nhau phần lẻ pixel tốt hơn hẳn một mẫu: trên ảnh mờ, số `?` giảm từ 23 % còn 7 %, đọc sai từ 1.0 % còn 0.1 %.
- Chữ cao 18 px, dạy ba mẫu: không đọc sai ký tự nào trong 3000 ký tự. Lần đọc sai còn lại là ở chữ 14 px bị mờ. Nên để chữ cao **từ 18 px**.

**Job mẫu:** đúng kết luận trên cả 9 nhãn, gồm in nhầm hai số cuối, mất ký tự, ký tự nhòe và mã hỏng. Chuột giả lập trên viewer: 31/31 bước đúng.

![Nhãn in nhầm hai số cuối](images/buoi24/c1_loi_in_nham.png)

## 6. Giới hạn cần biết

1. **Ký tự chưa dạy có thể đọc thành chữ gần giống mà điểm vẫn cao.** Thử bỏ từng ký tự khỏi bộ chữ rồi đọc chính nó: 14 trong 36 trường hợp bị đọc nhầm (8 thành B, S thành 5, D thành O…),
   điểm tới 0.986, nên không ngưỡng nào chặn được. Cách chặn: **dạy đủ các ký tự có thể gặp, và đặt mẫu chuỗi**. Khung Bộ chữ có dòng CHÚ Ý khi còn thiếu.
2. **Không đặt mẫu chuỗi thì mất ký tự đầu hoặc cuối không ai biết**, vì tool không biết dòng chữ phải dài bao nhiêu.
3. **Chưa thử ảnh chụp thật.** Mọi con số ở trên là ảnh giả lập. Bạn thử được ngay ở nhà: chụp mã vạch trên một hộp bánh hay chai nước, không cần máy in hay thước.
4. Vị trí của mã sai khoảng 1 px: đủ để dời ROI, không dùng để đo. Khung của mã 1D là những dòng quét đọc được, không phải cả chiều cao vạch.
5. Excel tự bỏ số 0 ở đầu nếu số sê-ri chỉ toàn chữ số. File CSV vẫn đúng, hãy nhập cột đó dưới dạng Text.
6. Chưa đọc được: chữ viết tay, nhiều dòng một lúc, chữ uốn theo cung tròn, mã khắc chấm (dot peen).

## 7. Thay đổi trong code

| | File | Nội dung |
|---|---|---|
| Thêm | `tools/code_reader.py` | `CodeReaderTool`, `find_codes` (thử lại khi khó), `bar_angles` (tìm hướng vạch) |
| Thêm | `tools/ocr.py` | `OcrTool`, `Glyph`, `ink_image`, `segment`, `normalize`, `classify`, `separation`, `conflicts` |
| Thêm | `core/patch.py`, `core/text_rule.py` | `straight_patch` nắn ROI xoay; `compile_rule` mẫu chuỗi |
| Thêm | `gui/font_box.py` | `FontBox`: khung Bộ chữ |
| Thêm | `samples/generate_label.py`, `samples/ma_va_chu/`, `jobs/buoi24_ma_va_chu.json` | 9 nhãn, 3 ảnh bảng chữ, job mẫu |
| Thêm | `scripts/validate_code_ocr.py`, `scripts/capture_buoi24.py`, `scripts/ui_map_buoi24.py` | số liệu mục 5, chuột giả lập, bản đồ UI |
| Thêm | `tests/test_code_reader.py`, `tests/test_ocr.py`, `tests/test_code_ocr_job.py` | 100 test mới |
| Sửa | `tools/gauge.py` | chế độ `text`, `edit_distance`, `text_from_result` |
| Sửa | `core/terminals.py`, `core/params.py`, `core/pipeline.py`, `core/job_edit.py` | kiểu dữ liệu chuỗi (`TEXT`), tham số chữ, [Outputs] nhận chuỗi |
| Sửa | `io/result_logger.py` | chuỗi vào CSV, không tính trung bình |
| Sửa | `gui/viewer.py`, `gui/tool_registry.py`, `gui/job_tree.py` | hai tool mới, ô nhập chữ, dạy và sửa bộ chữ trong job |
| Sửa | `gui/image_view.py` | nền nhãn đục hơn: chữ in trên ảnh không còn lộ qua chữ của nhãn |
| Sửa | `gui/self_test.py`, `doctor.py`, `dong_goi/*`, `pyproject.toml`, `requirements-lock.txt` | thêm zxing-cpp vào môi trường và bản .exe, bản .exe tự kiểm tra cả đọc mã |
| Sửa | `scripts/ui_map.py`, `tests/synthetic.py`, `tests/test_tool_standard.py` | chụp được khung ảnh; vẽ nhãn giả lập; kiểu tham số mới |

Không xóa hàm hay file nào. Các thuật toán đo cũ không đổi.

## 8. Hướng dẫn review trên viewer

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git switch main                                  # về nhánh chính
git pull                                         # tải bản mới nhất
python -m pip install -e ".[dev,gui]"            # cài thư viện mới zxing-cpp (chỉ cần một lần)
python -m pytest -q                              # chạy test, mong đợi 928 passed, vài phút
python -m vision_toolkit.gui.viewer              # mở viewer
```

**A. Đọc mã**

1. File ▸ Ảnh mẫu ▸ *Nhãn có mã và chữ in (buổi 24)* ▸ `train.png`. Ô Tool chọn **CodeReader**.
2. Không vẽ ROI, bấm **Run**: tìm thấy hai mã, cùng nội dung `VT24A00187`.
3. Kéo ROI quanh mã vuông. Gõ `VT##@#####` vào *Mẫu chuỗi*: ĐẠT. Đổi thành `AB*`: khung chuyển đỏ.
4. Mở `tot_xuoc_nhe.png`: mã xước vẫn đọc được, dòng tóm tắt cho thấy khả năng sửa lỗi còn dư đã giảm.

**B. Dạy bộ chữ rồi đọc**

1. Ô Tool chọn **Ocr**. Mở `bang_chu_1.png`, kéo ROI quanh dòng số: mỗi chữ số có đúng một khung.
2. Gõ `012345678` (cố tình thiếu 9), bấm **Dạy từ ROI**: viewer từ chối và nói rõ lý do.
3. Gõ đủ `0123456789`, bấm lại. Làm tương tự với hai dòng chữ cái, rồi với `bang_chu_2.png` và `bang_chu_3.png`.
4. Mở `train.png`, kéo ROI quanh số sê-ri: đọc ra `VT24A00187`.
5. Gõ `8` vào ô của khung Bộ chữ, bấm **Bỏ các ký tự này**: kết quả thành `VT24A001B7`. Đây là giới hạn số 1 ở mục 6, và khung Bộ chữ báo CHÚ Ý.
6. Đặt *Mẫu chuỗi* `VT##@#####`: kết quả thành `VT24A001?7`, KHÔNG ĐẠT. Mẫu chuỗi đã chặn được lỗi đó.

![Bộ chữ đã dạy và kết quả đọc](images/buoi24/b4_doc_duoc.png)

**C. So mã với chữ in**

1. Ctrl+Shift+P, mở `buoi24_ma_va_chu.json`. Mở lần lượt các nhãn trong thư mục `samples\ma_va_chu`: tên bắt đầu bằng `tot_` ra ĐẠT, `loi_` thì không.
2. Ở `loi_in_nham.png`: Thêm bước ▸ **Gauge: So hai chuỗi**. Kéo *Nội dung* của `ma_1d` vào *Chuỗi 1*, *Chuỗi* của `chu_in` vào *Chuỗi 2*: báo 2 ký tự khác.

![Kéo chuỗi vào Gauge](images/buoi24/c2_keo_chuoi.png)

3. Bấm **Cả thư mục…**, chọn `samples\ma_va_chu`, Chạy: 5 ĐẠT, 3 KHÔNG ĐẠT, 1 LỖI. File `ket_qua.csv` có cột số sê-ri.

Muốn máy tự làm lại các bước trên và chụp ảnh: `python scripts\capture_buoi24.py`.

## 9. Bản đồ UI mới của buổi 24

Mọi thứ mới trên giao diện đều có số khoanh trên ảnh, và cùng số đó trong bảng bên dưới. Ảnh chụp từ viewer thật trên Linux, nên viền nút và phông chữ trên Windows
hơi khác. Chụp lại: `python scripts\ui_map_buoi24.py`.

Ngoài các chỗ có số: nền của mọi nhãn trên ảnh đục hơn trước, để chữ in trên vật không lộ qua chữ của nhãn.

### Tool CodeReader: tham số

Mở ra: ô Tool chọn CodeReader, mở ảnh `train.png`, bấm Run.

![Tool CodeReader: tham số](images/buoi24/ui/01_tool_codereader.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 1 | Ô chọn tool | Có thêm hai tool: **CodeReader** và **Ocr**. |
| 2 | Loại mã | auto = mọi loại thường gặp. Biết chắc loại nào thì chọn đúng loại đó: nhanh hơn, không đọc lạc sang mã khác. |
| 3 | Mẫu chuỗi | `#` một chữ số, `@` một chữ in hoa, `?` một ký tự bất kỳ, `*` đoạn bất kỳ. Trống = nội dung nào cũng nhận. |
| 4 | Số mã mong đợi | “Ít nhất 1”, hoặc đúng bằng một số. |
| 5 | Cố đọc mã khó | Đọc thẳng không được thì phóng to, làm nét, xoay rồi đọc lại. Tắt khi cần nhanh và ảnh luôn đẹp. |

### Kết quả đọc mã trên ảnh

Mở ra: như trên.

![Kết quả đọc mã trên ảnh](images/buoi24/ui/02_ket_qua_ma.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 6 | Khung quanh mã | Xanh = khớp mẫu chuỗi, đỏ = không khớp. Với mã vạch 1D, khung là những dòng quét đọc được, không phải cả chiều cao vạch. |
| 7 | Nhãn | Nội dung đọc được. Phím L đổi kiểu nhãn, kiểu Đầy đủ có thêm loại mã. |

### Khung Bộ chữ khi số ký tự không khớp

Mở ra: vẽ ROI quanh dòng số, gõ thiếu một chữ, bấm Dạy từ ROI.

![Khung Bộ chữ khi số ký tự không khớp](images/buoi24/ui/03_go_thieu.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 8 | Dòng báo màu đỏ | Không dạy gì cả: lệch một chữ thì mọi chữ sau đó học sai tên. Các khung trên ảnh cho thấy chương trình tách chữ thế nào. |

### Khung Bộ chữ

Mở ra: ô Tool chọn Ocr. Khung này chỉ hiện với tool Ocr.

![Khung Bộ chữ](images/buoi24/ui/04_bo_chu.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 9 | Ô gõ dòng chữ | Gõ đúng dòng chữ đang nằm trong ROI, theo thứ tự trái sang phải. |
| 10 | Dạy từ ROI | Tách dòng chữ, gán tên từng ký tự, thêm vào bộ chữ. Mẫu trùng hệt thì không thêm. |
| 11 | Bỏ các ký tự này | Bỏ mọi mẫu của các ký tự đang gõ ở ô trên. Dùng khi lỡ dạy sai tên. |
| 12 | Xóa hết | Có hỏi lại trước khi xóa. |
| 13 | Các mẫu đã dạy | Hình là mẫu, chữ nhỏ bên dưới là tên. Hai thứ phải là cùng một ký tự. |
| 14 | Tóm tắt | Đã dạy bao nhiêu, còn thiếu ký tự nào, cặp nào giống nhau dễ nhầm. |

### Tool Ocr: tham số

Mở ra: khung Tham số khi chọn Ocr.

![Tool Ocr: tham số](images/buoi24/ui/05_tham_so_ocr.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 15 | Màu chữ | dark = chữ tối trên nền sáng, light = ngược lại. |
| 16 | Mẫu chuỗi | Như ở CodeReader. Vị trí `#` chỉ so với chữ số, vị trí `@` chỉ so với chữ cái, nên 0 và O không còn lẫn nhau. |
| 17 | Điểm tối thiểu | Giống mẫu tới mức nào mới nhận. |
| 18 | Cách biệt tối thiểu | Phải nghiêng hẳn về một ký tự. Lưng chừng thì ghi `?`. |
| 19 | Bù sáng không đều | Tắt khi nét chữ rất dày. |
| 20 | Ngưỡng mực | Để Tự động trừ khi tách chữ sai. |
| 21 | Tương phản tối thiểu | Nhạt hơn thế thì coi như không có chữ. |
| 22 | Mảng nhỏ nhất | Bỏ bụi. |
| 23 | Nối nét rời | Cho chữ in phun dạng chấm. |
| 24 | Ký tự rộng nhất | Tách hai chữ dính nhau. |

### Khung Bộ chữ khi thiếu ký tự dễ nhầm

Mở ra: gõ 8, bấm Bỏ các ký tự này.

![Khung Bộ chữ khi thiếu ký tự dễ nhầm](images/buoi24/ui/06_canh_bao.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 25 | Dòng CHÚ Ý | Chưa dạy 8 thì 8 có thể bị đọc thành B mà điểm vẫn cao. Dạy cho đủ, hoặc đặt Mẫu chuỗi. |

### Ký tự không chắc trên ảnh

Mở ra: đặt Mẫu chuỗi `VT##@#####`, bỏ số 8 khỏi bộ chữ rồi đọc `train.png`.

![Ký tự không chắc trên ảnh](images/buoi24/ui/07_ky_tu_khong_chac.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 26 | Khung đỏ của một ký tự | Nó giống B nhất, mà mẫu chuỗi đòi chữ số ở đây. Bảng Kết quả ghi lý do. |
| 27 | `?` trong nhãn | Không đoán bừa: có `?` thì tool KHÔNG ĐẠT. |

### Cây tool: đầu ra là chuỗi

Mở ra: mở job `buoi24_ma_va_chu.json` và ảnh `loi_in_nham.png`.

![Cây tool: đầu ra là chuỗi](images/buoi24/ui/08_cay_chuoi.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 28 | Chuỗi | Kiểu dữ liệu mới. Kéo được sang Gauge so chuỗi hoặc [Outputs], không kéo được vào chỗ cần số. |
| 29 | worst_score | Điểm của ký tự kém nhất dòng. Tụt dần theo ngày là dấu hiệu máy in sắp hỏng. |

### Cây tool: Gauge so hai chuỗi

Mở ra: cùng job đó.

![Cây tool: Gauge so hai chuỗi](images/buoi24/ui/09_gauge_chuoi.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 30 | Chuỗi 1, Chuỗi 2 | Hai đầu vào nhận chuỗi từ CodeReader hoặc Ocr. |
| 31 | “ký tự khác” | Số ký tự phải sửa để chuỗi này thành chuỗi kia. 0 = giống hệt. |
| 32 | Cột chuỗi trong [Outputs] | Ghi thẳng số sê-ri vào `ket_qua.csv`. |

### Menu Thêm bước

Mở ra: bấm nút Thêm bước.

![Menu Thêm bước](images/buoi24/ui/10_menu_them_buoc.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 33 | Gauge: So hai chuỗi (mã và chữ in có giống nhau không) | Thêm Gauge so chuỗi, rồi kéo hai chuỗi vào. |

### Menu ảnh mẫu

Mở ra: File ▸ Ảnh mẫu.

![Menu ảnh mẫu](images/buoi24/ui/11_menu_anh_mau.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 34 | Nhãn có mã và chữ in (buổi 24) | 9 nhãn giả lập và 3 ảnh bảng chữ để dạy. |
