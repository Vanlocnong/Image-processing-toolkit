# Buổi 23: code Python trong job

![Tab Code, bước Script và các luật an toàn](images/code_concept.png)

## 1. Bài toán

Tool có sẵn không thể biết hết mọi luật của một sản phẩm. Hai ví dụ trên tấm chi tiết giả lập:

| Cần gì | Vì sao tool có sẵn chưa đủ | Cách làm ở buổi này |
|---|---|---|
| Khe hở khi lắp chốt 23.80 px vào rãnh | Caliper chỉ cho bề rộng rãnh | Tab **Code** của Caliper: `khe_ho = width − 23.80` |
| Hai lỗ phải to bằng nhau, lệch không quá 0.15 px | Mỗi Gauge chỉ xét một lỗ, từng lỗ vẫn có thể nằm trong dung sai | Bước **Script** nhận hai bán kính và tự kết luận |

Đây là phần tương ứng với code C# trong VisionPro. Dự án dùng Python vì cả bộ công cụ viết bằng Python. Giai đoạn cây tool trực quan (buổi 20 đến 23) xong ở đây.

## 2. Cách viết

**Tab Code của một tool** chạy ngay sau khi tool đo xong:

```python
UNITS = {"khe_ho": "px"}                     # tùy chọn: đơn vị để hiển thị

def after_run(ctx):
    chot = 23.80
    ctx.out["khe_ho"] = ctx.result["width"] - chot
```

**Bước Script** nhận số từ nhiều bước phía trên, và được phép kết luận:

```python
def run(ctx):
    ctx.out["chenh"] = abs(ctx.inp["r_trai"] - ctx.inp["r_phai"])
    ctx.passed = ctx.out["chenh"] <= 0.15
```

`ctx` (context) là gói đồ mà viewer đưa cho code trên mỗi ảnh:

| Trong code | Là gì |
|---|---|
| `ctx.result["width"]` | Số đo gốc của tool, chỉ đọc |
| `ctx.pose`, `ctx.tool_passed` | Vị trí, góc và kết luận của tool, chỉ đọc |
| `ctx.inp["r_trai"]` | Đầu vào của bước Script, nhận qua dây |
| `ctx.out["ten"] = ...` | Tạo một đầu ra mới |
| `ctx.passed = ...` | Kết luận, chỉ có ở bước Script |

**Vì sao tên đầu ra phải viết thẳng trong ngoặc vuông?** Cây tool cần biết có đầu ra nào để bạn nối dây, kể cả khi chưa mở ảnh. Chương trình đọc tên từ *cây cú pháp* của
code (module `ast` của Python), tức là đọc cấu trúc câu lệnh mà không chạy nó. Tên nằm trong một biến thì phải chạy mới biết, nên bị từ chối.

## 3. Luật an toàn

1. **Số đo gốc không đổi được.** Ghi đè hoặc đặt đầu ra trùng tên số gốc đều là lỗi. Nhìn CSV luôn biết số nào do tool đo, số nào do code tính.
2. **Code hỏng thì bước đó LỖI.** Gồm: lỗi khi chạy, ra NaN, quên gán đầu ra, quá 1 giây. Không dùng số của ảnh trước.
3. **Code của tool không đổi kết luận của tool.** Muốn kết luận thì nối đầu ra sang Gauge, hoặc dùng bước Script. Kết luận luôn nằm ở một bước nhìn thấy được trên cây.
4. **Job lạ thì hỏi trước.** File job có code chưa từng được cho phép trên máy này thì viewer cho xem toàn bộ code rồi mới hỏi. Mặc định là không chạy.

> **Luật 4 là lớp bảo vệ thật sự, không phải danh sách hàm bị cấm.** Code đã được cho phép có quyền như mọi chương trình trên máy, ví dụ `numpy` ghi được file.
> Danh sách hàm chỉ để tránh lỡ tay. Đừng cho chạy code của người bạn không tin.

Viewer nhớ đoạn code đã cho phép bằng mã băm SHA-256 (một "dấu vân tay" của nội dung). Code đổi một chữ thì dấu vân tay đổi, nên viewer hỏi lại. Job mẫu của dự án
(tên bắt đầu bằng `buoi` hoặc `vidu_` trong thư mục `jobs`) không bị hỏi.

## 4. Kiểm chứng

- Job mẫu `buoi23_code.json` cho kết luận đúng đáp án trên cả 12 ảnh tấm chi tiết giả lập. Phần code thêm chưa tới 0.5 ms mỗi ảnh.
- `loi_lo_nho.png`: hai bán kính chênh 0.50 px, Script báo KHÔNG ĐẠT. `train.png`: chênh 0.003 px, ĐẠT.
- Chuột và phím giả lập trên viewer: 19/19 kiểm tra đúng, gồm gõ code, kéo dây, gõ sai tên, vòng lặp vô tận và job lạ.

![Bước Script trên ảnh có lỗ nhỏ](images/buoi23/b2_script.png)

## 5. Lựa chọn và đánh đổi

| Vấn đề | Cách khác | Đã chọn | Vì sao và cái giá |
|---|---|---|---|
| Đầu ra | Cho cả điểm, đường thẳng | Chỉ số | Nối được ngay vào Gauge, tham số, CSV. Chưa tạo được điểm để làm Fixture |
| Code thấy gì | Đưa cả ảnh vào | Chỉ kết quả đo | Code xử lý ảnh nên là một Tool có test riêng. Cái giá là không thử nhanh thuật toán ảnh trong job |
| Chặn code lạ | Lồng cách ly thật | Hỏi trước khi chạy | Python không có lồng cách ly đáng tin trong cùng một chương trình. Cái giá là bạn phải đọc code |
| Quá giờ | Chạy ở tiến trình riêng | Đếm giờ theo từng dòng code | Nhanh, không phải chép dữ liệu. Cái giá: một lệnh `numpy` hay `cv2` chạy lâu chỉ bị dừng sau khi lệnh đó xong |

## 6. Thay đổi trong code

| | File | Nội dung |
|---|---|---|
| Thêm | `core/script.py` | `Script`, `ScriptError`, `ScriptRun`, `run_tool_script`, `run_step_script`: kiểm tra và chạy code |
| Thêm | `gui/code_panel.py` | `CodeEdit` (ô soạn), `CodePanel` (tab Code), `AllowCodeDialog` (hộp hỏi trước) |
| Thêm | `gui/code_trust.py` | `trusted`, `remember`: nhớ đoạn code đã được cho phép |
| Thêm | `jobs/buoi23_code.json` | job mẫu có tab Code và bước Script |
| Thêm | `tests/test_script.py`, `tests/test_script_viewer.py` | 75 test mới |
| Thêm | `scripts/capture_buoi23.py`, `scripts/ui_map_buoi23.py` | kịch bản chuột giả lập, bản đồ UI ở mục 9 |
| Sửa | `core/pipeline.py` | `ScriptStep`, `ToolStep.code`, `code_allowed`, `codes`, `add_script`; file job version 6 chỉ khi có code, job cũ giữ nguyên version |
| Sửa | `core/job_edit.py` | `set_code`, `new_script`, `add_script_input`, `rename_script_input` |
| Sửa | `core/links.py`, `core/terminals.py`, `core/tool.py`, `core/__init__.py` | `ScriptInput`, đầu nối của code và Script, đơn vị của đầu ra từ code |
| Sửa | `tools/gauge.py`, `io/result_logger.py`, `io/job_config.py`, `io/pipeline_file.py` | đơn vị và cột CSV cho số từ code |
| Sửa | `gui/viewer.py`, `gui/job_tree.py`, `gui/batch_dialog.py`, `gui/app_paths.py`, `gui/self_test.py` | tab Code, kéo dây vào Script, hỏi trước, bản .exe tự kiểm tra cả code |
| Sửa | `scripts/ui_map.py`, `scripts/ui_map_buoi22.py`, `tests/test_job_tree.py` | số đặt được ở lề trên; nhận dòng gợi ý mới; test cây biết bước Script |

Không xóa hàm hay file nào. Thuật toán đo không đổi.

## 7. Hướng dẫn review trên viewer

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git switch main                                  # về nhánh chính
git pull                                         # tải bản mới nhất
python -m pytest -q                              # chạy test, mong đợi 828 passed, vài phút
python -m vision_toolkit.gui.viewer              # mở viewer
```

**A. Viết code cho một tool**

1. Ctrl+Shift+P, mở `buoi12_do_luong.json`. Mở ảnh `samples\plate\train.png`.
2. Trên cây, chuột phải `be_rong_ranh`, chọn **Viết code…**. Xóa mẫu, gõ:
   ```python
   def after_run(ctx):
       ctx.out["khe_ho"] = ctx.result["width"] - 23.8
   ```
3. Bấm **Chạy thử trên ảnh này**: hiện `khe_ho = 0.2005…`. Job chưa đổi.
4. Bấm **Áp dụng vào job**: dưới `be_rong_ranh` có thêm dòng *khe_ho (từ code)*. Kéo dòng này sang một Gauge mới (Thêm bước ▸ Gauge: Một số đo có sẵn).

![Kéo đầu ra từ code sang Gauge](images/buoi23/a3_keo_sang_gauge.png)

**B. Bước Script**

1. Thêm bước ▸ **Script: code Python tự viết**. Bước mới báo LỖI vì chưa có code: job dựng dở không được ra ĐẠT.
2. Kéo *r* của `lo_trai` và *r* của `lo_phai` thả lên tên `script_1`.
3. Bấm đúp `script_1`, gõ:
   ```python
   def run(ctx):
       ctx.out["chenh"] = abs(ctx.inp["lo_trai_r"] - ctx.inp["lo_phai_r"])
       ctx.passed = ctx.out["chenh"] <= 0.15
   ```
4. Áp dụng vào job. `train.png` thì bước này ĐẠT, `loi_lo_nho.png` thì KHÔNG ĐẠT.

**C. Cố tình làm sai**

1. Trong code của `be_rong_ranh`, sửa `width` thành `widht`, bấm Chạy thử: dòng sai tô đỏ, thông báo kể các tên đang có.
2. Thêm dòng `while True: pass`, bấm Chạy thử: sau 1 giây viewer báo quá giờ, không treo. Bấm **Thôi**, job còn nguyên.

![Gõ sai tên số đo](images/buoi23/c1_sai_ten.png)

**D. Job lạ**

1. Chép `vision_toolkit\jobs\buoi23_code.json` ra Desktop, đổi tên thành `job_la.json`, rồi mở bằng Ctrl+Shift+P.
2. Viewer cho xem code và hỏi. Chọn **Không chạy code**: job mở được nhưng LỖI. Vào Pipeline ▸ *Cho phép chạy code trong job…* để đổi ý.

Muốn máy tự làm lại các bước trên và chụp ảnh: `python scripts\capture_buoi23.py`.

## 8. Chưa kiểm chứng và giới hạn

- Kiểm chứng trên ảnh giả lập. Thao tác bằng tay trên Windows (gõ, phông chữ, tốc độ) cần bạn thử.
- Đầu ra của code chỉ là số. Code không thấy ảnh. Gauge và Fixture không có tab Code, muốn tính thêm từ chúng thì dùng bước Script.
- Số do code tính không tự đổi sang mm. Muốn mm thì nối Gauge đo bằng mm vào Script.

## 9. Bản đồ UI mới của buổi 23

Mọi thứ mới trên giao diện đều có số khoanh trên ảnh, và cùng số đó trong bảng bên dưới. Ảnh chụp từ viewer thật trên Linux, nên viền nút và phông chữ trên Windows
hơi khác. Chụp lại: `python scripts\ui_map_buoi23.py`.

### Tổng quan: chỗ nào trên cửa sổ có thay đổi

Mở ra: mở `buoi23_code.json`, chuột phải `be_rong_ranh` ▸ Viết code….

![Tổng quan: chỗ nào trên cửa sổ có thay đổi](images/buoi23/ui/01_tong_quan.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| A | Menu Pipeline | Thêm mục cho phép chạy code. |
| B | Cây tool | Đầu ra từ code, bước Script, menu chuột phải mới. |
| C | Dòng gợi ý | Đổi chữ: bấm đúp tool để sửa tham số, ROI, code. |
| D | Khung “Đang sửa bước …” | Có từ buổi 22, giờ nằm trên cả hai tab: Áp dụng lấy cả tham số, ROI và code. |
| E | Hai tab Tool và Code | Tab Tool là bảng cũ. Tab Code là mới. |

### Cây tool: đầu ra do code tạo

Mở ra: mở job `buoi23_code.json` và ảnh `train.png`.

![Cây tool: đầu ra do code tạo](images/buoi23/ui/02_dau_ra_tu_code.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 1 | Số đo gốc | Do Caliper đo. Code đọc được nhưng không sửa được. |
| 2 | Đầu ra có chữ “(từ code)” | Kéo dây được như đầu ra thường: sang Gauge, tham số, Script, [Outputs]. |

### Cây tool: bước Script

Mở ra: cuộn cây xuống cuối.

![Cây tool: bước Script](images/buoi23/ui/03_buoc_script.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 3 | Dòng tên bước Script | Thả một số vào đây để thêm đầu vào. Bấm đúp để viết code. Chấm xanh, đỏ như bước khác. |
| 4 | Một đầu vào | Tên dùng trong code: `ctx.inp["r_trai"]`. F2 hoặc bấm đúp để đổi tên, Delete để bỏ. |
| 5 | Một đầu ra | Sinh ra từ dòng `ctx.out["chenh"] = ...` trong code. |
| 6 | passed | Chỉ có khi code gán `ctx.passed`. Kết luận này tính vào kết luận chung của ảnh. |

### Bước Script vừa thêm

Mở ra: Thêm bước ▸ Script: code Python tự viết.

![Bước Script vừa thêm](images/buoi23/ui/04_script_moi.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 7 | “kéo số cần dùng vào đây” | Chưa có code thì bước báo LỖI, để job dựng dở không bao giờ ra ĐẠT. |

### Đang kéo một số vào bước Script

Mở ra: giữ chuột ở *measured* của `g_kc_2lo` rồi kéo xuống `script_1`.

![Đang kéo một số vào bước Script](images/buoi23/ui/05_dang_keo.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 8 | Dòng tên sáng xanh | Thả vào đây để thêm đầu vào. |

### Menu Thêm bước

Mở ra: bấm nút Thêm bước.

![Menu Thêm bước](images/buoi23/ui/06_menu_them_buoc.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 9 | Script: code Python tự viết | Thêm bước Script ở cuối job, nơi nối được với mọi bước. |

### Menu chuột phải trên tên tool

Mở ra: chuột phải lên tên `be_rong_ranh`. Bước Script cũng có dòng này.

![Menu chuột phải trên tên tool](images/buoi23/ui/07_menu_tool.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 10 | Viết code… | Mở thẳng tab Code của bước đó. |

### Menu chuột phải trên một đầu vào của Script

Mở ra: chuột phải lên `r_trai` của `hai_lo_deu`.

![Menu chuột phải trên một đầu vào của Script](images/buoi23/ui/08_menu_dau_vao.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 11 | Nối từ | Đổi sang số đo khác, tên trong code giữ nguyên. |
| 12 | Đổi tên đầu vào… | Tên trong code được sửa theo. |
| 13 | Bỏ đầu vào này | Code còn dùng tên đó thì bước báo LỖI. |

### Menu Pipeline

Mở ra: bấm Pipeline.

![Menu Pipeline](images/buoi23/ui/09_menu_pipeline.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 14 | Cho phép chạy code trong job… | Đổi ý sau khi đã mở job mà không cho chạy code. |

### Tab Code

Mở ra: bấm đúp một tool rồi bấm tab Code, hoặc chuột phải ▸ Viết code….

![Tab Code](images/buoi23/ui/10_tab_code.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 15 | Tab Tool / Code | Tool: tham số và ROI. Code: đoạn chạy ngay sau khi tool đo xong. |
| 16 | Code đọc được | Mọi kết quả của tool và giá trị trên ảnh này. Bấm đúp để chèn vào chỗ con trỏ. |
| 17 | Ô soạn code | Enter giữ mức thụt lề, Tab thêm 4 dấu cách, Ctrl+Z hoàn tác trong ô này. |
| 18 | Kiểm tra code | Chỉ đọc code, chưa chạy: cú pháp và tên các đầu ra. |
| 19 | Chạy thử trên ảnh này | Chạy một lần với số trên ảnh đang mở. Job chưa đổi. |
| 20 | Thông báo | Giá trị các đầu ra, dòng `print`, hoặc lỗi. |

### Tab Code khi code có lỗi

Mở ra: gõ sai `width` thành `widht`, bấm Chạy thử trên ảnh này.

![Tab Code khi code có lỗi](images/buoi23/ui/11_code_loi.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 21 | Dòng lỗi tô nền đỏ | Hết tô khi bạn gõ tiếp. |
| 22 | Lỗi ở dòng nào, vì sao | Kể luôn những tên đang có để chép lại cho đúng. |

### Tab Code khi không sửa bước nào

Mở ra: bấm tab Code khi chưa bấm đúp bước nào.

![Tab Code khi không sửa bước nào](images/buoi23/ui/12_tab_code_trong.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 23 | Dòng hướng dẫn | Các ô bên dưới bị khóa cho tới khi chọn một bước. |

### Hộp “Job này có code Python”

Mở ra: mở một file job có code chưa từng được cho phép trên máy này.

![Hộp “Job này có code Python”](images/buoi23/ui/13_hoi_truoc.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 24 | Bước nào có code, rủi ro gì | Code chạy với quyền của bạn trên máy. |
| 25 | Toàn bộ code | Chỉ để đọc trước khi quyết định. |
| 26 | Cho chạy code | Nhớ đoạn code này, lần sau không hỏi. Code bị sửa thì hỏi lại. |
| 27 | Không chạy code | Mặc định. Job vẫn mở, các bước có code báo LỖI. |

### Đầu khung Pipeline khi code chưa được phép chạy

Mở ra: chọn Không chạy code ở hộp trên.

![Đầu khung Pipeline khi code chưa được phép chạy](images/buoi23/ui/14_chua_cho_phep.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 28 | “code chưa được phép chạy” | Cho phép sau bằng menu Pipeline ▸ Cho phép chạy code trong job…. |

### Hộp nhập “Đổi tên đầu vào”

Mở ra: F2 hoặc bấm đúp một đầu vào của bước Script. Tiêu đề cửa sổ: “Đổi tên đầu vào”.

![Hộp nhập “Đổi tên đầu vào”](images/buoi23/ui/15_doi_ten_dau_vao.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 29 | Tên mới | Chỉ gồm chữ, số, dấu _. Trong code, `ctx.inp["tên cũ"]` được đổi theo. |
