# Buổi 22: số đo làm tham số, chọn số báo ra, sửa tool trong job

![Số đo đi qua công thức và giới hạn rồi mới thành tham số](images/param_link_concept.png)

## 1. Bài toán

Job buổi 12 tìm vết bẩn bằng ngưỡng cố định 160. Ngưỡng đó chỉ đúng với độ sáng đèn lúc train. Đèn đổi thì sai theo cả hai hướng:

| Ảnh giả lập (`samples/anh_sang`) | Đáp án | Ngưỡng cố định 160 | Ngưỡng theo nền |
|---|---|---|---|
| `tot_den_080`, tấm sạch, đèn 80 % | ĐẠT | KHÔNG ĐẠT (báo hỏng oan) | ĐẠT |
| `vet_den_135`, có vết bẩn, đèn 135 % | KHÔNG ĐẠT | ĐẠT (bỏ lọt) | KHÔNG ĐẠT |
| `den_hong_040`, đèn hỏng, 40 % | LỖI | KHÔNG ĐẠT, nhưng sai lý do: coi cả vùng là vết bẩn | LỖI, nói rõ ngưỡng ra ngoài giới hạn |

Cách sửa: một Histogram đo độ sáng nền, rồi số đó đặt ngưỡng cho Blob trên từng ảnh. Otsu không thay được, vì trên tấm sạch nó vẫn chia vùng ảnh thành
hai phần và "tìm thấy" vết bẩn không có thật.

## 2. Công thức và lý do

`tham số = hệ số × số đo + số cộng`, rồi so với giới hạn `[dưới, trên]`.

**Vì sao nhân.** Đèn mạnh lên k lần thì nền và vết bẩn cùng sáng lên k lần, nên ngưỡng nằm giữa hai mức cũng phải nhân k. Tỉ lệ ngưỡng / nền giữ nguyên:
160 / 190 ≈ 0.84. **Số cộng** dành cho trường hợp cả ảnh bị cộng thêm một lượng cố định, ví dụ mức đen của camera.

**Khi nào tỉ lệ hết đúng.** Ảnh cháy sáng thì nền dừng ở 255 dù đèn còn mạnh thêm. `vet_den_135` đã chạm mức này (nền 254.7). Giới hạn trên là để chặn vùng đó.

## 3. Ba luật an toàn

1. **Dây nào cũng phải có giới hạn.** Giá trị ra ngoài thì bước báo LỖI. Không kéo về mép giới hạn, vì đèn hỏng mà vẫn ra ĐẠT thì nguy hiểm hơn là dừng.
2. **Nguồn hỏng thì bước nhận bị BỎ QUA, cả job LỖI.** Không dùng lại số cũ hay giá trị cố định. Lý do ghi ở đúng bước hỏng đầu tiên.
3. **Giá trị nhận được chỉ sống trong một ảnh.** Mỗi lần chạy dùng một bản sao của tool, nên ngưỡng của ảnh trước không dính sang ảnh sau và không lọt vào file job.

Có hai loại tham số bị từ chối nối. Dung sai và danh nghĩa của Gauge phải đến từ bản vẽ: nếu lấy từ số đo thì vật tự đặt chuẩn cho mình. Tham số đang không có tác
dụng (ví dụ *Ngưỡng cố định* khi Blob dùng Otsu) cũng bị từ chối, vì nối vào mà không đổi gì thì dễ hiểu lầm.

## 4. [Outputs]: chọn số báo ra

Nút **[Outputs]** ở cuối cây là danh sách cột của `ket_qua.csv` và `tong_hop.csv`. Kéo số nào vào thì có cột đó, F2 để đặt tên, Alt+↑/↓ để đổi thứ tự.

**[Outputs] chỉ chọn cột, không đổi kết luận.** ĐẠT hay KHÔNG ĐẠT vẫn tính trên mọi bước. Nếu bỏ một phép đo khỏi báo cáo mà nó cũng thôi được xét, một lần xóa cột có
thể làm lọt hàng lỗi. `chi_tiet.csv` vẫn ghi đủ mọi bước, kèm giá trị đã nhận qua dây. Không có số thì ô để trống, không ghi 0. Job cũ không có [Outputs] vẫn ra cột như trước.

## 5. Sửa tool đã nằm trong job

Bấm đúp tên tool: bảng bên phải hiện tham số và ROI của nó, viền cam báo đang sửa. Job chỉ đổi khi bấm **Áp dụng vào job**.

![Đang sửa vet_ban trên ảnh vật xoay 17 độ](images/buoi22/c1_dang_sua.png)

- ROI hiện ở chỗ vật đang nằm (qua phép dời T), lúc áp dụng thì đổi về ảnh train bằng T⁻¹. Đổi ảnh khi đang sửa thì ROI đi theo vật.
- Tham số đang nhận qua dây bị khóa, và giá trị cố định cũ được giữ nguyên bên dưới.
- Sửa một tool là nguồn của Fixture thì Fixture đó được train lại trên ảnh train của job, cùng lý do với đổi nguồn ở buổi 21.

## 6. Lựa chọn và đánh đổi

| Vấn đề | Cách khác | Đã chọn | Vì sao và cái giá |
|---|---|---|---|
| Công thức | Biểu thức tự do | Chỉ nhân và cộng | Đủ cho đèn mạnh yếu, kiểm tra được trước khi chạy. Cần hơn thì dùng tab Code (buổi 23) |
| Ra ngoài giới hạn | Kéo về mép | Báo LỖI | Không giấu đèn hỏng. Đặt giới hạn hẹp quá thì dừng oan |
| Giới hạn ban đầu | Để trống, bắt tự điền | Gợi ý ±30 % | Có sẵn điểm bắt đầu. Đây không phải số đã kiểm chứng, phải sửa theo đèn thật |
| Sửa tool | Đổi ngay khi gõ | Bấm Áp dụng | Thử thoải mái mà job còn nguyên. Thêm một lần bấm |

## 7. Thay đổi trong code

| | File | Nội dung |
|---|---|---|
| Thêm | `core/links.py` | `ParamLink`, `JobOutput`, `Received`, `why_not_linkable`, `linkable_params`, `number_at`, `suggest_link` |
| Thêm | `gui/link_dialog.py` | `ParamLinkDialog`: chọn tham số, nguồn, hệ số, giới hạn, xem trước giá trị trên ảnh đang mở |
| Thêm | `samples/generate_light.py`, `samples/anh_sang/`, `jobs/buoi22_nguong_theo_nen.json` | 6 ảnh giả lập biết trước đáp án và job mẫu |
| Thêm | `tests/test_links.py`, `tests/test_links_viewer.py`, `scripts/capture_buoi22.py` | test mới và kịch bản chuột giả lập |
| Thêm | `scripts/ui_map.py`, `scripts/ui_map_buoi22.py` | chụp và đánh số mọi thứ mới trên UI, ra ảnh và bảng ở mục 10. `ui_map.py` dùng lại cho các buổi sau |
| Sửa | `core/pipeline.py` | `ToolStep.links`, `StepResult.received`, `Pipeline.outputs`, `PipelineResult.outputs`, `_receive`; file job version 5 chỉ khi có dây tham số hoặc [Outputs] |
| Sửa | `core/job_edit.py` | `link_param`, `replace_tool`, `add_output`, `remove_output`, `rename_output`, `move_output`, `_retrain_after` |
| Sửa | `core/terminals.py`, `core/params.py` | đầu nối tham số, nút [Outputs]; `Param.used_when`, `Param.linkable` |
| Sửa | `tools/blob.py`, `tools/caliper.py`, `tools/circle_line_fit.py` | khai báo khi nào tham số có tác dụng; thuật toán đo không đổi |
| Sửa | `io/pipeline_file.py`, `io/job_config.py`, `io/result_logger.py` | lưu và đọc phần mới, cột CSV theo [Outputs] |
| Sửa | `gui/job_tree.py`, `gui/viewer.py`, `gui/self_test.py`, `dong_goi/vision_viewer.spec` | kéo thả, bảng sửa tool, bản .exe tự kiểm tra thêm phần mới |

Không xóa hàm hay file nào.

## 8. Hướng dẫn review trên viewer

Cần biết nút, menu hay hộp thoại nào là mới thì xem [mục 10, bản đồ UI](#10-bản-đồ-ui-mới-của-buổi-22).

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git fetch origin                                 # tải thông tin commit mới, chưa đổi file nào
git switch claude/project-thread-ullz1n          # sang nhánh buổi 22 (sau khi merge: git switch main)
git pull                                         # cập nhật nhánh lên bản mới nhất
python -m pytest -q                              # chạy test, mong đợi 750 passed, vài phút
python -m vision_toolkit.gui.viewer              # mở viewer
```

**A. Vì sao cần (2 phút)**

1. Ctrl+Shift+P, mở `buoi12_do_luong.json`. Mở ảnh `samples\anh_sang\tot_den_080.png`: tấm sạch mà KHÔNG ĐẠT.
2. Mở `vet_den_135.png`: có vết bẩn mà ĐẠT.

**B. Tự nối dây**

1. Mở job `buoi22_nguong_theo_nen.json`. Trên cây, chọn dòng *Ngưỡng cố định* của `vet_ban`, nhấn Delete để bỏ dây có sẵn.
2. Mở ảnh `samples\plate\train.png`. Kéo dòng *mean* của `nen` thả lên **tên** `vet_ban`. Hộp thoại hiện ra với hệ số 0.8417. Đặt giới hạn 100 và 215, bấm OK.
3. Mở lại hai ảnh ở phần A: kết luận đúng cả hai.
4. Mở `den_hong_040.png`: LỖI, dòng *Ngưỡng cố định* ghi "63.96 ngoài 100 … 215".

![Đèn hỏng thì báo LỖI, không đoán](images/buoi22/a5_den_hong.png)

**C. Chọn số báo ra**

1. Kéo *measured* của `g_r_trai` thả lên **[Outputs]** ở cuối cây. Nhấn F2 trên dòng mới để đổi tên cột.
2. Bấm *Cả thư mục…*, chọn `samples\anh_sang`, Chạy. Mong đợi 3 ĐẠT, 2 KHÔNG ĐẠT, 1 LỖI. Mở thư mục kết quả, xem cột trong `ket_qua.csv`.

**D. Sửa tool trong job**

1. Mở `tot_den_120.png` (vật xoay), bấm đúp tên `vet_ban`. Kéo mép ROI cho rộng hơn, bấm *Áp dụng vào job*.
2. Mở `train.png`: ROI rộng hơn ở đúng chỗ, không bị xoay. Ctrl+Z để trả lại.

## 9. Chưa kiểm chứng và giới hạn

- Mới chạy trên Linux với chuột giả lập; `python scripts\capture_buoi22.py` tự chạy các bước trên máy bạn. Cảm giác thao tác trên Windows cần bạn thử tay.
- Chỉ kiểm chứng trên ảnh giả lập, đèn sáng đều cả tấm. Đèn lệch một bên thì một số đo nền không đủ.
- ROI đa giác chưa sửa được bằng chuột. Tham số của Gauge và Fixture không nhận dây.

## 10. Bản đồ UI mới của buổi 22

Mọi thứ mới trên giao diện đều có số khoanh trên ảnh, và cùng số đó trong bảng bên dưới. Ảnh chụp từ viewer thật trên Linux, nên viền nút và phông chữ trên Windows
hơi khác. Chụp lại: `python scripts\ui_map_buoi22.py`.

### Tổng quan: chỗ nào trên cửa sổ có thay đổi

Mở ra: mở `buoi22_nguong_theo_nen.json`, bấm đúp `vet_ban`.

![Tổng quan: chỗ nào trên cửa sổ có thay đổi](images/buoi22/ui/01_tong_quan.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| A | Menu File ▸ Ảnh mẫu | Thêm bộ ảnh đèn mạnh yếu. |
| B | Cây tool | Dây vào tham số, nút [Outputs], menu chuột phải mới, hộp thoại nối dây. |
| C | Dòng gợi ý | Đổi chữ. |
| D | Thanh dưới | Thông báo mới khi đang sửa dở. |
| E | Khung “Đang sửa bước …” | Mới hoàn toàn, chỉ hiện khi đang sửa một tool trong job. |

### Cây tool: dây chạy vào tham số

Mở ra: mở job `buoi22_nguong_theo_nen.json` và một ảnh.

![Cây tool: dây chạy vào tham số](images/buoi22/ui/02_day_tham_so.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 1 | Số đo nguồn | Kéo dòng này thả lên tên một tool để nối vào tham số. |
| 2 | Dòng tham số nhận dây | Chỉ hiện khi tham số đã có dây. Số xám là giá trị đang dùng trên ảnh này. Rê chuột để xem công thức, bấm đúp để sửa. |

### Cây tool: giá trị ra ngoài giới hạn

Mở ra: cùng job đó, mở ảnh `den_hong_040.png`.

![Cây tool: giá trị ra ngoài giới hạn](images/buoi22/ui/03_ngoai_gioi_han.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 3 | Chấm đỏ và chữ LỖI | Bước này không chạy, cả job là LỖI. |
| 4 | “63.83 ngoài 100 … 215” | Giá trị nhận được và giới hạn bị vượt. |

### Cây tool: nút [Outputs]

Mở ra: cuộn cây xuống cuối.

![Cây tool: nút [Outputs]](images/buoi22/ui/04_outputs.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 5 | [Outputs] | Thả một số vào đây để có thêm một cột. Khi trống, dòng này ghi “kéo số cần báo ra vào đây”. |
| 6 | Một cột báo ra | Tên cột trong `ket_qua.csv` và giá trị trên ảnh này. F2 hoặc bấm đúp để đổi tên, Alt+↑/↓ đổi thứ tự, Delete để bỏ. |

### Đang kéo một số đo

Mở ra: giữ chuột ở *measured* của `g_r_trai` rồi kéo xuống [Outputs].

![Đang kéo một số đo](images/buoi22/ui/05_dang_keo.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 7 | Dòng tên sáng xanh | Thả vào đây được. Tên tool nhận được số đo cũng sáng như vậy, thả vào thì mở hộp thoại nối dây. |

### Chữ hiện khi rê chuột lên dòng tham số nhận dây

Mở ra: rê chuột lên *Ngưỡng cố định* của `vet_ban`.

![Chữ hiện khi rê chuột lên dòng tham số nhận dây](images/buoi22/ui/06_chu_khi_re_chuot.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 8 | Công thức và giới hạn | Tham số được tính thế nào và khi nào thì báo LỖI. |

### Tab Bảng kết quả

Mở ra: bấm tab Bảng kết quả phía trên cây.

![Tab Bảng kết quả](images/buoi22/ui/07_bang_ket_qua.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 9 | Dòng của một tool | Bấm đúp để sửa tool đó, trước đây chỉ dòng Gauge bấm đúp được. Cột Tool ở bên phải ghi thêm dây vào tham số. |

### Nút [Outputs] khi chưa chọn cột nào

Mở ra: mở job cũ, ví dụ `buoi12_do_luong.json`, cuộn cây xuống cuối.

![Nút [Outputs] khi chưa chọn cột nào](images/buoi22/ui/08_outputs_trong.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 10 | “kéo số cần báo ra vào đây” | Chưa chọn gì thì CSV vẫn có mỗi Gauge một cột như trước. |

### Menu chuột phải trên tên tool

Mở ra: chuột phải lên tên `vet_ban`.

![Menu chuột phải trên tên tool](images/buoi22/ui/09_menu_tool.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 11 | Sửa tham số và ROI… | Đưa tool lên bảng bên phải để sửa. Giống bấm đúp. |
| 12 | Cho tham số nhận số đo… | Mở hộp thoại nối dây mà không cần kéo. |

### Menu chuột phải trên dòng tham số nhận dây

Mở ra: chuột phải lên *Ngưỡng cố định* của `vet_ban`.

![Menu chuột phải trên dòng tham số nhận dây](images/buoi22/ui/10_menu_tham_so.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 13 | Sửa hệ số và giới hạn… | Mở lại hộp thoại với dây đang có. |
| 14 | Bỏ dây, dùng giá trị cố định | Tham số quay về số cố định đã lưu trong tool. |

### Menu con “Nối tới” của một số đo

Mở ra: chuột phải lên *mean* của `nen`, chọn Nối tới.

![Menu con “Nối tới” của một số đo](images/buoi22/ui/11_menu_mot_tham_so.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 15 | vet_ban ▸ một tham số… | Mở hộp thoại nối dây cho tool đó. Mỗi tool nằm dưới bước nguồn có một dòng như vậy. |
| 16 | [Outputs] | Báo số này ra thành một cột. |

### Menu chuột phải trên một cột của [Outputs]

Mở ra: chuột phải lên một dòng trong [Outputs].

![Menu chuột phải trên một cột của [Outputs]](images/buoi22/ui/12_menu_outputs.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 17 | Nối từ | Đổi nguồn của cột này sang số đo khác. |
| 18 | Đổi tên cột… | Đặt tên cột trong CSV. |
| 19 | Đưa lên | Cột này đứng trước cột phía trên. |
| 20 | Đưa xuống | Cột này đứng sau cột phía dưới. |
| 21 | Bỏ khỏi [Outputs] | Bỏ cột khỏi báo cáo. Kết luận của job không đổi. |

### Menu File ▸ Ảnh mẫu

Mở ra: bấm File, chọn Ảnh mẫu.

![Menu File ▸ Ảnh mẫu](images/buoi22/ui/13_menu_anh_mau.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 22 | Tấm chi tiết, đèn mạnh yếu (buổi 22) | Mở nhanh 6 ảnh trong `samples\anh_sang`. |

### Hộp thoại nối số đo vào tham số

Mở ra: thả số đo lên tên tool, hoặc bấm đúp dòng tham số nhận dây. Tiêu đề cửa sổ: “Số đo chạy vào tham số của vet_ban”.

![Hộp thoại nối số đo vào tham số](images/buoi22/ui/14_hop_thoai_noi_day.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 23 | Tham số | Tham số sẽ nhận số đo. Chỉ liệt kê tham số nối được và đang có tác dụng. |
| 24 | Lấy từ số đo | Bước nguồn và số đo, chỉ gồm các bước nằm phía trên. |
| 25 | Nhân với | Hệ số. Dùng khi đèn mạnh yếu. |
| 26 | Cộng thêm | Số cộng. Dùng khi cả ảnh bị cộng thêm một lượng cố định. |
| 27 | Giới hạn dưới | Nhỏ hơn số này thì bước báo LỖI. |
| 28 | Giới hạn trên | Lớn hơn số này thì bước báo LỖI. |
| 29 | Dòng tính thử, xanh | Giá trị tham số trên ảnh đang mở, đổi ngay khi bạn sửa số. |
| 30 | OK | Nối dây rồi chạy lại job. Ctrl+Z để hoàn tác. |

### Hộp thoại nối dây khi điền sai

Mở ra: đặt giới hạn dưới lớn hơn giới hạn trên.

![Hộp thoại nối dây khi điền sai](images/buoi22/ui/15_hop_thoai_sai.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 31 | Dòng tính thử, đỏ | Nói rõ sai ở đâu. |
| 32 | OK bị khóa | Không nối được cho tới khi sửa xong. |

### Bảng bên phải khi đang sửa một tool trong job

Mở ra: bấm đúp tên tool trên cây, hoặc dòng của nó ở tab Bảng kết quả.

![Bảng bên phải khi đang sửa một tool trong job](images/buoi22/ui/16_bang_sua_tool.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 33 | Khung cam “Đang sửa bước …” | Nhắc rằng job chưa đổi, ROI đang hiện theo ảnh nào, tham số nào nhận qua dây. |
| 34 | Áp dụng vào job | Ghi tham số và ROI vào job, rồi chạy lại. Ctrl+Z để hoàn tác. |
| 35 | Thôi | Bỏ phần đang sửa, job giữ nguyên. |
| 36 | Ô chọn tool bị khóa | Đang sửa thì không đổi loại tool. Muốn loại khác thì thêm bước mới. |
| 37 | Tham số nhận qua dây bị khóa | Hiện giá trị trên ảnh này. Rê chuột để xem công thức. Muốn tự đặt thì bỏ dây trước. |

### Thanh dưới khi đang sửa dở

Mở ra: đang sửa dở một tool mà làm việc khác với job.

![Thanh dưới khi đang sửa dở](images/buoi22/ui/17_tu_choi.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 38 | “Không được: đang sửa dở vet_ban…” | Phần đang sửa không bị mất âm thầm. Bấm Áp dụng vào job hoặc Thôi trước. |

### Hộp “Job chưa lưu” kể thêm bước đang sửa

Mở ra: đóng viewer hoặc mở job khác khi đang sửa dở. Tiêu đề cửa sổ: “Job chưa lưu”.

![Hộp “Job chưa lưu” kể thêm bước đang sửa](images/buoi22/ui/18_chua_luu.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 39 | “bước vet_ban đang sửa, chưa Áp dụng” | Dòng mới trong hộp có từ buổi 19. |

### Hộp báo “Tham số không hợp lệ”

Mở ra: bấm Áp dụng vào job khi các tham số mâu thuẫn nhau. Tiêu đề cửa sổ: “Tham số không hợp lệ”.

![Hộp báo “Tham số không hợp lệ”](images/buoi22/ui/19_tham_so_sai.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 40 | Lý do | Job giữ nguyên, bảng sửa vẫn mở để bạn sửa tiếp. |

### Hộp báo “Chưa áp dụng được”

Mở ra: vẽ ROI trên ảnh mà Fixture không tìm thấy vật, rồi bấm Áp dụng. Tiêu đề cửa sổ: “Chưa áp dụng được”.

![Hộp báo “Chưa áp dụng được”](images/buoi22/ui/20_chua_ap_dung.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 41 | Lý do | Không biết vật nằm đâu thì không đổi ROI về ảnh train được, nên không ghi vào job. |

### Hộp nhập “Đổi tên cột”

Mở ra: F2 hoặc bấm đúp một dòng trong [Outputs]. Tiêu đề cửa sổ: “Đổi tên cột”.

![Hộp nhập “Đổi tên cột”](images/buoi22/ui/21_doi_ten_cot.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 42 | Tên mới | Tên cột trong `ket_qua.csv` và `tong_hop.csv`. |

### Hộp báo “Không sửa được job”

Mở ra: đặt tên cột trùng với cột khác. Tiêu đề cửa sổ: “Không sửa được job”.

![Hộp báo “Không sửa được job”](images/buoi22/ui/22_trung_ten.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 43 | Lý do | Hộp có từ buổi 21, giờ dùng thêm cho cột và dây tham số. Job giữ nguyên. |

### Dòng gợi ý dưới cây

Mở ra: luôn hiện dưới cây tool.

![Dòng gợi ý dưới cây](images/buoi22/ui/23_goi_y.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 44 | Dòng gợi ý | Đổi chữ: bấm đúp tool để sửa tham số và ROI, bấm đúp Gauge để sửa dung sai. |
