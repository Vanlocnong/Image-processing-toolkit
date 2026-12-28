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
| Sửa | `core/pipeline.py` | `ToolStep.links`, `StepResult.received`, `Pipeline.outputs`, `PipelineResult.outputs`, `_receive`; file job version 5 chỉ khi có dây tham số hoặc [Outputs] |
| Sửa | `core/job_edit.py` | `link_param`, `replace_tool`, `add_output`, `remove_output`, `rename_output`, `move_output`, `_retrain_after` |
| Sửa | `core/terminals.py`, `core/params.py` | đầu nối tham số, nút [Outputs]; `Param.used_when`, `Param.linkable` |
| Sửa | `tools/blob.py`, `tools/caliper.py`, `tools/circle_line_fit.py` | khai báo khi nào tham số có tác dụng; thuật toán đo không đổi |
| Sửa | `io/pipeline_file.py`, `io/job_config.py`, `io/result_logger.py` | lưu và đọc phần mới, cột CSV theo [Outputs] |
| Sửa | `gui/job_tree.py`, `gui/viewer.py`, `gui/self_test.py`, `dong_goi/vision_viewer.spec` | kéo thả, bảng sửa tool, bản .exe tự kiểm tra thêm phần mới |

Không xóa hàm hay file nào.

## 8. Hướng dẫn review trên viewer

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
