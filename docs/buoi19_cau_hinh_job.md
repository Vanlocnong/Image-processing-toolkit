# Buổi 19: cấu hình job

![Một file job giữ gì và ai dùng lại](images/job_config_concept.png)

## 1. Bài toán

Tới buổi 18, file job chỉ nhớ **đo gì**: các bước, ROI, dung sai, tư thế train, hiệu chuẩn. Phần **chạy trên lô nào** (thư mục ảnh, kiểu CSV, lưu overlay) phải
chọn lại mỗi lần mở cửa sổ "Chạy cả thư mục". Chọn sai kiểu CSV thì Excel đọc sai số, nên đây không chỉ là chuyện mất công.

Từ buổi này, một file `.json` giữ cả hai phần. Hôm sau mở file đó, bấm Chạy là xong.

## 2. File job có thêm gì

```json
{
  "format": "vision_toolkit.pipeline", "name": "...", "steps": [...], "calibration": {...}, "image": "...",
  "run": {"image_folder": "samples/calib/vat", "csv_style": "viet_nam", "overlays": "tat_ca"}
}
```

| Mục trong `run` | Giá trị | Không ghi thì |
|---|---|---|
| `image_folder` | đường dẫn thư mục ảnh | viewer gợi ý thư mục của ảnh đang mở; dòng lệnh đòi gõ vào |
| `csv_style` | `quoc_te` hoặc `viet_nam` | viewer đoán theo Windows; dòng lệnh dùng `quoc_te` |
| `overlays` | `khong_dat`, `tat_ca` hoặc `khong` | `khong_dat` |

Job cũ không có `run` vẫn mở và lưu lại bình thường. Số đo không đổi, vì `run` không tham gia vào phép đo.

## 3. Vì sao làm như vậy

**Biết "chưa lưu" bằng cách so nội dung.** Cách hay gặp là đặt một cờ "đã sửa" rồi bật ở từng nút. Quên bật ở một chỗ là người dùng mất việc mà không ai báo.
Ở đây viewer so nội dung job hiện tại với nội dung lúc mở. Sửa danh nghĩa 24 thành 25 rồi về lại 24 thì đúng là không có gì để lưu. Cái giá là mỗi lần sửa phải
dựng lại nội dung job một lần.

**Ghi file qua file tạm.** Ghi thẳng thì hệ điều hành xóa trắng file cũ trước rồi mới ghi. Mất điện hoặc đầy đĩa đúng lúc đó là mất cả job. Cách mới: ghi ra file
tạm cùng thư mục, đẩy hẳn ra đĩa, rồi đổi tên đè lên file thật. Lưu hỏng thì file cũ còn nguyên.

**Gõ nhầm tên mục thì báo lỗi.** Sửa file bằng tay mà viết `"csv_stlye"`, phần mềm từ chối mở và chỉ ra tên lạ. Nếu lặng lẽ bỏ qua thì job chạy với cài đặt khác
điều bạn tưởng.

**Thư mục không tồn tại thì vẫn mở được job.** Ổ đĩa rời chưa cắm không phải lý do để khóa job. Cửa sổ chạy thư mục báo đỏ và không chạy cho tới khi chọn lại.

## 4. Lựa chọn và đánh đổi

| Vấn đề | Cách khác | Đã chọn | Vì sao và cái giá |
|---|---|---|---|
| Nơi lưu cách chạy | File riêng, trỏ tới file Pipeline | Cùng một file | Không thể chép thiếu. Muốn chạy một Pipeline với hai lô thì phải có hai file, hoặc gõ thư mục khác trên dòng lệnh |
| Đổi thư mục trong cửa sổ chạy | Tự ghi vào file ngay | Báo "chưa lưu", chờ bấm Lưu | Chạy thử một thư mục khác không âm thầm đổi job. Thêm một lần bấm |
| Đường dẫn thư mục | Luôn tương đối với file job | Tuyệt đối, trừ ảnh mẫu đi kèm | Dời file job đi đâu cũng vẫn đúng trên cùng máy. Sang máy khác phải chọn lại thư mục |
| Hỏi khi chưa lưu | Tự lưu | Hỏi Lưu / Bỏ thay đổi / Hủy | Dung sai sửa để thử không được tự thành dung sai thật |

## 5. Hai lỗi giao diện của buổi 18, đã sửa

- **"Đã hiệu chuẩn" còn sót khi mở job px.** Hiệu chuẩn đến từ job nào thì giờ đi theo job đó. Hiệu chuẩn bạn tự mở vẫn được giữ để gắn vào job khác, nhưng thanh
  dưới nói rõ "job đang mở đo bằng px".
- **Cột Kết quả bị khuất.** Cột này giờ luôn nằm vừa khung và xuống dòng khi dài. Cột Tool và ms nằm sau, kéo ngang để xem; rê chuột lên ô để đọc trọn chữ.

## 6. Dòng lệnh

```powershell
python -m vision_toolkit.run_folder vision_toolkit\jobs\buoi19_do_mm_ca_thu_muc.json                     # mọi thứ lấy từ job
python -m vision_toolkit.run_folder vision_toolkit\jobs\buoi19_do_mm_ca_thu_muc.json D:\lo_khac          # cùng job, thư mục khác
python -m vision_toolkit.run_folder vision_toolkit\jobs\buoi19_do_mm_ca_thu_muc.json --csv quoc_te       # cùng job, kiểu CSV khác
```

Thứ tự ưu tiên: gõ trên dòng lệnh, rồi tới job, rồi mặc định. `job.json` trong thư mục kết quả ghi lại cài đặt **thực sự đã dùng**, nên chạy lại từ file đó ra đúng
các số cũ (có test giữ điều này).

## 7. Thay đổi trong code

| | File | Nội dung |
|---|---|---|
| Thêm | `io/job_config.py` | `RunConfig`, `Job`, `load_job`, `save_job`, `changed_parts` |
| Thêm | `jobs/buoi19_do_mm_ca_thu_muc.json` | job buổi 18 kèm mục `run` |
| Thêm | `tests/test_job_config.py`, `scripts/capture_buoi19.py` | 36 test; script chạy và chụp các bước review |
| Sửa | `io/pipeline_file.py` | `write_text_safely` (ghi qua file tạm), `pipeline_dict` |
| Sửa | `io/result_logger.py` | `ResultLogger(run=...)`: ghi cài đặt đã dùng vào bản sao job |
| Sửa | `run_folder.py` | thư mục ảnh thành tùy chọn, thêm `--csv` (`--excel-vn` vẫn dùng được) |
| Sửa | `gui/viewer.py` | lưu job, báo chưa lưu, hỏi trước khi bỏ job, `StepTable`, nhãn hiệu chuẩn |
| Sửa | `gui/batch_dialog.py` | điền sẵn từ job, nút "Lưu vào job" |
| Sửa | `gui/self_test.py`, `samples/generate_calib.py` | kiểm tra và sinh job mới |

## 8. Hướng dẫn review trên viewer

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git fetch origin                                 # tải thông tin commit mới, chưa đổi file nào
git switch claude/project-thread-wttaeg          # sang nhánh buổi 19 (sau khi merge: git switch main)
git pull                                         # cập nhật nhánh lên bản mới nhất
python -m pytest -q                              # chạy test, mong đợi 603 passed, vài phút
python -m vision_toolkit.gui.viewer              # mở viewer
```

1. **Mở một file là đủ.** Ctrl+Shift+P, mở `buoi19_do_mm_ca_thu_muc.json`. Ảnh tự hiện, kết luận ĐẠT. Dòng chữ xám dưới tên job có tên file và "ảnh: vat".
   Cột Kết quả đọc được trọn vẹn.
2. **Chạy ngay.** Ctrl+F6: thư mục, kiểu CSV, overlay đã điền sẵn. Bấm Chạy: 3 ĐẠT, 1 KHÔNG ĐẠT. Đóng cửa sổ.
3. **Lưu ra file của bạn.** Pipeline ▸ "Lưu job thành file khác…", đặt tên `thu_buoi19.json`. Làm bước này trước khi sửa để giữ nguyên job mẫu.
4. **Báo chưa lưu.** Bấm đúp dòng `g_rong_ranh`, đổi dung sai trên thành 0.5, OK. Dòng xám hiện "● chưa lưu".
5. **Hỏi trước khi bỏ.** Mở `buoi12_do_luong.json`: viewer hỏi, bấm Lưu. Thanh dưới bên phải đổi thành "Chưa hiệu chuẩn", vì job này đo px.
6. **Mở lại.** Mở `thu_buoi19.json`: dung sai trên vẫn là 0.5. Xong thì xóa file này trong `vision_toolkit\jobs`.

![Mở một file là đủ](images/buoi19/b1_mo_job.png)

![Cửa sổ chạy thư mục điền sẵn](images/buoi19/b2_ca_thu_muc.png)

![Hỏi trước khi bỏ thay đổi](images/buoi19/b4a_hoi_truoc.png)

## 9. Chưa kiểm chứng

- Ảnh trên chụp trên Linux, chưa xem giao diện mới trên Windows thật. `python scripts\capture_buoi19.py` tự chạy và chụp các bước chính trên máy bạn.
- Chưa thử lưu job lên ổ mạng hoặc trong thư mục OneDrive đang đồng bộ.
- Chưa thử mất điện thật khi đang lưu. Test chỉ giả lập lỗi ở bước ghi.
- Hai cửa sổ viewer mở cùng một job thì bản lưu sau đè bản lưu trước, không có cảnh báo.
