# Buổi 15 — Chạy cả thư mục ảnh, ghi kết quả ra CSV

![Sơ đồ khái niệm buổi 15](images/batch_concept.png)

## 1. Bài toán

Tới buổi 14, muốn biết một lô ảnh có bao nhiêu ảnh ĐẠT thì phải bấm PgDown từng ảnh rồi tự ghi số. Buổi này: chọn thư mục, bấm Chạy, có
bảng kết quả và file CSV mở được bằng Excel. Đây là phần đầu của Giai đoạn 5 (Logging + Job config).

## 2. Cấu trúc: ba khối không biết nhau

```
FolderSource ──Frame──▶ run_batch(Pipeline) ──BatchItem──▶ ResultLogger (CSV, overlay)
io/image_source.py      core/batch.py                      io/result_logger.py
```

`run_batch` chỉ biết "lặp qua các ảnh" và "gọi hàm này sau mỗi ảnh". Nhờ vậy viewer, dòng lệnh và test dùng đúng một vòng lặp, và khi có
camera chỉ cần viết `CameraSource`, không phải sửa hai khối còn lại.

**Hai loại lỗi, xử lý ngược nhau:**

| Lỗi | Cách xử lý | Vì sao |
|---|---|---|
| Của một ảnh: file hỏng, không thấy dấu định vị | ghi một dòng LỖI rồi chạy tiếp | một ảnh hỏng không được làm mất cả lô |
| Khi ghi kết quả: đầy ổ đĩa, mất quyền ghi | dừng ngay, báo lỗi | chạy tiếp mà không lưu được là mất dữ liệu mà không ai biết |

## 3. Mỗi lần chạy là một thư mục mới

`output\ket_qua\<ngày>_<giờ>_<tên pipeline>\` (bản .exe: `Documents\VisionToolkit\ket_qua`):

| File | Nội dung | Dùng khi |
|---|---|---|
| `ket_qua.csv` | mỗi ảnh một dòng, mỗi Gauge một cột | xem, lọc trong Excel |
| `chi_tiet.csv` | mỗi con số một dòng: ảnh, bước, đại lượng, giá trị, giới hạn | Pivot, pandas, tìm nguyên nhân |
| `tong_hop.csv` | mỗi Gauge một dòng: số ĐẠT, trung bình, σ, nhỏ nhất, lớn nhất | nhìn nhanh cả lô |
| `job.json` | bản sao Pipeline đã dùng + nguồn ảnh | biết số đo sinh ra từ dung sai nào |
| `overlay\` | ảnh có vẽ kết quả (mặc định chỉ ảnh không ĐẠT) | xem lại ảnh lỗi |

Quy tắc ghi:

- **Không đo được thì để trống, không ghi 0.** Số 0 sẽ lẫn vào trung bình mà không ai biết.
- **Cột lấy từ danh sách bước của Pipeline**, không từ ảnh đầu tiên: ảnh đầu bị LỖI thì bảng vẫn đủ cột.
- **Ghi ra đĩa sau từng ảnh** (`flush`): chương trình tắt đột ngột vẫn còn các ảnh đã chạy.
- **Cột `ly_do` chỉ ghi nguyên nhân gốc.** Mất dấu F làm 2 Fixture và hơn mười bước phía sau hỏng theo, nhưng chỉ ghi `dinh_vi: Không thấy mẫu…`.
- **σ trong `tong_hop.csv` tính trên mọi ảnh đo được, gồm cả hàng hỏng.** Muốn xem độ lặp thì chạy một thư mục chỉ có hàng tốt. Ví dụ bộ 12 ảnh
  mẫu có một rãnh 27 px nên σ của `g_rong_ranh` là 0.904 px, không phải khoảng 0.01.

## 4. Vì sao phải chọn kiểu CSV

CSV chỉ là chữ, không ghi dấu nào là dấu thập phân. Excel đoán theo **cài đặt vùng của Windows**:

| Vùng Windows | Ngăn cột | Số | Chọn trong viewer | Dòng lệnh |
|---|---|---|---|---|
| Tiếng Anh | `,` | `24.012` | Quốc tế | (mặc định) |
| Việt Nam | `;` | `24,012` | Windows tiếng Việt | `--excel-vn` |

Chọn sai thì cả dòng dồn vào một cột, hoặc số thành chữ. Viewer đoán sẵn theo máy đang chạy, bạn đổi được. Đã thử mở cả hai kiểu bằng
LibreOffice ở vùng Anh và Việt Nam; **chưa thử trên Excel thật**. Đầu file có 3 byte BOM để Excel nhận ra tiếng Việt.

Dùng pandas: `pd.read_csv(f)` cho kiểu quốc tế, `pd.read_csv(f, sep=";", decimal=",")` cho kiểu Việt Nam.

## 5. Luồng phụ (QThread) trong viewer

Mỗi ảnh mất vài trăm ms. Nếu chạy vòng lặp ngay trong luồng giao diện thì cửa sổ đứng hình, không bấm Dừng được. Vì vậy vòng lặp chạy ở
**luồng phụ** (`BatchWorker`), còn cửa sổ ở luồng chính. Ba quy tắc:

1. Luồng phụ **không đụng vào widget**. Nó phát tín hiệu (signal), Qt xếp hàng, luồng chính nhận rồi vẽ.
2. Luồng phụ chạy trên **bản sao Pipeline**. Đang chạy mà bạn sửa dung sai trong viewer thì lô vẫn dùng dung sai lúc bấm Chạy.
3. **Dừng** là xin dừng sau ảnh hiện tại, không giết luồng giữa chừng. File CSV luôn kết thúc ở một dòng trọn vẹn.

## 6. Hai sửa đổi cho viewer (từ lỗi gặp ở buổi 14)

- **Tự nhận loại file job.** Mỗi file tự khai loại ở trường `format`. Giờ mở từ menu nào, kéo thả hay dòng lệnh đều vào đúng chỗ.
- **Hỏi khi file Tool được lưu với ảnh khác ảnh đang mở.** Trước đây viewer giữ ảnh cũ mà không báo, ROI nằm sai chỗ. Giờ có ba lựa chọn: mở
  ảnh của file (mặc định), giữ ảnh đang mở, hoặc hủy. Pipeline không hỏi, vì Fixture sinh ra để chạy trên ảnh khác.

![Hộp thoại hỏi ảnh](images/viewer_hoi_anh.png)

## 7. Kiểm chứng

`python scripts\validate_batch.py` tạo 36 tấm giả lập ở tư thế ngẫu nhiên (rãnh 24.00, 24.05, 24.2, 23.8, lỗ nhỏ, mất dấu F) và 1 file hỏng:

| Câu hỏi | Kết quả |
|---|---|
| Kết luận có đúng với lỗi đã tạo ra? | 37/37 ảnh |
| Chạy hai lần (dòng lệnh và trong tiến trình) có giống nhau? | CSV y hệt, trừ thời gian |
| Đo lại từng ảnh theo thứ tự ngược có ra số trong CSV? | 210 số, lệch lớn nhất 5e-7 px, đúng bằng phần làm tròn |
| RAM có tăng theo số ảnh? | 78 MB sau ảnh 5, 79 MB sau ảnh 37 |

Giới hạn: ảnh giả lập, mức lỗi được chọn cách giới hạn dung sai ít nhất 0.05 px để đáp án rõ ràng. Lô dài nhất đã chạy là 37 ảnh.

## 8. Lựa chọn và đánh đổi

| Vấn đề | Cách khác | Đã chọn | Vì sao / cái giá |
|---|---|---|---|
| Nơi lưu | SQLite, Excel .xlsx | CSV | mở được ở mọi nơi, đọc được bằng mắt, không thêm thư viện. Đổi lại phải lo dấu thập phân, và tìm kiếm qua nhiều lô thì SQLite tiện hơn |
| Dạng bảng | chỉ ngang hoặc chỉ dọc | cả hai | ngang dễ xem, dọc dễ phân tích. Đổi lại thêm một file |
| Tốc độ | chạy nhiều ảnh song song | lần lượt | dễ kiểm chứng, thứ tự rõ ràng, OpenCV đã tự dùng nhiều lõi. Khi lô lớn thì cân nhắc lại |
| Thư mục con | chạy cả cây thư mục | chỉ thư mục đã chọn | tránh vô tình chạy cả ảnh overlay hoặc lô khác |

## 9. Hướng dẫn review trên viewer

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git fetch origin                                 # tải commit mới từ GitHub, chưa đổi file nào
git switch claude/project-thread-1bpcai          # sang nhánh buổi 15 (sau khi merge: git switch main; git pull)
python -m pytest -q                              # mong đợi 435 passed
python -m vision_toolkit.gui.viewer              # mở viewer
```

1. **Tự nhận file:** bấm Ctrl+Shift+P (menu Pipeline) nhưng chọn `vidu_caliper_bar_slanted.json`. Viewer mở đúng Tool, đo 80.307 px.
2. **Hỏi ảnh:** bấm Ctrl+Shift+O, chọn `vidu_blob_parts.json`. Viewer hỏi vì đang mở `bar_slanted.png`. Chọn "Mở parts.png".
3. **Chạy cả thư mục:** Ctrl+Shift+P, chọn `buoi12_do_luong.json`. Bấm Ctrl+F6, chọn thư mục `samples\plate`, bấm **Chạy**.
   Mong đợi: 12 ảnh, 7 ĐẠT, 4 KHÔNG ĐẠT, 1 LỖI.
4. **Xem ảnh lỗi:** bấm đúp dòng `loi_ranh_27.png`, ảnh mở trong viewer cùng số đo từng bước.
5. **Mở CSV:** bấm "Mở thư mục kết quả", mở `ket_qua.csv` bằng Excel. Kiểm tra: mỗi ô một giá trị, tiếng Việt đúng dấu, số căn phải.
   Nếu dồn vào một cột thì chạy lại với kiểu CSV kia.
6. **Dừng:** chạy lại, bấm Dừng giữa chừng. Bảng báo "ĐÃ DỪNG", CSV vẫn có các ảnh đã chạy.

Không cần viewer:

```powershell
python -m vision_toolkit.run_folder vision_toolkit\jobs\buoi12_do_luong.json samples\plate              # thêm --excel-vn nếu cần
echo $LASTEXITCODE                               # 0 = mọi ảnh ĐẠT, 1 = có ảnh không ĐẠT hoặc LỖI, 2 = không chạy được
```

## 10. Bổ sung: chữ trên ảnh không còn chồng nhau

![Trước và sau](images/nhan_truoc_sau.png)

**Nguyên nhân.** Mỗi nét vẽ ghi chữ ngay tại điểm đầu của nó và không biết các chữ khác. Quanh một lỗ tròn có tới ba dòng
(tên bước, tâm, bán kính) cùng dồn về tâm lỗ. Phóng to không giúp được, vì chữ có cỡ cố định theo màn hình.

**Cách sửa.**
- *Gộp:* mỗi bước chỉ có một nhãn chính: tên bước + số chính. Gauge mode `value` chấm chính con số đó nên gộp vào nhãn của
  bước nguồn, thể hiện bằng vạch lục (đạt) hoặc đỏ (không đạt, kèm giới hạn).
- *Đặt chỗ:* `gui/label_layout.py` thử khoảng 100 vị trí quanh hình, loại mọi vị trí đè nhãn khác, rồi chọn chỗ gần và ít che
  nét vẽ nhất. Nhãn ở xa thì có đường dẫn về hình. Hết chỗ thì ẩn bớt và báo số nhãn bị ẩn ở góc dưới trái.
- *Chữ:* Segoe UI 10 pt, chữ trắng trên nền tối, đọc được trên cả vùng sáng và vùng tối.
- *Bước lỗi không có chỗ trên ảnh* (vd. không thấy mẫu F) được báo ở góc trên trái, chỉ nêu nguyên nhân gốc.

**Đánh đổi.** Đặt nhãn tối ưu tuyệt đối là bài toán NP-khó. Cách tham lam ở đây nhanh (thêm khoảng 15 ms mỗi lần vẽ) và bảo
đảm không chồng chữ, nhưng nhãn vẫn có thể che một phần nét vẽ khi ảnh quá chật. Khi đó bấm **L** để đổi kiểu nhãn.

| Thao tác | Kết quả |
|---|---|
| Phím **L** (hoặc Xem ▸ Nhãn chữ trên ảnh) | Gọn, Đầy đủ (thêm tâm, vị trí cạnh, Gauge nào đạt), Tắt |
| Bấm một dòng trong bảng Pipeline | Nhãn của bước đó có viền trắng và hiện đủ chi tiết |
