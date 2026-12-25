# Buổi 18: đổi pixel sang mm

![Vì sao cần homography](images/calib_concept.png)

## 1. Bài toán

Tới buổi 17, mọi tool đo bằng pixel. Bản vẽ ghi mm. Muốn đổi thì chụp một tấm mẫu đã biết kích thước, rồi tìm phép đổi px → mm.

- **Camera vuông góc với mặt vật:** 1 px ứng với cùng một số mm ở mọi chỗ. Một con số là đủ.
- **Camera nghiêng:** phần gần camera to hơn trên ảnh. Cùng một chi tiết, đặt bên trái và bên phải cho số px khác nhau, dù vật không đổi.

## 2. Hai cách đổi

| | Một tỷ lệ chung (`scale`) | Homography (mặc định) |
|---|---|---|
| Số ẩn | 4: tỷ lệ, góc xoay, dời x, dời y | 8 |
| Điểm tối thiểu | 2 (tool đòi 4) | 4 (tool đòi 12) |
| Đúng khi | camera vuông góc tuyệt đối | camera nghiêng bất kỳ, vật phẳng |
| Không bù được | nghiêng, méo ống kính | méo ống kính, chênh độ cao |

**Vì sao homography bù được góc nghiêng.** Công thức có thêm phép chia cho `w = h₇x + h₈y + 1`. `w` đổi theo vị trí nên tỷ lệ cũng đổi theo vị trí, đúng như
chuyện vật ở gần thì to hơn. Nếu h₇ = h₈ = 0 thì w luôn bằng 1 và tỷ lệ như nhau ở mọi chỗ.

**Đo thế nào.** Đổi hai điểm sang mm trước, rồi mới tính khoảng cách. Nhân số px với một hệ số là sai, vì không có hệ số nào đúng cho cả ảnh.

## 3. Các bước

1. **Tìm chấm** (`find_dots`): dùng BlobTool buổi 6 ở chế độ đo mềm, chỉ giữ vết tròn có cỡ giống nhau.
2. **Ghép chấm vào lưới** (`match_grid`): ba chấm to xếp chữ L cho biết gốc và chiều. Từ đó loang ra từng vòng, mỗi vòng fit lại. Ghép cả lưới một lần thì ở
   xa dễ nhầm sang chấm bên cạnh khi ảnh nghiêng.
3. **Bù lệch tâm elip** (`ellipse_shift`): xem mục 4.
4. **Fit** (`calibrate`): homography tự viết bằng DLT có chuẩn hóa, rồi 5 vòng Gauss–Newton. Kết quả trùng với `cv2.findHomography`.
5. **Dùng**: `GaugeTool(unit="mm")`. Đo được khoảng cách, điểm tới đường, góc thật, bề rộng, bán kính, diện tích.

## 4. Một sai số ẩn, phát hiện trong lúc thử

Vòng tròn chụp nghiêng thành elip, và **tâm elip không phải ảnh của tâm vòng tròn**: nửa gần camera nở to hơn nên kéo tâm về phía đó. Lỗ Ø12 mm, camera nghiêng
10°, tâm lệch 0.09 px (khoảng 0.015 mm). Đây là sai số hệ thống nên đo lặp lại không thấy.

Lệch này tính được chính xác bằng công thức, nên phần mềm bù ở cả hai nơi: chấm trên tấm mẫu, và tâm lỗ của CircleFinder khi Gauge đo bằng mm. Sau khi bù, trên
ảnh không nhiễu còn khoảng 0.03 px trở xuống. Chỉ bù cho CircleFinder, chưa bù cho tâm Blob.

## 5. Kết quả trên ảnh giả lập

Chạy lại: `python scripts/validate_calibration.py` (khoảng 1 phút).

![Kết quả kiểm chứng](images/validate_calibration.png)

**Camera nghiêng, sai số lớn nhất khi đo đoạn 60 mm:**

| Góc nghiêng | Một tỷ lệ chung | Homography |
|---|---|---|
| 0° | 0.0001 mm | 0.0004 mm |
| 1° | 0.24 mm | 0.0002 mm |
| 5° | 1.24 mm | 0.0003 mm |
| 10° | 2.62 mm | 0.0002 mm |
| 20° | 6.63 mm | 0.0002 mm |

Chỉ nghiêng 1° mà một tỷ lệ chung đã sai 0.24 mm trên 60 mm. Vì vậy homography là mặc định. Khi camera vuông góc tuyệt đối thì cách đơn giản nhỉnh hơn một chút,
vì ít ẩn hơn nên ít nghe theo nhiễu hơn, nhưng chênh lệch đó không đáng kể.

**Cả chuỗi:** cùng một chi tiết ở 24 vị trí ngẫu nhiên, camera nghiêng khoảng 10°. 24/24 ĐẠT, sai số độ dài lớn nhất 0.009 mm (đoạn 60 mm), các phép đo khác
dưới 0.006 mm.

## 6. Ba thứ làm số mm sai

| Điều kiện | Sai số khi đo 60 mm | Phần mềm tự phát hiện? |
|---|---|---|
| Bước chấm nhập sai 0.5 % (không đo lại tấm in) | 0.30 mm | **Không.** Sai số còn lại vẫn đẹp |
| Mặt đo cao hơn tấm mẫu 1 mm, camera cách 400 mm | 0.15 mm | **Không** |
| Ống kính méo 1 % ở góc ảnh | 0.13 mm | Chỉ khi có chấm lệch quá 0.5 px |

Nhiễu, mờ và sáng lệch gần như không ảnh hưởng (dưới 0.002 mm). Vậy khi chụp thật, hãy lo **đo tấm in** và **đặt tấm mẫu đúng độ cao mặt cần đo** trước, độ nét sau.

Sai số do độ cao xấp xỉ h / Z: cao hơn 1 mm, camera cách 400 mm thì mọi số đo to hơn khoảng 0.25 %.

## 7. Chưa kiểm chứng

- **Chưa có ảnh chụp thật.** Mọi con số ở trên là trên camera giả lập lý tưởng.
- Chưa bù méo ống kính.
- Điện thoại có thể tự sửa méo, làm nét và đổi khung hình theo từng tấm. Khi chụp thật cần giữ máy cố định, chụp tấm mẫu rồi chụp vật mà không đổi zoom hay
  lấy nét lại.

## 8. An toàn khi dùng

- Gauge đặt mm mà job chưa có hiệu chuẩn: báo LỖI, không bao giờ ĐẠT.
- Ảnh khác cỡ ảnh lúc hiệu chuẩn: phép đo mm báo LỖI, phép đo px vẫn chạy.
- Điểm đo nằm ngoài vùng có chấm: vẫn cho số, kèm cảnh báo ngoại suy.
- Ảnh tấm mẫu bị lật gương, bị che chấm to, hoặc không phải tấm mẫu: từ chối.
- Job giữ **bản sao** hiệu chuẩn. Hiệu chuẩn lại không âm thầm làm đổi số đo của job cũ; muốn đổi phải bấm "Gắn vào Pipeline đang mở".
- Job cũ mở ra vẫn đo bằng px, số không đổi.

## 9. Lựa chọn và đánh đổi

| Vấn đề | Cách khác | Đã chọn | Vì sao và cái giá |
|---|---|---|---|
| Loại tấm mẫu | bàn cờ | chấm tròn | tâm chấm không đổi khi mực loang; cái giá là phải bù lệch elip |
| Nhận ra chiều tấm | mã ArUco | 3 chấm to | dùng lại BlobTool, tự hiểu được; cái giá là phải thấy đủ 3 chấm to |
| Fit | gọi OpenCV | tự viết, so với OpenCV | để học; test giữ hai bên trùng nhau |
| Méo ống kính | mô hình đầy đủ, nhiều ảnh | cảnh báo | cần 10–20 ảnh ở nhiều góc; làm khi ảnh thật cho thấy cần |

## 10. Tấm mẫu để in: [tam_mau_a4.pdf](tam_mau_a4.pdf)

1. In A4 ngang, tỷ lệ **100 % (Actual size)**, không chọn "Fit to page". Dán lên mặt phẳng cứng.
2. Đo lại: 16 bước ngang (đúng ra 160 mm) và 10 bước dọc (100 mm), từ mép trái tới mép trái, mép trên tới mép trên. Chia cho 16 và 10 rồi nhập vào hộp thoại.
   Đo mép cùng phía thì mực loang tự triệt tiêu.
3. Hai hình tròn Ø20, Ø30 để kiểm chứng: đo bằng thước, rồi so với số phần mềm đo. Chúng nằm ngoài vùng chấm nên sẽ có cảnh báo ngoại suy.
4. Ba ô vuông nghiêng 5° dành cho MTF.

## 11. Thay đổi trong code

- **Thêm:** `calibration/pixel_to_mm.py`, `calibration/target.py`, `io/calibration_file.py`, `gui/calibration_dialog.py`, `scripts/make_target.py`,
  `scripts/validate_calibration.py`, `samples/generate_calib.py`, `samples/calib/`, `jobs/buoi18_do_mm.json`, hai file test.
- **Sửa:** `tools/gauge.py` (tham số `unit`), `core/pipeline.py` (`calibration`, file version 3 khi có mm), `core/tool.py`, `gui/viewer.py` (menu Hiệu chuẩn),
  `gui/tool_registry.py`, `gui/self_test.py`, `io/job_file.py`, `io/pipeline_file.py`, `dong_goi/vision_viewer.spec`.
- **Xóa:** không có.

## 12. Hướng dẫn review trên viewer

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git fetch origin                                 # tải thông tin commit mới, chưa đổi file nào
git switch claude/project-thread-b5s0tq          # sang nhánh buổi 18 (sau khi merge: git switch main)
git pull                                         # cập nhật nhánh lên bản mới nhất
python -m pytest -q                              # chạy test, mong đợi 567 passed, vài phút
python -m vision_toolkit.gui.viewer              # mở viewer
```

1. **Hiệu chuẩn.** File ▸ Ảnh mẫu ▸ Tấm mẫu và chi tiết đo mm ▸ `tam_mau.png`. Bấm Ctrl+K, rồi "Tìm chấm và tính". Mong đợi 187/187 chấm; homography sai số RMS
   0.0010 mm, một tỷ lệ chung 1.2445 mm. Bấm "Dùng hiệu chuẩn này". Rê chuột trên ảnh: thanh dưới có thêm tọa độ mm.
2. **Đo bằng mm.** Ctrl+Shift+P, mở `buoi18_do_mm.json`, rồi mở ảnh `vat_giua.png`. Mong đợi ĐẠT, `g_kc_2lo` khoảng 60.00 mm.
3. **Cùng vật, chỗ khác.** Bấm PgDown / PgUp sang `vat_trai.png` và `vat_phai.png`. Bề rộng rãnh theo px đổi (55.26 và 57.89), theo mm vẫn khoảng 10.00.
4. **Hàng hỏng.** Ảnh `loi_ranh_rong.png` (rãnh 10.3 mm): KHÔNG ĐẠT, đo ra 10.301.
5. **Xem một tỷ lệ chung sai thế nào.** Mở lại `tam_mau.png`, Ctrl+K, tính, chọn "Một tỷ lệ chung", bấm dùng. Vào Hiệu chuẩn ▸ Gắn vào Pipeline đang mở, rồi mở
   `vat_trai.png`: khoảng cách hai lỗ còn khoảng 58.26 mm, KHÔNG ĐẠT. Đừng lưu job sau bước này.
6. **Cả thư mục.** Mở lại `buoi18_do_mm.json`, Ctrl+F6, chọn `samples\calib\vat`: 3 ĐẠT, 1 KHÔNG ĐẠT.
7. **Job cũ.** Mở `buoi12_do_luong.json` với ảnh `train.png`: vẫn đo px, vẫn ĐẠT.

## 13. Kết quả chạy lại các bước review trên máy Windows

Ngày 25/12/2026, Windows 11, Python 3.15.2, màn hình 100 %, code của `main` sau khi merge PR #18. Bộ test: 567 passed. Các bước ở mục 12 được chạy tuần tự bằng
`python scripts\capture_buoi18.py`: script mở viewer thật, bấm nút, đối chiếu kết quả rồi tự chụp cửa sổ. **26/26 kiểm tra đúng mong đợi.** Riêng hộp thoại
chọn file của Windows thì script bỏ qua, đưa thẳng đường dẫn vào viewer. Số liệu đầy đủ: [ket_qua.json](images/buoi18_review/ket_qua.json).

| Bước | Kiểm tra | Mong đợi | Đo được | |
|---|---|---|---|---|
| 1 | Số chấm tìm được | 187 | 187 | Đúng |
| 1 | Sai số RMS: homography / một tỷ lệ chung | 0.0010 / 1.2445 mm | 0.0010 / 1.2445 mm | Đúng |
| 2 | `vat_giua.png`, khoảng cách hai lỗ | ĐẠT, 60.00 mm | ĐẠT, 60.003 mm | Đúng |
| 3 | Rãnh ở `vat_trai` / `vat_giua` / `vat_phai`, px | 55.26 / 56.55 / 57.89 | 55.26 / 56.55 / 57.89 | Đúng |
| 3 | Cùng rãnh đó, mm | 10.00 | 10.002 / 10.003 / 10.000 | Đúng |
| 4 | `loi_ranh_rong.png`, bề rộng rãnh | KHÔNG ĐẠT, 10.301 mm | KHÔNG ĐẠT, 10.301 mm | Đúng |
| 5 | `vat_trai.png` với một tỷ lệ chung | KHÔNG ĐẠT, 58.26 mm | KHÔNG ĐẠT, 58.262 mm | Đúng |
| 6 | Cả thư mục `samples\calib\vat` | 3 ĐẠT, 1 KHÔNG ĐẠT | 3 ĐẠT, 1 KHÔNG ĐẠT | Đúng |
| 7 | Job buổi 12 trên `train.png` | ĐẠT, đơn vị px | ĐẠT, đơn vị px | Đúng |

### Bước 1: hiệu chuẩn

Hai mô hình đặt cạnh nhau. Một tỷ lệ chung lệch tới 3.29 mm vì ảnh tấm mẫu chụp nghiêng.

![Hộp thoại hiệu chuẩn](images/buoi18_review/b1a_hop_thoai.png)

Sau khi bấm "Dùng hiệu chuẩn này", mỗi chấm có dấu cộng, hai trục x, y xuất phát từ chấm gốc. Thanh dưới có thêm tọa độ mm.

![Đã hiệu chuẩn](images/buoi18_review/b1b_da_hieu_chuan.png)

### Bước 2: đo bằng mm

![Vật ở giữa, ĐẠT](images/buoi18_review/b2_vat_giua.png)

### Bước 3: cùng vật, chỗ khác

Nhấn PgDown từ `vat_giua`: tới `vat_phai`, rồi `vat_trai`. So nhãn `ranh` ở hai ảnh: số px khác nhau, số mm như nhau.

![Vật bên phải, ĐẠT](images/buoi18_review/b3_vat_phai.png)

![Vật bên trái, ĐẠT](images/buoi18_review/b3_vat_trai.png)

### Bước 4: hàng hỏng

Chỉ nhãn `ranh` chuyển đỏ, các phép đo khác vẫn đạt.

![Rãnh rộng, KHÔNG ĐẠT](images/buoi18_review/b4_loi_ranh_rong.png)

### Bước 5: một tỷ lệ chung sai thế nào

Chọn "Một tỷ lệ chung" rồi gắn vào Pipeline.

![Chọn một tỷ lệ chung](images/buoi18_review/b5a_chon_mot_ty_le.png)

Cùng ảnh `vat_trai` vừa ĐẠT ở bước 3, giờ 5 trong 6 phép đo KHÔNG ĐẠT. Góc vuông cũng đọc thành 87.8°. Hàng tốt bị loại chỉ vì phép đổi sai.

![Một tỷ lệ chung, KHÔNG ĐẠT](images/buoi18_review/b5b_mot_ty_le_sai.png)

### Bước 6: cả thư mục

![Chạy cả thư mục](images/buoi18_review/b6_ca_thu_muc.png)

### Bước 7: job cũ

![Job buổi 12 vẫn đo px](images/buoi18_review/b7_job_cu.png)

### Hai điểm về giao diện, chưa sửa

- **Bước 7:** góc dưới phải vẫn ghi "Đã hiệu chuẩn: 0.1755 mm/px" vì viewer còn giữ hiệu chuẩn của job mở trước. Số đo của job cũ không bị ảnh hưởng, nhưng dễ
  gây hiểu nhầm. Trước mắt, bấm Hiệu chuẩn ▸ Bỏ hiệu chuẩn.
- Cột "Kết quả" ở bảng Pipeline bị khuất một phần, phải kéo ngang hoặc bấm vào dòng để xem đủ.
