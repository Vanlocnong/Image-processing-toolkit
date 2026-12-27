# Buổi 21: sửa job ngay trên cây tool

![Ba luật khi sửa job](images/job_edit_concept.png)

## 1. Bài toán

Buổi 20 cho nhìn thấy job, nhưng muốn đổi thì vẫn phải sửa file JSON hoặc viết Python. Từ buổi này, cả job dựng được bằng chuột: thêm tool, kéo dây,
đổi thứ tự, xóa, hoàn tác. Nối số đo vào tham số là buổi 22, tab Code là buổi 23.

## 2. Ba luật và lý do

**Kéo dây hỏi hai câu.** Đầu ra có hợp kiểu với đầu vào không (bảng `ACCEPTS` buổi 20)? Bước nguồn có nằm trên bước nhận không? Pipeline chạy từ trên
xuống, nên nguồn nằm dưới thì lúc cần chưa có số đo. Sai một câu thì dây không gắn, và lý do hiện ngay lúc đang kéo.

**Đổi thứ tự có khoảng cho phép.** Một bước phải nằm dưới mọi bước nó lấy số liệu, và trên mọi bước dùng nó. Ví dụ `lo_phai` nằm được giữa `fx_mau` và
`fx_2lo`. Lúc kéo, khoảng này tô xanh.

**Xóa thì đầu vào thành "chưa nối", không thành "đứng yên".** Xóa `fx_mau` thì ROI của `lo_trai` không còn phép dời T. Nếu phần mềm lặng lẽ cho ROI đứng
yên, ảnh nào vật nằm gần đúng chỗ vẫn ra số, có thể đo nhầm chỗ mà báo ĐẠT. Vì vậy bước đó báo LỖI cho tới khi nối lại, hoặc bạn tự chọn "cho ROI
đứng yên theo ảnh" bằng chuột phải.

## 3. Hai chỗ dễ sai mà phần mềm tự lo

**Đổi nguồn của Fixture.** Fixture nhớ tư thế lúc train, `T = pose_now @ pose_train⁻¹`. Đổi nguồn mà giữ `pose_train` cũ thì công thức trộn hai điểm mốc khác
nhau: ROI bị dời sai mà không có lỗi nào. Nên đổi nguồn là tư thế cũ bị bỏ, và Fixture đó được train lại trên **ảnh train của job**, dù bạn đang mở ảnh khác.

**Vẽ ROI trên ảnh không phải ảnh train.** Job luôn lưu ROI theo ảnh train, lúc chạy mới dời bằng T. Vẽ trên ảnh vật đã xoay mà lưu nguyên tọa độ thì ROI bị dời hai lần.
Khi thêm tool có Fixture, viewer đưa ROI về ảnh train bằng `T⁻¹`. Không đưa về được (Fixture lỗi, hoặc tool không nhận ROI xoay) thì từ chối và nói cần mở ảnh nào.

## 4. Lựa chọn và đánh đổi

| Vấn đề | Cách khác | Đã chọn | Vì sao và cái giá |
|---|---|---|---|
| Kéo bước quá khoảng | Cho kéo, tự cắt dây | Từ chối, nói lý do | Mất dây mà không hay thì khó tìm. Muốn thật thì phải bỏ dây trước |
| Xóa bước đang được dùng | Cấm xóa, hoặc xóa lây | Cho xóa, đầu vào thành "chưa nối" | Thay được một tool mà không phải dựng lại phần sau. Job tạm thời LỖI |
| Hoàn tác | Viết phép sửa ngược cho từng thao tác | Chụp lại danh sách bước trước mỗi lần sửa | Không thể đảo ngược sai. Tốn bộ nhớ hơn: giữ 50 lần gần nhất |
| Job dựng dở | Không cho chạy | Viewer chạy được, chạy thư mục thì từ chối | Thấy kết quả từng bước khi đang dựng. Lên hàng loạt phải là job đủ dây |
| Tool mới lấy ở đâu | Hộp thoại riêng cho từng tool | Lấy tool + ROI đang thử ở bảng điều khiển | Thử ra số rồi mới đưa vào job. Chưa sửa được tool đã nằm trong job |

## 5. Thao tác

| Muốn | Làm |
|---|---|
| Nối dây | Kéo từ đầu ra (xanh) tới đầu vào (tím), kéo ngược cũng được. Hoặc chuột phải ▸ Nối từ / Nối tới |
| Nối tới bước ở xa | Giữ chuột sát mép trên hoặc dưới thì cây tự cuộn. Dừng trên bước đang gập thì nó tự mở |
| Bỏ dây | Chọn dòng đầu vào, Delete |
| Đổi thứ tự | Kéo dòng tên bước, hoặc Alt+↑ / Alt+↓ |
| Xóa, đổi tên bước | Delete, F2 |
| Thêm bước | Nút Thêm bước. Tool và Fixture nằm sau bước đang chọn, Gauge nằm cuối job |
| Hoàn tác, làm lại | Ctrl+Z, Ctrl+Y (gồm cả sửa dung sai và train lại) |
| Hủy khi đang kéo | Esc |

**Job mẫu không bị ghi đè nữa.** Lưu khi đang mở `buoi…_` hoặc `vidu_…` trong thư mục `jobs` thì viewer hỏi chỗ lưu, gợi ý tên `…_cua_toi.json`. Job bạn tự đặt tên
vẫn lưu thẳng như cũ. File job chỉ đổi định dạng (version 4) khi còn đầu vào chưa nối.

## 6. Thay đổi trong code

| | File | Nội dung |
|---|---|---|
| Thêm | `core/job_edit.py` | `connect`, `connect_error`, `disconnect`, `insert_step`, `remove_step`, `rename_step`, `move_step`, `move_range`, `History` |
| Thêm | `tests/test_job_edit.py`, `scripts/capture_buoi21.py` | 43 test; script dựng và sửa job bằng chuột giả lập |
| Sửa | `core/pipeline.py` | `UNWIRED`, `unwired()`, `untrained()`, `train_missing()`, `run(partial=…)`; job không có bước nào thì không còn là ĐẠT |
| Sửa | `core/terminals.py`, `core/batch.py`, `run_folder.py`, `gui/batch_dialog.py` | hiện đầu vào chưa nối; từ chối chạy thư mục khi job chưa đủ dây |
| Sửa | `gui/job_tree.py` | kéo thả, phím tắt, menu chuột phải |
| Sửa | `gui/viewer.py`, `gui/app_paths.py`, `gui/self_test.py` | Job mới, Thêm bước, hoàn tác, không ghi đè job mẫu; bản .exe tự kiểm tra thêm phần sửa job |
| Sửa lỗi | `gui/viewer.py`, `tools/gauge.py` | đổi Gauge sang mm khi đang đo thứ không đổi được (vd. điểm khớp) làm cây tool gặp lỗi; giờ báo rõ và giữ giá trị cũ |

Thuật toán đo không đổi.

## 7. Hướng dẫn review trên viewer

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git fetch origin                                 # tải thông tin commit mới, chưa đổi file nào
git switch claude/project-thread-yqyd1w          # sang nhánh buổi 21 (sau khi merge: git switch main)
git pull                                         # cập nhật nhánh lên bản mới nhất
python -m pytest -q                              # chạy test, mong đợi 678 passed, vài phút
python -m vision_toolkit.gui.viewer              # mở viewer
```

**A. Sửa job có sẵn**

1. Ctrl+Shift+P, mở `buoi12_do_luong.json`. Kết luận ĐẠT.
2. Kéo dòng *Tâm* của `lo_trai` tới *Đường 1* của `g_song_song` (giữ chuột sát mép dưới để cây cuộn). Dây màu đỏ, thanh dưới nói "một điểm không có góc". Thả ra: không có gì đổi.
3. Kéo dòng tên `lo_phai` lên trên `fx_mau`: vạch đỏ, không cho. Kéo lên ngay trên `lo_trai`: vạch xanh, đổi chỗ, vẫn ĐẠT.
4. Bấm tên `fx_mau`, nhấn Delete. Hai lỗ hiện LỖI và "chưa nối", các bước sau LỖI hoặc BỎ QUA.
5. Ctrl+Z hai lần: về như lúc mở, chữ "chưa lưu" biến mất.
6. Xóa `vet_ban` rồi Ctrl+Shift+S: viewer hỏi chỗ lưu, gợi ý `buoi12_do_luong_cua_toi.json`. Bấm Cancel, rồi Ctrl+Z.

**B. Dựng job mới**

1. Mở ảnh `samples\plate\train.png`, rồi Pipeline ▸ Job mới (Ctrl+N).
2. Bên phải chọn PatternMatch, vẽ ROI quanh chữ F, bấm "Train mẫu từ ROI", rồi nhấn Delete để xóa ROI (tìm cả ảnh).
3. Thêm bước ▸ PatternMatch, đặt tên `mau_F`. Thêm bước ▸ Fixture từ một tư thế. Kéo *Tư thế* tới *Tư thế nguồn*.
4. Chọn CircleFinder, vẽ vành khuyên quanh lỗ trái, Thêm bước, "Dời ROI theo" để `fx_1`. Làm tương tự với lỗ phải.
5. Thêm bước ▸ Gauge: Khoảng cách hai điểm. Kéo *Tâm* của từng lỗ vào *Điểm 1*, *Điểm 2*. Bấm đúp vào Gauge, đặt danh nghĩa 240, dung sai ±0.1.
6. PgDown qua các ảnh `lech_…`: ROI đi theo vật, vẫn ĐẠT.

![Job năm bước dựng bằng chuột, chạy trên ảnh vật đã xoay](images/buoi21/a4_job_tu_dung.png)

## 8. Chưa kiểm chứng và chưa làm

- Mới chạy trên Linux với chuột giả lập. Cảm giác kéo và tốc độ tự cuộn trên Windows cần bạn thử tay; `python scripts\capture_buoi21.py` tự chạy phần còn lại.
- Chưa sửa được tham số hay ROI của tool đã nằm trong job: phải thêm tool mới, nối lại, rồi xóa tool cũ.
- Thêm tool **không** Fixture trên ảnh khác ảnh train, rồi sau đó mới nối Fixture: ROI được hiểu theo ảnh train nên có thể nhảy chỗ. Chọn Fixture ngay trong hộp thoại thì không gặp.
