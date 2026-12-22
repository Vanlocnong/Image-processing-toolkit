# Buổi 13 — Đóng gói thử viewer thành .exe

![Sơ đồ khái niệm buổi 13](images/packaging_concept.png)

## 1. Bài toán

Mục tiêu cuối của dự án là một phần mềm dùng được độc lập. Hôm nay muốn mở viewer thì máy phải có Python 3.15, venv, numpy,
OpenCV, PySide6. Buổi này đóng tất cả vào một thư mục: chép sang máy Windows khác, bấm đúp là chạy.

Làm sớm, khi phần mềm còn nhỏ, vì đóng gói hay lộ ra những giả định ngầm trong code (mục 4). Càng để lâu càng nhiều chỗ phải sửa.

## 2. PyInstaller làm gì

Nó **không** dịch Python sang mã máy. Nó gom ba thứ lại: code của ta (đã biên dịch thành bytecode), các thư viện, và chính trình
thông dịch Python. `VisionViewer.exe` chỉ là bộ khởi động nhỏ: nạp `python315.dll` đi kèm rồi chạy `dong_goi/entry.py`.

1. **Lần theo `import`** từ `entry.py` để biết cần module nào. Vì thế code được gom tự động.
2. **Tìm DLL** mà các module đó cần.
3. **File dữ liệu thì không ai `import`**, nên PyInstaller không thể biết. Ảnh mẫu, job, icon phải khai tay trong `datas` của
   `dong_goi/vision_viewer.spec`. Quên khai là lỗi hay gặp nhất: chạy từ mã nguồn thì được, chạy .exe thì thiếu file.

PyInstaller không build chéo: muốn .exe cho Windows phải build trên Windows.

## 3. Cách build

```powershell
cd D:\4.project\VisionToolkit                          # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                           # bật môi trường ảo
pip install -r dong_goi\requirements-build.txt         # PyInstaller + đúng phiên bản thư viện đã thử
python dong_goi\build.py                               # vài phút; kết quả trong dist\
```

`build.py` làm 5 bước, hỏng bước nào thì dừng ở đó: tự kiểm tra bản mã nguồn → PyInstaller → chép giấy phép → tự kiểm tra bản
.exe và so số đo → nén .zip.

Không cần build trên PC cũng được: mỗi Pull Request, GitHub Actions tự làm việc này trên máy Windows của GitHub
(`.github/workflows/dong-goi.yml`).

## 4. Ba giả định của code cũ mà đóng gói làm lộ ra

| Giả định | Vì sao hỏng khi thành .exe | Đã sửa |
|---|---|---|
| Thư mục chương trình ghi được | `_internal` có thể nằm ở chỗ chỉ đọc, và bị thay trọn khi cập nhật bản mới: job người dùng lưu trong đó sẽ mất | `gui/app_paths.py`: tài nguyên đi kèm (chỉ đọc) tách khỏi job của người dùng (`Documents\VisionToolkit\jobs`) |
| Thư mục hiện tại là thư mục dự án | bấm đúp .exe thì thư mục hiện tại là bất kỳ | ảnh ghi tương đối trong file Tool giờ tính từ gốc tài nguyên. Đây là lỗi **có sẵn** từ buổi 10, chạy từ mã nguồn ở thư mục khác cũng gặp |
| Có console để in lỗi | ứng dụng cửa sổ có `sys.stderr = None`: traceback biến mất, bấm nút mà không có gì xảy ra | `gui/crash_log.py`: ghi `%LOCALAPPDATA%\VisionToolkit\viewer.log` và hiện hộp thoại |

Nhận biết đang chạy từ .exe: PyInstaller đặt `sys.frozen = True` và `sys._MEIPASS` = thư mục tài nguyên. Chỉ `app_paths.py` hỏi hai
biến này; phần còn lại của code không cần biết mình đang được đóng gói.

## 5. Làm sao biết gói thật sự chạy được?

"Chạy được trên máy mình" không chứng minh gì: máy lập trình có sẵn Python và mọi thư viện, gói thiếu file vẫn có thể mượn được.
Nên viewer có chế độ tự kiểm tra:

```powershell
VisionViewer.exe --self-test bao_cao.json anh_chup.png
```

Nó mở viewer thật, chạy job buổi 12 trên 12 ảnh tấm chi tiết và so kết luận với đáp án, chạy 3 job tool, lưu + mở file trong thư mục
có dấu tiếng Việt, rồi liệt kê mọi module và DLL đang nạp: file nào nằm ngoài gói và ngoài `C:\Windows` thì báo HỎNG.

### Kết quả (22/12/2026, máy Windows của GitHub)

| Kiểm tra | Kết quả |
|---|---|
| Bản mã nguồn, Windows Server 2025, Python 3.15.3 | 21/21 mục đạt |
| Bản .exe, cùng máy | 21/21 mục đạt; 6826 số đo **giống hệt** bản mã nguồn (lệch cho phép 1e-9) |
| Bản .exe, máy khác (Windows Server 2022), chỉ có thư mục đã đóng gói, PATH không có Python, thư mục có dấu tiếng Việt | 21/21 mục đạt |
| Dung lượng | thư mục 195 MB, nén còn 77 MB. Lớn nhất: `cv2.pyd` 90 MB, OpenBLAS của numpy 21 MB |

"6826 số" gồm mọi giá trị đo của mọi bước: tọa độ, bán kính, góc, điểm khớp, danh sách điểm của Caliper.

Giới hạn của phép thử: đây là Windows Server chạy trên máy ảo, không phải Windows 11 trên PC thật, và không ai nhìn cửa sổ bằng mắt.
Font, độ phóng màn hình và thao tác chuột cần bạn kiểm ở mục 8.

## 6. Lựa chọn và đánh đổi

| Vấn đề | Cách khác | Đã chọn | Vì sao / cái giá |
|---|---|---|---|
| Công cụ | Nuitka: dịch Python sang C, khó đọc ngược code hơn | PyInstaller | build nhanh, không cần trình biên dịch C, hỗ trợ 3.15. Cái giá: code Python trong gói đọc ngược được, không sao vì repo công khai |
| Kiểu gói | onefile: một file .exe | onedir: một thư mục | mở ngay, không phải bung ra thư mục tạm mỗi lần; DLL Qt nằm riêng nên thay được (LGPL yêu cầu). Cái giá: phải gửi cả thư mục |
| Dung lượng | nén UPX | bỏ file không dùng (codec video, OpenGL phần mềm, bản dịch Qt) | file nén UPX hay bị diệt virus báo nhầm |
| Phiên bản thư viện | luôn lấy bản mới nhất | ghi cố định trong `requirements-build.txt` | hôm nay và năm sau build ra cùng một thứ. Cái giá: phải tự nâng |

## 7. Còn thiếu gì để phát hành (Giai đoạn 8)

- **Chữ ký số**: chưa có, nên Windows SmartScreen có thể chặn lần đầu ("More info" → "Run anyway"). Chứng chỉ mất phí hằng năm.
- **Bộ cài đặt** (Inno Setup / MSIX): shortcut, gỡ cài đặt, mở file job bằng bấm đúp.
- **Chưa thử** trên máy có camera, màn hình phóng to 150 %, hay phần mềm diệt virus của bên thứ ba.

## 8. Hướng dẫn review

**Lấy bản .exe** (không cần build): mở [PR #12](https://github.com/Vanlocnong/Image-processing-toolkit/pull/12) → tab **Checks** →
"Test và đóng gói (Windows)" → cuối trang, mục **Artifacts** → `VisionViewer-windows`. Phải đăng nhập GitHub; file được giữ 90 ngày.
Giải nén vào một thư mục **ngoài** dự án, ví dụ `D:\VisionViewer`, để chắc chắn nó không dựa vào code trong dự án.

1. Bấm đúp `VisionViewer.exe`. Windows có thể hiện "Windows protected your PC": bấm *More info* → *Run anyway* (chưa có chữ ký số).
2. Chữ tiếng Việt, cỡ chữ và icon trên thanh taskbar có đúng không?
3. **Pipeline ▸ Mở Pipeline…**: hộp thoại mở sẵn ở job mẫu. Chọn `buoi12_do_luong.json`: 15 bước, ĐẠT.
4. PgDown qua 12 ảnh, kết luận giống bảng ở `docs/buoi12_gauge.md` mục 4.
5. Bấm đúp `g_rong_ranh`, sửa dung sai, **Lưu Pipeline…**: hộp thoại giờ mở ở `Documents\VisionToolkit\jobs`. Lưu, đóng, mở lại: dung sai
   mới còn đó.
6. **File ▸ Ảnh mẫu ▸ bar_slanted.png**, vẽ RotatedRect cắt ngang thanh: Caliper chạy như trước. Kéo thả một ảnh của bạn vào cửa sổ.
7. **Trợ giúp ▸ Giới thiệu…**: ghi "bản đóng gói (.exe)", Python 3.15.3, chỗ lưu job và file log.
8. Thử thật sự: chép cả thư mục sang một máy Windows không có Python.

**Chạy từ mã nguồn** (kiểm tra không hỏng gì):

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo
git fetch origin                                 # tải commit mới, chưa đổi file nào
git switch claude/project-thread-exbpb0          # sang nhánh buổi 13 (sau khi merge: git switch main; git pull)
python -m pytest -q                              # mong đợi 370 passed
python -m vision_toolkit.gui.viewer vision_toolkit\jobs\buoi12_do_luong.json
```
