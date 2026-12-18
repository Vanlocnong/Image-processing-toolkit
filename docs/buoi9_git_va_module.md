# Buổi 9: Git và cách Python tìm, chạy module

Buổi này không thêm tool vision. Mục tiêu là hiểu hai thứ chạy ngầm sau mọi buổi trước:
**git** (lịch sử và cách code đi từ máy Claude tới PC của bạn) và **import** (vì sao một dòng
`from vision_toolkit.tools import CaliperTool` chạy được, và vì sao đôi khi không).

![Sơ đồ khái niệm buổi 9](images/git_module_concept.png)

Mọi lệnh dưới đây chạy trong PowerShell trên PC. Chú thích sau dấu `#` là giải thích, gõ hay không đều
được (PowerShell cũng coi `#` là chú thích).

---

## Phần A — Python tìm module ở đâu

### A1. Công cụ "bác sĩ": `python -m vision_toolkit`

```powershell
cd D:\4.project\VisionToolkit        # vào thư mục dự án
.\.venv\Scripts\Activate.ps1         # bật venv: từ giờ 'python' là python trong .venv
python -m vision_toolkit             # chạy package vision_toolkit như một chương trình
```

`python -m vision_toolkit` tìm file `vision_toolkit\__main__.py` và chạy nó. File đó gọi
`vision_toolkit\doctor.py`, in ra:

| Dòng | Đọc thế nào |
|---|---|
| `python.exe` | phải nằm trong `...\VisionToolkit\.venv\Scripts\`. Nếu là `C:\Users\...\Python315\python.exe` thì venv chưa bật. |
| `venv đang bật` | so `sys.prefix` (môi trường đang chạy) với `sys.base_prefix` (Python gốc). Khác nhau ⇒ đang trong venv. |
| `vision_toolkit` | thư mục code được nạp. Phải là `D:\4.project\VisionToolkit\vision_toolkit`. |
| `cài editable` | `có` ⇒ sửa file `.py` là lần chạy sau thấy ngay, không cần `pip install` lại. |
| `Thư viện` | phiên bản + file được nạp. Có chữ `CHE KHUẤT` ⇒ xem A3. |
| `sys.path` | danh sách thư mục import đi tìm, theo đúng thứ tự. |
| `Git` | nhánh, commit, số file sửa mà chưa commit. |

Khi có lỗi lạ kiểu "máy này chạy, máy kia không", chạy lệnh này trước rồi gửi kết quả cho Claude.

### A2. venv chỉ là PATH

```powershell
Get-Command python | Select-Object Source     # 'python' đang trỏ tới file nào?
deactivate                                    # tắt venv
Get-Command python | Select-Object Source     # giờ trỏ tới Python hệ thống
python -m vision_toolkit                      # chạy thử: có thể báo "No module named vision_toolkit"
.\.venv\Scripts\Activate.ps1                  # bật lại
$env:PATH -split ';' | Select-Object -First 2 # thư mục đầu tiên trong PATH là .venv\Scripts
```

`Activate.ps1` không cài gì cả: nó chỉ chèn `.venv\Scripts` vào ĐẦU biến `PATH`. Windows tìm `python.exe`
theo thứ tự PATH, gặp bản của venv trước. Python đó tự biết `site-packages` của nó là `.venv\Lib\site-packages`,
nơi pip đã cài numpy, OpenCV, PySide6.

### A3. Che khuất (shadowing): file trùng tên thư viện

```powershell
mkdir $env:TEMP\thu_che -Force | Out-Null                 # tạo thư mục thử trong TEMP
Set-Location $env:TEMP\thu_che                            # đứng ở đó
Set-Content cv2.py "print('day la cv2.py CUA TOI')"       # tạo file trùng tên OpenCV
python -c "import cv2; print(cv2.__file__)"               # import nhầm file vừa tạo
python -m vision_toolkit                                  # bác sĩ báo: cv2 bị CHE KHUẤT
Remove-Item cv2.py                                        # xóa file trùng tên
python -c "import cv2; print(cv2.__file__)"               # giờ ra OpenCV thật trong site-packages
cd D:\4.project\VisionToolkit                             # quay về dự án
```

Vì sao: với `python -c` và `python -m`, phần tử đầu tiên của `sys.path` là thư mục hiện tại. Với
`python file.py`, đó là thư mục chứa file. Import dừng ở chỗ ĐẦU TIÊN tìm thấy, nên `cv2.py` của bạn thắng
OpenCV thật. Lỗi thường gặp sau đó là `AttributeError: module 'cv2' has no attribute 'imread'`: thư viện
"mất" hàm, thực ra là import nhầm file. Tránh đặt tên file trùng: `cv2.py`, `numpy.py`, `random.py`, `statistics.py`, `test.py`...

### A4. `pip install -e` cài cái gì, và vì sao script nào cũng có `sys.path.insert`

```powershell
Get-ChildItem .venv\Lib\site-packages\__editable__*     # 2 file "chỉ đường", không có code
python -c "import tests.synthetic; print('OK')"          # đứng ở thư mục dự án: OK
cd ..                                                    # ra ngoài thư mục dự án
python -c "import vision_toolkit; print('OK')"           # vẫn OK: được cài editable
python -c "import tests.synthetic"                       # LỖI: No module named 'tests'
cd D:\4.project\VisionToolkit
```

`pip install -e .` không copy code. Nó đặt vào `site-packages` một file `.pth` và một "finder" có bảng
ánh xạ `{'vision_toolkit': 'D:\4.project\VisionToolkit\vision_toolkit'}`. Chỉ `vision_toolkit` được ánh xạ
(do `pyproject.toml` ghi `include = ["vision_toolkit*"]`). `tests/` và `scripts/` không được cài, nên:

- `import tests.synthetic` chỉ chạy được khi thư mục dự án nằm trong `sys.path` (đứng ở đó và dùng `-c`/`-m`,
  hoặc pytest tự thêm).
- `python scripts\validate_rotation.py` đặt `sys.path[0] = ...\scripts`, không phải thư mục dự án. Vì thế đầu
  mỗi script có `sys.path.insert(0, str(ROOT))` với `ROOT` = thư mục cha của `scripts`.

### A5. Import chạy file đúng MỘT lần

```powershell
python -c "import sys, vision_toolkit; print('vision_toolkit.tools' in sys.modules); import vision_toolkit.tools; print('vision_toolkit.tools' in sys.modules)"
```

In `False` rồi `True`. Lần đầu import, Python chạy toàn bộ file (với package là `__init__.py`), cất module
vào `sys.modules`. Lần sau chỉ lấy lại từ đó. Hệ quả thực tế: đang mở viewer mà sửa code tool thì viewer
KHÔNG thấy thay đổi, phải đóng mở lại. Và mọi lệnh nằm ngoài hàm trong một file sẽ chạy khi file đó bị
import: xem bài tập `exercises\buoi9\bt1_chay_rieng_thi_dung`.

---

## Phần B — Git trên repo thật (các lệnh an toàn)

### B1. Nhìn trạng thái

```powershell
git status                          # đang ở nhánh nào, file nào sửa / staged / chưa theo dõi
git log --oneline --graph -12       # 12 commit gần nhất, vẽ cả nhánh rẽ và chỗ merge
git branch -a                       # nhánh cục bộ + nhánh trên GitHub (remotes/origin/...)
git remote -v                       # 'origin' trỏ tới địa chỉ GitHub nào
```

### B2. Đi qua 4 vùng trên một nhánh nháp, rồi xóa

```powershell
git switch -c thu-nghiem                 # tạo nhánh mới từ chỗ đang đứng và chuyển sang
Set-Content ghi_chu_thu.txt "thu git"    # 1. thư mục làm việc: file mới
git status                               #    -> Untracked files
git add ghi_chu_thu.txt                  # 2. đưa vào staging
git status                               #    -> Changes to be committed
git commit -m "Thử commit"               # 3. thành commit trong repo cục bộ (.git)
git log --oneline -3                     #    commit mới nằm trên đầu nhánh thu-nghiem
git switch main                          # về main: file ghi_chu_thu.txt BIẾN MẤT khỏi thư mục
git switch thu-nghiem                    # sang lại: file hiện lại
git switch main
git branch -D thu-nghiem                 # xóa nhánh nháp (chưa push nên GitHub không biết gì)
```

Điểm cần thấy: nhánh không phải bản copy thư mục. `git switch` viết lại thư mục làm việc cho khớp với commit
mà nhánh trỏ tới. Bước 4 (push lên GitHub) cố ý bỏ qua: nhánh nháp này không cần lên mây.

### B3. Xem trước một PR trước khi merge

```powershell
git fetch origin                                              # tải commit mới từ GitHub, CHƯA đụng thư mục
git log --oneline main..origin/claude/project-thread-ffy90u   # các commit có trên nhánh PR mà main chưa có
git diff --stat main origin/claude/project-thread-ffy90u      # file nào đổi, bao nhiêu dòng
```

`fetch` an toàn tuyệt đối: chỉ cập nhật bản sao `origin/...` trong `.git`. `pull` = `fetch` + `merge` vào
nhánh đang đứng.

### B4. Sau khi PR được merge

```powershell
git switch main         # đứng ở main
git pull                # kéo merge commit mới về
git log --oneline -3    # dòng đầu là merge commit của PR
python -m pytest -q     # chạy lại test trên PC
```

Nếu `git pull` báo "Your local changes ... would be overwritten": có file bạn sửa mà chưa commit trùng với
file trong PR. Xem bằng `git status`; muốn bỏ thay đổi của mình thì `git restore <file>`, muốn giữ thì
`git stash` (cất tạm), `git pull`, rồi `git stash pop` (lấy lại).

---

## Phần C — Bài tập

| Bài | Nội dung |
|---|---|
| `exercises\buoi9\bt1_chay_rieng_thi_dung` | module chạy riêng thì đúng, import vào trạm đo thì sai (nhỏ) |
| `exercises\buoi9\bt2_xung_dot_merge` | gỡ xung đột merge trong repo nháp, giữ cả hai thay đổi (vừa) |

## Kiểm tra trong viewer

Buổi 9 không đổi viewer hay tool nào. Kiểm tra nhanh mọi thứ vẫn chạy sau khi `git pull`:

```powershell
python -m vision_toolkit.gui.viewer samples\images\bar_slanted.png   # mở viewer như mọi lần
```

Vẽ ROI, chạy Caliper / LineFinder / CircleFinder / Blob / PatternMatch như hướng dẫn buổi 8: kết quả phải
y hệt trước khi pull.
