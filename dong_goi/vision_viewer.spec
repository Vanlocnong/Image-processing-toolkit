# Cấu hình PyInstaller cho viewer. Đừng chạy trực tiếp, dùng:  python dong_goi/build.py
# (file .spec là code Python, PyInstaller chạy nó với sẵn các tên Analysis, PYZ, EXE, COLLECT, SPECPATH)
import re
import sys
from pathlib import Path

ROOT = Path(SPECPATH).parent
VERSION = re.search(r'__version__ = "([^"]+)"', (ROOT / "vision_toolkit/__init__.py").read_text("utf-8"))[1]
ICON = ROOT / "vision_toolkit/gui/vision_viewer.ico"

# PyInstaller chỉ tự lần theo `import`. File dữ liệu phải khai tay: (nguồn, thư mục đích trong gói).
# Giữ đúng cấu trúc của dự án để app_paths.resource_root() dùng chung cho cả hai cách chạy.
datas = [
    (str(ROOT / "samples/images"), "samples/images"),
    (str(ROOT / "samples/plate"), "samples/plate"),
    (str(ROOT / "samples/public"), "samples/public"),
    (str(ROOT / "samples/sfr"), "samples/sfr"),
    (str(ROOT / "samples/calib"), "samples/calib"),
    (str(ROOT / "samples/anh_sang"), "samples/anh_sang"),
    (str(ROOT / "samples/ma_va_chu"), "samples/ma_va_chu"),
    (str(ROOT / "samples/bayer"), "samples/bayer"),
    (str(ROOT / "docs/tam_mau_a4.pdf"), "docs"),
    (str(ROOT / "vision_toolkit/jobs/*.json"), "vision_toolkit/jobs"),
    (str(ICON), "vision_toolkit/gui"),
]

a = Analysis(
    [str(ROOT / "dong_goi/entry.py")],
    pathex=[str(ROOT)],
    datas=datas,
    excludes=["tkinter", "matplotlib", "PIL", "pytest", "IPython", "setuptools", "pip",
              "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick"],
)

# Bỏ file to mà viewer không dùng:
#   opencv_videoio_ffmpeg : đọc/ghi video (ta chỉ giải mã ảnh)
#   opengl32sw            : OpenGL giả bằng CPU (viewer vẽ bằng QPainter, không dùng OpenGL)
#   Qt6Pdf, Qt6Qml/Quick..., Qt6VirtualKeyboard : bị kéo theo bởi plugin không dùng
#   translations          : bản dịch hộp thoại của Qt
BO = re.compile(r"opencv_videoio_ffmpeg|opengl32sw|Qt6?(Pdf|Qml|Quick|VirtualKeyboard|Network)"
                r"|q(t)?pdf\.|virtualkeyboard|[/\\]translations[/\\]|plugins[/\\](tls|networkinformation)", re.I)
bo_ra = [t for t in a.binaries + a.datas if BO.search(t[0])]
print("BO KHOI GOI:", *sorted(t[0] for t in bo_ra), sep="\n  ")
a.binaries = [t for t in a.binaries if not BO.search(t[0])]
a.datas = [t for t in a.datas if not BO.search(t[0])]

version_info = None
if sys.platform == "win32":      # hiện ở chuột phải > Properties > Details
    from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable,
                                                     VarFileInfo, VarStruct, VSVersionInfo)
    nums = tuple(int(n) for n in VERSION.split(".")) + (0,)
    version_info = VSVersionInfo(
        ffi=FixedFileInfo(filevers=nums, prodvers=nums),
        kids=[StringFileInfo([StringTable("040904B0", [
            StringStruct("FileDescription", "Vision Toolkit Viewer"), StringStruct("FileVersion", VERSION),
            StringStruct("ProductName", "Vision Toolkit"), StringStruct("ProductVersion", VERSION),
            StringStruct("OriginalFilename", "VisionViewer.exe")])]),
            VarFileInfo([VarStruct("Translation", [0x0409, 1200])])])

exe = EXE(
    PYZ(a.pure), a.scripts, [],
    exclude_binaries=True,           # onedir: .exe nhỏ + thư mục _internal (onefile thì gộp hết vào .exe)
    name="VisionViewer",
    console=False,                   # ứng dụng cửa sổ: không hiện cửa sổ đen
    upx=False,                       # nén UPX hay bị phần mềm diệt virus báo nhầm
    icon=str(ICON),
    version=version_info,
)
COLLECT(exe, a.binaries, a.datas, upx=False, name="VisionViewer")
