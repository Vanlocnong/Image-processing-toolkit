# Vision Toolkit

Bộ tool xử lý ảnh xám kiểu Cognex VisionPro, tự viết bằng Python + OpenCV + NumPy.

**Mục tiêu:** một phần mềm vision dùng được cho 3 loại job:

| Job | Tool |
|---|---|
| Định vị | Pattern Match → Fixture (hệ tọa độ bám vật) |
| Đo lường | Caliper, Line/Circle fit, Gauge, Calibration pixel → mm |
| Ngoại quan | Blob, Histogram, so với mẫu chuẩn |

Các tool được nối bằng Pipeline/Job cấu hình JSON, sau này có GUI vẽ ROI.

**Trạng thái:** Giai đoạn 0 (setup) xong. Có lớp nền `ROI`, `Tool`, `HistogramTool`, bộ ảnh mẫu tổng hợp và 9 test.

## Cài đặt (Windows, PowerShell)

```powershell
cd D:\4.project\VisionToolkit
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Lệnh thường dùng

```powershell
python samples\generate_samples.py   # tạo ảnh mẫu tổng hợp vào samples\images
pytest -v                             # chạy test
```

## Khái niệm cốt lõi

- **ROI**: vùng ảnh cần xử lý (`RectROI`, `CircleROI`; sau thêm rotated-rect, annulus, polygon).
- **Tool**: nhận ảnh xám + ROI + tham số, trả về `ToolResult` (giá trị đo, pass/fail, tọa độ, overlay).
- **Pipeline**: chuỗi Tool chạy tuần tự (Giai đoạn 4).
- **Fixture**: hệ tọa độ bám theo vật, bù lệch vị trí (Giai đoạn 4).

Ví dụ:

```python
import cv2
from vision_toolkit.core import RectROI
from vision_toolkit.tools import HistogramTool

img = cv2.imread("samples/images/gradient.png", cv2.IMREAD_GRAYSCALE)
r = HistogramTool().run(img, RectROI(0, 0, 50, 240))
print(r["mean"], r["std"])
```

## Ảnh mẫu (samples/images)

| File | Nội dung | Đáp án |
|---|---|---|
| edge_vertical.png | cạnh tối→sáng thẳng đứng | x = 150.3 px |
| edge_slanted.png | cạnh nghiêng 5° | x = 160.0 tại hàng giữa |
| blobs.png | 3 hình tròn + 1 chữ nhật | tâm, diện tích |
| circle.png | hình tròn | tâm (160.25, 120.75), r = 70.5 |
| gradient.png | ánh sáng không đều | 30 → 220 |

Đáp án đầy đủ trong `samples/images/ground_truth.json`.
