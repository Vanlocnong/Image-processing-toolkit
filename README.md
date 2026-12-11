# Vision Toolkit

Bộ tool xử lý ảnh xám kiểu Cognex VisionPro, tự viết bằng Python + OpenCV + NumPy.

**Mục tiêu:** một phần mềm vision dùng được cho 3 loại job:

| Job | Tool |
|---|---|
| Định vị | Pattern Match → Fixture (hệ tọa độ bám vật) |
| Đo lường | Caliper, Line/Circle fit, Gauge, Calibration pixel → mm |
| Ngoại quan | Blob, Histogram, so với mẫu chuẩn |

Các tool được nối bằng Pipeline/Job cấu hình JSON, sau này có GUI vẽ ROI.

**Trạng thái:** Giai đoạn 1 đang làm. Có lớp nền `ROI` (gồm `RotatedRectROI`), `Tool`, `HistogramTool`, `CaliperTool` (dò nhiều cạnh subpixel, đo bề rộng cặp cạnh, quét theo hướng bất kỳ), bộ ảnh mẫu tổng hợp và 68 test.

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
python scripts\caliper_demo.py        # đo thử bằng Caliper, lưu overlay + đồ thị vào output\caliper
python scripts\caliper_rotated_demo.py  # Caliper với ROI xoay trên thanh nghiêng 5°, lưu vào output\caliper_rotated
```

## Khái niệm cốt lõi

- **ROI**: vùng ảnh cần xử lý (`RectROI`, `RotatedRectROI`, `CircleROI`; sau thêm annulus, polygon).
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

Đo bề rộng bằng Caliper:

```python
from tests.synthetic import make_bars
from vision_toolkit.tools import CaliperTool

img = make_bars([(120.4, 200.7)])                     # thanh sáng tự sinh, rộng 80.3 px
r = CaliperTool(mode="pair", expected_width=80).run(img, RectROI(80, 20, 160, 200))
print(r["width"], r["edges"])                         # r.overlay là ảnh BGR để xem
```

Đặt ROI cắt ngang cạnh, cạnh cách hai đầu ROI ít nhất khoảng 6 px. Sai số hệ thống của parabol
3 điểm với cạnh mờ kiểu quang học: tối đa khoảng 0.02 px khi `filter_sigma=1`, 0.04 px khi tắt lọc.

![Đo bề rộng thanh sáng bằng Caliper](docs/images/caliper_bar_width.png)

### Caliper với ROI xoay

`RotatedRectROI(cx, cy, width, height, angle_deg)`: trục u dọc width là hướng quét, trục v dọc height là
hướng chiếu. Trục y của ảnh hướng xuống nên `angle_deg > 0` quay thuận chiều kim đồng hồ trên màn hình
(giống `cv2.RotatedRect`). Ảnh được lấy mẫu lại trên lưới xoay bằng nội suy song tuyến tự viết (float64).
Với ROI xoay, `pos` là khoảng cách có dấu từ tâm ROI; mọi cạnh có thêm `x`, `y` trong tọa độ ảnh.

```python
from tests.synthetic import make_slanted_bars
from vision_toolkit.core import RotatedRectROI

img = make_slanted_bars([(-40.15, 40.15)], angle_deg=5)    # thanh rộng 80.3 px nghiêng 5°
r = CaliperTool(mode="pair").run(img, RotatedRectROI(159.5, 119.5, 160, 30, angle_deg=5))
print(r["width"])                                          # ≈ 80.33; ROI thẳng trục cho ≈ 80.6
```

Góc ROI phải khớp góc vật: lệch δ thì bề rộng dài ra w/cos δ. Với thanh 80 px, lệch quá khoảng 1° là
vượt 0.05 px. Đây là lý do cần Fixture (Giai đoạn 4) để xoay ROI theo vật.

![ROI thẳng trục và ROI xoay trên thanh nghiêng 5°](docs/images/caliper_rotated_compare.png)

## Ảnh mẫu (samples/images)

| File | Nội dung | Đáp án |
|---|---|---|
| edge_vertical.png | cạnh tối→sáng thẳng đứng | x = 150.3 px |
| edge_slanted.png | cạnh nghiêng 5° | x = 160.0 tại hàng y = 120 |
| blobs.png | 3 hình tròn + 1 chữ nhật | tâm, diện tích |
| circle.png | hình tròn | tâm (160.25, 120.75), r = 70.5 |
| gradient.png | ánh sáng không đều | 30 → 220 |

Đáp án đầy đủ trong `samples/images/ground_truth.json`.
