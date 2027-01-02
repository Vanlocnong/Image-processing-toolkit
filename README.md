# Vision Toolkit

Bộ tool xử lý ảnh xám kiểu Cognex VisionPro, tự viết bằng Python + OpenCV + NumPy.

**Mục tiêu:** một phần mềm vision dùng được cho 4 loại job:

| Job | Tool |
|---|---|
| Định vị | Pattern Match → Fixture (hệ tọa độ bám vật) |
| Đo lường | Caliper, Line/Circle fit, Gauge, Calibration pixel → mm |
| Độ nét ảnh | MTF/SFR từ cạnh nghiêng |
| Ngoại quan | Blob, Histogram, so với mẫu chuẩn |

Các tool được nối bằng Pipeline/Job cấu hình JSON, sau này có GUI vẽ ROI.

**Trạng thái:** buổi 26, đổi ảnh Bayer / RAW ↔ ảnh xám; xong Giai đoạn 7 (giao diện kiểu VisionPro: dựng, sửa và viết code cho job ngay trên cây tool); xong Giai đoạn 5; đo bằng mm (buổi 18) mới kiểm chứng trên ảnh giả lập. Có lớp nền `ROI` (gồm `RotatedRectROI`), `Tool`, `HistogramTool`, `CaliperTool` (dò nhiều cạnh subpixel, đo bề rộng cặp cạnh, quét theo hướng bất kỳ), `LineFinderTool` và `CircleFinderTool` (N caliper + fit TLS / tròn hình học, RANSAC loại ngoại lai), `AnnulusROI`, `BlobTool` (ngưỡng Otsu/cố định, gán nhãn 4/8 lân cận, đo diện tích/trọng tâm/góc cứng hoặc mềm subpixel, lọc), `PatternMatchTool` (NCC bất biến độ sáng, đỉnh subpixel, nhiều kết quả, tìm cả góc xoay −180..180° với pyramid thô → tinh), viewer PySide6 (vẽ ROI chữ nhật/xoay/vành khuyên bằng chuột, train mẫu, chạy Tool, xem overlay, histogram + ngưỡng), bộ ảnh mẫu tổng hợp, ảnh thật công khai để kiểm chứng, công cụ kiểm tra môi trường `python -m vision_toolkit`, chuẩn hóa Tool + ROI (buổi 10), **Pipeline + Fixture** (buổi 11: ROI tự đi theo vật, fixture thô → tinh, lỗi định vị thì bỏ qua bước phụ thuộc), **Gauge** (buổi 12: đo khoảng cách / góc giữa các bước, so dung sai), **đóng gói thử thành .exe** (buổi 13: chạy trên Windows không cần Python), **sửa độ lệch Caliper** (buổi 14: fit đỉnh trên ln của gradient), **chạy cả thư mục ảnh + ghi CSV** (buổi 15), **bù sai số bán kính** (buổi 16), **MTF/SFR** (buổi 17), **hiệu chuẩn pixel → mm** (buổi 18), **cấu hình job** (buổi 19: một file giữ Pipeline, thư mục ảnh, kiểu CSV), **cây tool** (buổi 20: đầu vào / đầu ra có kiểu, dây nối giữa các bước), **sửa job bằng chuột** (buổi 21: thêm, xóa, đổi thứ tự bước, kéo dây, hoàn tác), **số đo làm tham số** (buổi 22: ngưỡng tự theo độ sáng nền, có giới hạn; [Outputs]; sửa tool trong job), **code Python trong job** (buổi 23: tab Code của từng tool, bước Script), **đọc mã 1D/2D và chữ in** (buổi 24: `CodeReaderTool`, `OcrTool` dạy bộ chữ, so hai chuỗi), **dựng hình từ số đo** (buổi 25: `CreateLineTool`, `CreateCircleTool`, `IntersectLineLineTool`), **đổi ảnh Bayer / RAW ↔ xám** (buổi 26: `ImageConvertTool`, mở thẳng `.raw` có `.json` đi kèm) và 1084 test.

## Cài đặt (Windows, PowerShell)

```powershell
cd D:\4.project\VisionToolkit
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,gui]"   # gui = PySide6-Essentials cho viewer
```

## Lệnh thường dùng

```powershell
python samples\generate_samples.py   # tạo ảnh mẫu tổng hợp vào samples\images
pytest -v                             # chạy test
python scripts\caliper_demo.py        # đo thử bằng Caliper, lưu overlay + đồ thị vào output\caliper
python scripts\caliper_rotated_demo.py  # Caliper với ROI xoay trên thanh nghiêng 5°, lưu vào output\caliper_rotated
python scripts\finder_demo.py         # LineFinder + CircleFinder (LSQ vs RANSAC), lưu vào output\finder
python scripts\blob_demo.py           # Blob trên parts.png + so đo cứng/mềm, lưu vào output\blob
python scripts\validate_public.py     # kiểm chứng 6 tool trên ảnh thật công khai, lưu vào output\validate
python scripts\validate_rotation.py   # PatternMatch có xoay: độ chính xác 72 góc, tốc độ pyramid, vì sao làm mờ
python -m vision_toolkit.gui.viewer samples\images\bar_slanted.png   # mở viewer (hoặc gõ: vision-viewer)
python samples\generate_plate.py     # buổi 11: ảnh tấm chi tiết (train + 6 lệch + 3 lỗi) + job Pipeline mẫu
python scripts\validate_fixture.py   # buổi 11: Fixture trên 24 tư thế ngẫu nhiên, mẫu F vs 2 lỗ, có/không Fixture
python -m vision_toolkit.gui.viewer vision_toolkit\jobs\buoi11_tam_chi_tiet.json   # mở viewer với Pipeline mẫu
python -m vision_toolkit.gui.viewer vision_toolkit\jobs\buoi12_do_luong.json   # buổi 12: Pipeline có Gauge (dung sai)
python scripts\validate_gauge.py     # buổi 12: độ lặp và độ tuyến tính của phép đo so với dung sai (~1 phút)
python scripts\validate_subpixel.py  # buổi 14: hai cách fit đỉnh, theo độ nét, nhiễu, ảnh thật, rãnh, lỗ (dưới 1 phút)
python -m vision_toolkit.run_folder vision_toolkit\jobs\buoi12_do_luong.json samples\plate   # buổi 15: chạy cả thư mục, CSV vào output\ket_qua
python scripts\validate_batch.py     # buổi 15: lô 37 ảnh biết trước đáp án, chạy hai lần, so từng số (~1 phút)
python samples\generate_sfr.py        # buổi 17: chart 5 ô vuông nghiêng (tốt, lệch ống kính, mất nét) + job đo MTF50 từng vùng
python scripts\validate_mtf.py        # buổi 17: MTF/SFR so với công thức, nhiễu, điều kiện chụp sai, ảnh thật (dưới 1 phút)
python -m vision_toolkit.run_folder vision_toolkit\jobs\buoi19_do_mm_ca_thu_muc.json   # buổi 19: thư mục ảnh và kiểu CSV lấy từ file job
python scripts\capture_buoi20.py    # buổi 20: chạy và chụp các bước review cây tool, lưu vào output\review_buoi20\anh
python scripts\capture_buoi21.py    # buổi 21: dựng và sửa job bằng chuột giả lập, lưu ảnh vào output\review_buoi21\anh
python samples\generate_light.py      # buổi 22: 6 ảnh tấm chi tiết với đèn mạnh yếu, biết trước đáp án
python scripts\capture_buoi22.py    # buổi 22: nối số đo vào tham số, [Outputs], sửa tool bằng chuột giả lập
python scripts\ui_map_buoi22.py     # buổi 22: chụp và đánh số mọi thứ mới trên giao diện (ui_map.py dùng lại cho các buổi sau)
python scripts\capture_buoi23.py    # buổi 23: gõ code, kéo số vào Script, mở job lạ bằng chuột và phím giả lập
python scripts\ui_map_buoi23.py     # buổi 23: chụp và đánh số mọi thứ mới trên giao diện
python samples\generate_label.py      # buổi 24: 9 nhãn có Data Matrix, Code 128, số sê-ri in + bảng chữ để dạy + job mẫu
python scripts\validate_code_ocr.py  # buổi 24: mã nhỏ tới đâu còn đọc được, dạy 1 hay 3 mẫu mỗi ký tự (~1 phút)
python scripts\capture_buoi24.py    # buổi 24: đọc mã, dạy bộ chữ, so hai chuỗi bằng chuột và phím giả lập
python scripts\ui_map_buoi24.py     # buổi 24: chụp và đánh số mọi thứ mới trên giao diện
python scripts\capture_buoi25.py    # buổi 25: dựng giao điểm, vòng tròn, đường gõ số bằng chuột và phím giả lập
python scripts\ui_map_buoi25.py     # buổi 25: chụp và đánh số mọi thứ mới trên giao diện
python scripts\fig_geometry_concept.py  # buổi 25: vẽ lại sơ đồ ba tool dựng hình
python samples\generate_bayer.py     # buổi 26: ảnh Bayer 4 kiểu, 2 file RAW + .json, job mẫu
python scripts\validate_bayer.py     # buổi 26: bốn cách nội suy làm lệch kích thước và MTF bao nhiêu (~30 giây)
python scripts\capture_buoi26.py    # buổi 26: đổi ảnh Bayer, RAW bằng chuột và phím giả lập
python scripts\ui_map_buoi26.py     # buổi 26: chụp và đánh số mọi thứ mới trên giao diện
python scripts\fig_convert_concept.py  # buổi 26: vẽ lại sơ đồ ảnh Bayer
python samples\generate_calib.py      # buổi 18: ảnh tấm mẫu + chi tiết chụp bằng camera nghiêng + job đo bằng mm
python scripts\validate_calibration.py  # buổi 18: một tỷ lệ chung và homography, điều kiện chụp xấu, 24 vị trí (~1 phút)
python scripts\make_target.py        # buổi 18: tạo lại docs\tam_mau_a4.pdf để in
python dong_goi\build.py              # buổi 13: đóng gói viewer thành dist\VisionViewer\VisionViewer.exe (cài dong_goi\requirements-build.txt trước)
python -m vision_toolkit               # "bác sĩ": Python/venv nào, nạp code từ đâu, thư viện, git, module bị che khuất
```

Git và cách Python tìm module (venv, `pip install -e`, `sys.path`, `python -m`): xem
[docs/buoi9_git_va_module.md](docs/buoi9_git_va_module.md).

## Bản .exe

Mỗi Pull Request, GitHub Actions chạy test và đóng gói viewer trên máy Windows; tải ở mục Artifacts của lần chạy. Cách build, cách
kiểm tra và những gì còn thiếu để phát hành: [docs/buoi13_dong_goi.md](docs/buoi13_dong_goi.md).

## Khái niệm cốt lõi

- **ROI**: vùng ảnh cần xử lý (`RectROI`, `RotatedRectROI`, `CircleROI`, `AnnulusROI`, `PolygonROI`). Mọi ROI có
  `contains`, `mask`, `transformed(T)` (dời/xoay theo vật), `to_dict`/`ROI.from_dict`.
- **Tool**: nhận ảnh xám + ROI + tham số, trả về `ToolResult` (giá trị đo, pass/fail, tọa độ, overlay).
  Tham số khai báo một lần trong `Tool.PARAMS` (kiểm tra, form viewer, JSON đều đọc từ đó); chỉ truyền theo tên.
  Chi tiết: [docs/buoi10_chuan_hoa_tool_roi.md](docs/buoi10_chuan_hoa_tool_roi.md).
- **Transform2D**: phép dời + xoay (+ phóng đều) `p' = s·R(θ)·p + t`, có `inverse()` và ghép `A @ B`.
- **Pipeline**: chuỗi bước chạy tuần tự, bước sau dùng kết quả bước trước (`core/pipeline.py`, buổi 11).
- **Chạy cả thư mục**: `FolderSource` → `run_batch` → `ResultLogger`, mỗi lần chạy một thư mục CSV mới (buổi 15).
  Chi tiết: [docs/buoi15_chay_thu_muc_csv.md](docs/buoi15_chay_thu_muc_csv.md).
- **Bù bán kính (buổi 16):** CircleFinder tự bù phần đo hụt do cung cong và do ảnh mờ (tham số **Bù bán kính**); lỗ r = 22 px từ lệch
  −0.073 xuống +0.002 px trên ảnh giả lập. Chi tiết: [docs/buoi16_bu_ban_kinh.md](docs/buoi16_bu_ban_kinh.md).
- **MTF/SFR (buổi 17):** `MtfSfrTool` đo độ nét từ cạnh nghiêng 3–10° (nguyên lý e-SFR của ISO 12233): MTF50, MTF tại tần số tùy chọn, cả đường SFR.
  Cạnh không đủ nghiêng thì từ chối đo. Chi tiết + sai số: [docs/buoi17_mtf_sfr.md](docs/buoi17_mtf_sfr.md).
- **Cấu hình job (buổi 19):** mục `run` trong file Pipeline nhớ thư mục ảnh, kiểu CSV, lưu overlay; viewer báo khi có thay đổi chưa lưu.
  Chi tiết: [docs/buoi19_cau_hinh_job.md](docs/buoi19_cau_hinh_job.md).
- **Cây tool (buổi 20):** khung Pipeline hiện từng bước với đầu vào, đầu ra và dây nối như VisionPro. Tool khai báo đầu ra bằng `OUTPUTS`; luật nối dây ở `core/terminals.py`.
  Chi tiết: [docs/buoi20_cay_tool.md](docs/buoi20_cay_tool.md).
- **Sửa job trên cây (buổi 21):** `core/job_edit.py` thêm / xóa / đổi chỗ / đổi tên bước, nối và bỏ dây; sửa sai thì job còn nguyên. Đầu vào chưa nối
  thì bước báo LỖI, không bao giờ đo tiếp với ROI đứng yên. Chi tiết: [docs/buoi21_sua_job.md](docs/buoi21_sua_job.md).
- **Số đo làm tham số (buổi 22):** `core/links.py`: tham số = hệ số × số đo + số cộng, bắt buộc có giới hạn; ngoài giới hạn hoặc nguồn hỏng thì LỖI, không dùng số cũ.
  Mục `outputs` chọn cột báo ra, không đổi kết luận. Chi tiết: [docs/buoi22_so_do_vao_tham_so.md](docs/buoi22_so_do_vao_tham_so.md).
- **Code trong job (buổi 23):** `core/script.py`: tab Code của tool thêm đầu ra mới, không sửa số đo gốc; bước Script gộp số từ nhiều bước và được kết luận.
  Code hỏng thì LỖI; job lạ có code thì hỏi trước khi chạy. Chi tiết: [docs/buoi23_code_trong_job.md](docs/buoi23_code_trong_job.md).
- **Đọc mã và chữ in (buổi 24):** `tools/code_reader.py` (giải mã bằng zxing-cpp, tự viết phần cứu mã khó và đo chất lượng), `tools/ocr.py` (tự viết, dạy bộ chữ, không chắc thì ghi `?`).
  Gauge `mode="text"` so hai chuỗi. Chi tiết và giới hạn: [docs/buoi24_doc_ma_va_chu.md](docs/buoi24_doc_ma_va_chu.md).
- **Dựng hình (buổi 25):** `tools/geometry.py` + `GeometryStep`. Tool không nhìn ảnh, nhận điểm / đường của bước trên và cho ra điểm / đường mới; `error_gain` cho biết sai số bị phóng to mấy lần,
  gần song song hoặc gần thẳng hàng thì LỖI. Chi tiết và giới hạn: [docs/buoi25_dung_hinh.md](docs/buoi25_dung_hinh.md).
- **Ảnh Bayer / RAW (buổi 26):** `tools/image_convert.py`, `io/raw_file.py`. Bước ImageConvert cho ra ảnh mới, mọi tool phía dưới dùng ảnh đó. File `.raw` cần `.json` ghi rộng, cao, số bit, kiểu Bayer;
  cỡ file phải khớp, nếu không thì LỖI. Ảnh xám đổi ngược được sang Bayer / RAW nhưng không có lại màu. Chi tiết: [docs/buoi26_image_convert.md](docs/buoi26_image_convert.md).
- **Hiệu chuẩn pixel → mm (buổi 18):** chụp tấm mẫu chấm tròn ([docs/tam_mau_a4.pdf](docs/tam_mau_a4.pdf)), tính homography, rồi Gauge đo bằng `unit="mm"`.
  Bù được camera nghiêng, chưa bù méo ống kính. Chi tiết: [docs/buoi18_pixel_sang_mm.md](docs/buoi18_pixel_sang_mm.md).
- **Fixture**: hệ tọa độ bám theo vật, `T = pose_now @ pose_train⁻¹`, ROI chạy = `roi_train.transformed(T)`
  (`core/fixture.py`). Chi tiết + kết quả kiểm chứng: [docs/buoi11_pipeline_fixture.md](docs/buoi11_pipeline_fixture.md).
- **Gauge**: đo từ kết quả các bước trước (số có sẵn, điểm–điểm, điểm–đường, góc) rồi so dung sai. Không có số đo thì không
  bao giờ ĐẠT. Chi tiết + độ chính xác: [docs/buoi12_gauge.md](docs/buoi12_gauge.md).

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

Đặt ROI cắt ngang cạnh, cạnh cách hai đầu ROI ít nhất khoảng 6 px. Đỉnh gradient được
fit theo `subpixel="gauss"` (parabol trên ln của gradient): với cạnh mờ kiểu quang học (σ mờ ≥ 0.5 px) và `filter_sigma=1`, sai số hệ
thống dưới 0.005 px, so với tối đa 0.024 px của `"parabola"`. Cạnh cực nét thì ngược lại. Chi tiết và số đo:
[docs/buoi14_fit_dinh_gauss.md](docs/buoi14_fit_dinh_gauss.md).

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
print(r["width"])                                          # ≈ 80.30; ROI thẳng trục cho ≈ 80.6
```

Góc ROI phải khớp góc vật: lệch δ thì bề rộng dài ra w/cos δ. Với thanh 80 px, lệch quá khoảng 1° là
vượt 0.05 px. Đây là lý do cần Fixture (Giai đoạn 4) để xoay ROI theo vật.

![ROI thẳng trục và ROI xoay trên thanh nghiêng 5°](docs/images/caliper_rotated_compare.png)

## Viewer

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python -m vision_toolkit.gui.viewer samples\images\bar_slanted.png
```

| Thao tác | Cách làm |
|---|---|
| Mở ảnh | Ctrl+O, menu File → Ảnh mẫu, hoặc kéo thả file vào cửa sổ (8/16 bit, ảnh màu tự đổi sang xám) |
| Zoom / kéo ảnh | lăn chuột (zoom quanh con trỏ) · giữ chuột giữa hoặc chuột phải để kéo · F vừa cửa sổ · 1 = 100 % · 8 = ×8 |
| Vẽ ROI thẳng | chọn Loại = Rect, kéo chuột trái từ góc này sang góc kia; biên tự bắt vào ranh giới pixel |
| Vẽ ROI xoay | chọn Loại = RotatedRect, kéo chuột trái **cắt ngang cạnh, theo chiều muốn quét** (đó là trục u) |
| Vẽ vành khuyên | chọn Loại = Annulus (CircleFinder tự chọn), bấm ở **tâm**, kéo tới **biên tròn** cần đo; vành dày 30 px ôm biên đó |
| Sửa ROI | kéo thân để dời, 8 tay nắm vuông để đổi cỡ (cạnh đối diện đứng yên), tay nắm tròn để xoay, hoặc gõ số |
| Sửa vành khuyên | 2 tay nắm vuông trên tia giữa cung: bán kính trong/ngoài · 2 tay nắm tròn: hai đầu cung (kéo quanh tâm, đầu kia đứng yên) |
| Chạy | F5 / nút Run. Mặc định tự chạy lại mỗi khi sửa ROI hoặc tham số |
| Lưu / mở Tool + ROI | File → Lưu Tool + ROI… (Ctrl+S) / Mở Tool + ROI… (Ctrl+Shift+O): file JSON trong `vision_toolkit/jobs/` (có 4 file mẫu `vidu_*.json`) |
| Pipeline (buổi 11) | Pipeline → Mở Pipeline… (Ctrl+Shift+P), chạy F6. Khung trái: từng bước + OK / KHÔNG ĐẠT / LỖI / BỎ QUA; bấm một dòng để xem chi tiết. ROI đã dời vẽ xanh lơ, trục Fixture đỏ (x) / lục (y) |
| Nhãn chữ trên ảnh | Phím **L** hoặc Xem ▸ Nhãn chữ trên ảnh: Gọn / Đầy đủ / Tắt. Vạch lục = đạt, đỏ = không đạt, xám = chưa so dung sai. Bấm một dòng trong bảng Pipeline để làm nổi nhãn của bước đó |
| Sửa dung sai (buổi 12) | bấm đúp dòng Gauge trong bảng Pipeline, hoặc nút Dung sai…; Pipeline chạy lại ngay. Muốn giữ: Pipeline → Lưu Pipeline… |
| Duyệt cả thư mục ảnh | PgDown / PgUp: ảnh kế tiếp / trước cùng thư mục; Pipeline (hoặc Tool) tự chạy lại |

Kết quả: cạnh tối→sáng xanh lá, sáng→tối đỏ, bề rộng vàng, khung ROI Tool đã dùng màu cam.
Ở zoom ≥ 8× có lưới ranh giới pixel để thấy vị trí subpixel. Thanh dưới cùng hiện x, y và mức xám dưới con trỏ.

Thiết kế: viewer không chứa thuật toán. Nó dựng Tool từ `gui/tool_registry.py`, gọi `tool.run(image, roi)`,
rồi vẽ `ToolResult.graphics` (nét vector, tọa độ ảnh). Ảnh đặt lệch (−0.5, −0.5) trong scene để tọa độ scene
trùng tọa độ ảnh (tâm pixel là số nguyên). Hình học ROI khi kéo chuột nằm ở `gui/roi_edit.py`, thuần Python.
Thêm Tool vào viewer = thêm một `ToolSpec` trong `tool_registry.py` (tham số tự đọc từ `Tool.PARAMS`).

![Sơ đồ viewer](docs/images/viewer_concept.png)

![Viewer đo thanh nghiêng 5° bằng ROI xoay](docs/images/viewer_pair_rotated.png)

![Viewer: CircleFinder trên cung 300°](docs/images/viewer_circlefinder.png)

![Viewer: Blob trên parts.png, histogram + ngưỡng ở đồ thị dưới](docs/images/viewer_blob.png)

## Thử thách

`exercises/` chứa 16 bài tập tìm bug của buổi 4–11, tách khỏi code chính. Tất cả đã có lời giải (sửa ngay trong file, chú thích `LỜI GIẢI`) và giải thích trong `docs/loi_giai_thu_thach_buoi4-11.pdf`. Từ buổi 12 tạm dừng bài Thử thách mới. Xem `exercises/README.md`.

## Ảnh mẫu (samples/images)

| File | Nội dung | Đáp án |
|---|---|---|
| edge_vertical.png | cạnh tối→sáng thẳng đứng | x = 150.3 px |
| edge_slanted.png | cạnh nghiêng 5° | x = 160.0 tại hàng y = 120 |
| blobs.png | 3 hình tròn + 1 chữ nhật | tâm; diện tích chỉ gần đúng (cv2.circle), chỉ dùng để đếm |
| circle.png | hình tròn | tâm (160.25, 120.75), r = 70.5 |
| gradient.png | ánh sáng không đều | 30 → 220 |
| bar_slanted.png | thanh sáng nghiêng 5° | rộng 80.3 px, tâm x = 160 tại hàng y = 120 |
| circle_defect.png | như circle.png + 2 bụi + 1 ba-via trên biên | tâm, r như circle.png |
| parts.png | 7 vật tối trên nền sáng (vòng đệm, chốt oval, đĩa, bụi, vật chạm mép) | diện tích, tâm, góc, số lỗ chính xác |

Đáp án đầy đủ trong `samples/images/ground_truth.json`.

### LineFinder và CircleFinder (buổi 5)

Một caliper đo một điểm. Finder đặt N caliper nhỏ dọc hình học kỳ vọng (gọi lại `CaliperTool`), rồi fit
mô hình qua N điểm: nhiễu giảm theo 1/√N, đo được góc / tâm / bán kính, và điểm hỏng (bụi, ba-via) bị RANSAC loại.

| Bước | Đường thẳng | Đường tròn |
|---|---|---|
| ROI | `RotatedRectROI` (u = hướng quét, caliper xếp dọc v) | `AnnulusROI(cx, cy, r_inner, r_outer, start_deg, span_deg)` |
| Fit | TLS / PCA (khoảng cách vuông góc, đúng ở mọi góc) | Kåsa (tuyến tính, khởi tạo) → Gauss-Newton (khoảng cách hình học) |
| Ngoại lai | RANSAC 2 điểm, `inlier_tol` 0.5 px, seed cố định | RANSAC 3 điểm, như bên trái |
| Kết quả | `point`, `angle_deg` ∈ (−90°, 90°], `direction`, `rms` | `cx`, `cy`, `r`, `rms`, `arc_deg` |

```python
from vision_toolkit.core import AnnulusROI, RotatedRectROI
from vision_toolkit.io.image_source import load_gray
from vision_toolkit.tools import CircleFinderTool, LineFinderTool

line = LineFinderTool().run(load_gray("samples/images/edge_slanted.png"), RotatedRectROI(160, 120, 60, 200, -5))
print(line["angle_deg"], line["point"])          # 84.983°, (159.991, 120.001): đúng 85°, (160, 120)

circ = CircleFinderTool().run(load_gray("samples/images/circle_defect.png"), AnnulusROI(160, 120, 55, 90))
print(circ["cx"], circ["cy"], circ["r"], circ["n_used"])   # 160.250, 120.752, 70.469, 21 (loại 3 điểm lỗi)
```

Góc đường thẳng đo từ trục +x, cùng chiều quay với ROI xoay; đường đứng là 90° nhưng có thể báo −89.99°
(chỗ nối của khoảng), nên so hai góc bằng `line_angle_diff`. Không dùng Hough trong Finder: độ chính xác
bị chặn bởi kích thước bin, trong khi Finder đã biết vùng tìm.

![CircleFinder: LSQ thường vs RANSAC trên circle_defect.png](docs/images/finder_circle_ransac.png)

### BlobTool (buổi 6)

Ngưỡng (Otsu hoặc cố định) → ảnh nhị phân → gán nhãn thành phần liên thông (4 hoặc 8 lân cận) → lọc
(diện tích, chạm biên ROI) → đo mỗi blob bằng mômen: diện tích, trọng tâm, elip tương đương (góc, trục dài/ngắn),
chu vi, độ tròn, số lỗ. `expected_count` cho pass/fail kiểu "đủ linh kiện" hoặc "không có khuyết tật" (= 0).

Đo **mềm** (`softness` ≈ |vật − nền|, ngưỡng ở giữa): pixel ở dải biên đếm theo tỉ lệ bị che (cảm biến tích phân
ánh sáng trên diện tích pixel), lõi vật đếm đúng 1. Trên parts.png: diện tích sai ≤ 0.05 %, tâm lệch < 0.006 px
(đo cứng: 0.2–0.4 %, tới 0.09 px). Tô-pô luôn lấy từ ảnh nhị phân cứng.

```python
from vision_toolkit.io.image_source import load_gray
from vision_toolkit.tools import BlobTool

r = BlobTool("dark", threshold_mode="fixed", threshold=120, softness=160, min_area=20,
             exclude_border=True).run(load_gray("samples/images/parts.png"))
print(r["count"], [(b["area"], b["cx"], b["cy"], b["angle_deg"]) for b in r["blobs"]])
```

![Blob trên parts.png](docs/images/blob_parts.png)

![Đo cứng vs mềm trên 40 đĩa](docs/images/blob_hard_vs_soft.png)

### PatternMatchTool (buổi 7)

Train mẫu (cắt vùng ROI chữ nhật) → trượt mẫu trên vùng tìm, mỗi vị trí chấm điểm NCC → các đỉnh ≥ `min_score`,
cách nhau ≥ `min_distance` → đỉnh subpixel bằng mặt bậc hai 3×3 (`quad2d`). NCC trừ trung bình và chia độ lệch
chuẩn của cả hai cửa sổ nên ảnh tối/sáng đi (I' = a·I + b) vẫn cho cùng điểm; SSD thì không. Tử số tính bằng
một phép lọc (FFT), mẫu số bằng ảnh tích phân. Chưa chịu xoay/đổi tỉ lệ (buổi sau: góc + pyramid).

```python
from vision_toolkit.core import RectROI
from vision_toolkit.io.image_source import load_gray
from vision_toolkit.tools import PatternMatchTool
from vision_toolkit.tools.pattern_match import train_template

img = load_gray("samples/public/camera.png")
tpl = train_template(img, RectROI(240, 100, 80, 64))
r = PatternMatchTool(tpl, min_score=0.7).run(img, RectROI(180, 50, 200, 170))
print(r["matches"])          # [{id, x, y (tâm mẫu), score, u, v (góc trên-trái), width, height}]
```

Trong viewer: chọn PatternMatch, vẽ ROI quanh vật mẫu, bấm **Train mẫu từ ROI**, rồi vẽ ROI vùng tìm.

![Khái niệm Pattern Match NCC](docs/images/pattern_concept.png)

![PatternMatch trong viewer](docs/images/viewer_patternmatch.png)

### PatternMatch có xoay + pyramid (buổi 8)

Thêm `angle_min`, `angle_max` (độ, > 0 = thuận kim đồng hồ), `levels` (None = tự chọn) và `smooth_sigma` (mặc định 1).
Mặc định của Tool vẫn là 0..0 (không xoay, như buổi 7); viewer mặc định −180..180.

1. **Pyramid**: `pyr_down` (Gauss 5×5 rồi bỏ 1 pixel/2) đến khi cạnh ngắn của mẫu còn ≥ 12 px. Ít pixel hơn 4×/cấp,
   và mẫu nhỏ đi nên bước góc được phép to gấp đôi/cấp (δ = 1/r rad, r = nửa đường chéo mẫu: góc xa nhất dịch ~1 px).
2. **Cấp đỉnh**: quét mọi góc; mỗi góc một mẫu xoay (ánh xạ ngược + song tuyến) kèm **mặt nạ** (4 góc trống không tính);
   NCC có mặt nạ = 3 phép lọc. Max theo góc ⇒ ứng viên (x, y, góc).
3. **Xuống từng cấp**: ×2 tọa độ, chỉ thử 3 góc trong cửa sổ ±3 px. **Cấp 0**: leo đồi + parabol theo góc, quad2d theo (x, y).
4. **Làm mờ σ = 1** cả ảnh lẫn mẫu: mẫu xoay bị nội suy làm mờ theo góc, ảnh thật thì không; độ mờ lệch đó kéo lệch
   góc (0.24° max khi σ = 0 → 0.09° khi σ = 1). Bonus: vị trí ở góc 0 cũng tốt hơn (0.031 → 0.007 px RMS).

```python
r = PatternMatchTool(tpl, angle_min=-180, angle_max=180).run(img)
m = r["matches"][0]          # {id, x, y, angle, score, u, v, width, height, corners}
```

| Kết quả (camera.png, nhiễu σ 2) | |
|---|---|
| 72 góc −180..180°, dịch lẻ ±10 px | góc RMS 0.03° (max 0.08°), vị trí RMS 0.02 px (max 0.04) |
| Thời gian −180..180°, ảnh 512×512, mẫu 80×64 | 1 cấp ~10 s · 2 cấp ~1.1 s · 3 cấp (tự chọn) ~0.25 s (40× nhanh hơn) |

Quét góc + NCC so với feature (ORB/AKAZE): quét góc chính xác hơn và chịu được mẫu ít góc cạnh, nhưng tốn theo số góc
và chưa chịu đổi tỉ lệ; feature không cần quét, chịu xoay/tỉ lệ/che khuất, nhưng cần nhiều điểm đặc trưng và kém chính xác.

![Khái niệm xoay + pyramid](docs/images/pattern_rotation_concept.png)

![Độ chính xác theo góc, vì sao làm mờ](docs/images/validate_rotation_accuracy.png)

![Tốc độ có/không pyramid](docs/images/validate_rotation_speed.png)

![PatternMatch xoay trong viewer](docs/images/viewer_patternmatch_rotation.png)

## Kiểm chứng trên ảnh thật (buổi 7)

`samples/public/` chứa ảnh thật công khai (xem `SOURCES.md`). Không có ground truth tuyệt đối nên
`scripts/validate_public.py` dịch ảnh một lượng lẻ biết trước (pha Fourier) + nhiễu σ = 2 rồi so lượng dịch đo được:

| Tool | RMS sai số dịch | max | lặp lại σ |
|---|---|---|---|
| PatternMatch (camera), từ buổi 8 làm mờ σ 1 | 0.007 px (buổi 7: 0.031) | 0.017 | 0.003 |
| CircleFinder, inlier_tol 0.5 (đồng xu) | 0.052 | 0.175 | 0.055 |
| CircleFinder, inlier_tol 1.0 (đồng xu) | 0.014 | 0.044 | 0.002 |
| Blob cứng / mềm (đồng xu) | 0.095 / 0.034 | 0.195 / 0.069 | 0.037 / 0.014 |
| LineFinder / Caliper (cạnh tòa nhà) | 0.032 / 0.036 | 0.057 / 0.058 | 0.004 / 0.005 |

Bài học chỉ ảnh thật mới lộ: (1) mép đồng xu thật lệch tròn ~0.4 px nên `inlier_tol` 0.5 làm RANSAC lúc chọn 26, lúc 27
điểm ⇒ kết quả nhảy; đặt ≈ 2–3 × độ lệch hình dạng. (2) coins.png sáng không đều: Otsu toàn ảnh đếm "đúng" 24 blob
nhưng một blob là nền dính đồng xu, cần làm phẳng nền trước. (3) đỉnh NCC có sai số hình chữ S theo phần lẻ
(pixel locking) tới ~0.065 px; từ buổi 8 PatternMatch làm mờ σ = 1 cả ảnh lẫn mẫu nên còn ~0.019 px.

![Sai số dịch chuyển trên ảnh thật](docs/images/validate_shift_errors.png)

![NCC vs SSD khi ảnh tối đi](docs/images/validate_ncc_vs_ssd.png)
