# Buổi 11 — Pipeline + Fixture (Giai đoạn 4)

![Sơ đồ khái niệm buổi 11](images/pipeline_fixture_concept.png)

## 1. Bài toán

Từ buổi 1 tới 10, mỗi tool chạy một mình với ROI vẽ cố định trên ảnh. Trên dây chuyền thật, vật không bao giờ
nằm đúng chỗ cũ: dời vài mm, xoay vài độ, có khi đặt ngược. Buổi 10 đã chứng minh: ROI đứng yên thì 12–22/24
lần đo sai hoặc hụt. Buổi 11 làm hai thứ VisionPro gọi là **CogFixtureTool** và **ToolBlock**:

- **Fixture**: tìm tư thế (pose) của vật, tính phép T, dời mọi ROI theo vật.
- **Pipeline**: chạy nhiều bước nối tiếp, bước sau dùng kết quả bước trước (định vị → fixture → đo / soi).

## 2. Pose và công thức T

**Pose** = một `Transform2D` đi từ hệ tọa độ **gắn vào vật** (gốc = điểm mốc, trục x = hướng của vật) sang hệ ảnh.
Tool định vị cho pose (trường mới `ToolResult.pose`):

| Tool | pose | ghi chú |
|---|---|---|
| PatternMatch | tâm + góc kết quả tốt nhất | góc −180..180°, phân biệt được đặt ngược nếu mẫu không đối xứng |
| LineFinder | điểm trên đường + góc đường | góc chỉ trong (−90, 90]: đường thẳng không có "đầu" ⇒ không biết vật quay 180° |
| CircleFinder | tâm, góc = 0 | vòng tròn không có hướng |
| Blob | trọng tâm blob số 0, góc = 0 | trục chính blob mơ hồ 180°, tròn thì không có |
| Caliper, Histogram | `None` | không định vị |

Hai cách lấy pose cho Fixture (`FixtureStep` có 1 hoặc 2 nguồn):

- **1 nguồn**: pose của tool đó (thường là PatternMatch).
- **2 nguồn**: gốc = điểm 1, trục x hướng về điểm 2: `pose_from_points(p1, p2)`, góc = `atan2(dy, dx)`.

Công thức (lúc train đo `pose_train` một lần, mỗi ảnh mới đo `pose_now`):

```
điểm vẽ trên ảnh train  ──pose_train⁻¹──▶  tọa độ trên vật (u, v)  ──pose_now──▶  điểm trên ảnh mới

T = pose_now @ pose_train⁻¹          roi_now = roi_train.transformed(T)
kết quả về hệ train: T.inverse().apply(x, y)
```

- **Vì sao đúng**: tọa độ (u, v) của một điểm trên vật không đổi giữa hai ảnh (vật cứng). Đi ngược về (u, v)
  rồi đi xuôi sang ảnh mới.
- **Kiểm tra nhanh**: ảnh mới chính là ảnh train ⇒ `pose_now = pose_train` ⇒ `T = I`. Test có kiểm.
- **Thứ tự `@` quan trọng**: `A @ B` = làm B trước. Viết ngược (`pose_train⁻¹ @ pose_now`) vẫn đúng khi vật chỉ
  dời (phép dời giao hoán), sai khi xoay. Đó là bài tập 1.
- Caliper, Finder, Blob **không biết gì về Fixture**: chúng chỉ nhận một ROI đã dời. Đây là lý do buổi 10 bắt mọi
  ROI có `transformed(T)`.
- Bảng Fixture hiện "dời (dx, dy), xoay dθ" **tính tại điểm mốc**, không phải `(T.tx, T.ty)`: `T.tx, T.ty` là
  chỗ gốc ảnh (0, 0) bị đưa tới; xoay 10° quanh điểm mốc cách gốc 300 px thì gốc ảnh "dời" ~50 px dù vật gần như
  đứng yên.

**Đánh đổi: lưu ROI theo hệ nào?**

| Cách | Ưu | Nhược |
|---|---|---|
| **Tọa độ ảnh train + lưu `pose_train` (chọn)** | số trong JSON là pixel nhìn thấy trên ảnh train, sửa tay được; train lại điểm mốc không phải vẽ lại ROI | phải lưu thêm `pose_train`; ảnh train phải tốt |
| Tọa độ hệ vật (VisionPro "Fixture space") | không cần `pose_train`, ROI "thuộc về" vật | số liệu khó đọc (gốc ở dấu F, trục xoay theo vật); đổi điểm mốc là phải đổi mọi ROI |

Hai cách tương đương về toán: `ROI_vật = pose_train⁻¹(ROI_train)`.

## 3. Pipeline (`core/pipeline.py`)

```python
from vision_toolkit.core import Pipeline
p = Pipeline("tam_chi_tiet")
p.add_tool("dinh_vi", PatternMatchTool(tpl, min_score=0.8, angle_min=-180, angle_max=180))
p.add_fixture("fx_mau", "dinh_vi")                                            # Fixture thô
p.add_tool("lo_trai", CircleFinderTool(...), AnnulusROI(...), fixture="fx_mau")
p.add_tool("lo_phai", CircleFinderTool(...), AnnulusROI(...), fixture="fx_mau")
p.add_fixture("fx_2lo", "lo_trai", "lo_phai")                                 # Fixture tinh
p.add_tool("be_rong_ranh", CaliperTool(mode="pair", ...), RotatedRectROI(...), fixture="fx_2lo")
p.add_tool("canh_tren", LineFinderTool(...), RotatedRectROI(...), fixture="fx_2lo")
p.add_tool("vet_ban", BlobTool(polarity="dark", ..., expected_count=0), RotatedRectROI(...), fixture="fx_2lo")
p.train(anh_train)              # đo pose_train của mọi Fixture
kq = p.run(anh_moi)             # kq.passed, kq["be_rong_ranh"]["width"], kq.steps["lo_trai"].to_train(x, y)
```

Những quyết định thiết kế (và vì sao):

1. **Kiểm tra ngay lúc thêm bước**, không đợi lúc chạy: tên trùng, fixture/nguồn chưa có hoặc sai loại, loại ROI
   tool không nhận, dùng fixture mà không có ROI. Bước chỉ được tham chiếu bước **phía trên** ⇒ không bao giờ có
   vòng lặp, thứ tự chạy = thứ tự thêm.
2. **Fixture lỗi ⇒ BỎ QUA bước phụ thuộc** (trạng thái `BỎ QUA`, `roi = None`), Pipeline báo `LỖI`. Không bao
   giờ chạy với ROI chưa dời hay T của ảnh trước: đo nhầm chỗ mà vẫn báo OK nguy hiểm hơn báo lỗi rất nhiều
   (bài tập 2). Fixture 2 nguồn báo rõ nguồn nào hỏng.
3. **Không giữ trạng thái giữa hai lần `run`** (trừ `pose_train`). Mỗi ảnh tính lại từ đầu; test chạy ảnh tốt →
   ảnh lỗi → ảnh tốt để chắc chắn.
4. **`train()` kiểu giao dịch**: không train được Fixture nào thì trả lại toàn bộ `pose_train` cũ.
5. Bước Fixture cũng trả `ToolResult` (tool_name "Fixture"): bảng kết quả, log, JSON xử lý một kiểu cho mọi bước.
6. `passed` = mọi bước chạy được **và** không bước nào `passed=False`. Dung sai đo lường (rãnh 24 ± 0.1) chưa có:
   đó là việc của **Gauge** (buổi sau). Hiện ảnh rãnh 27 px vẫn ĐẠT, chỉ thấy số 27.0 trong bảng.

**Đánh đổi: pipeline "danh sách tuần tự" hay "đồ thị"?** VisionPro ToolBlock cho nối dây tự do giữa các tool
(đồ thị). Ta chọn danh sách tuần tự + tham chiếu ngược lên: đủ cho định vị → đo → soi, dễ đọc, dễ lưu JSON, không
cần sắp xếp topo. Khi cần rẽ nhánh (nếu-thì) hay vòng lặp, sẽ xem lại ở Giai đoạn 5.

File job: `io/pipeline_file.py`, định dạng `vision_toolkit.pipeline` v1, lưu kèm `train_pose` ⇒ mở là chạy được,
không cần ảnh train. Mẫu: `vision_toolkit/jobs/buoi11_tam_chi_tiet.json` (sinh bởi `samples/generate_plate.py`).

## 4. Ảnh mẫu: tấm chi tiết

`tests/synthetic.make_plate(pose, ...)`: tấm 380×240 px sáng trên nền tối, dấu F, hai lỗ r = 22 cách 240 px,
rãnh rộng 24, vùng soi vết bẩn. Mọi kích thước định nghĩa trong hệ tấm ⇒ vẽ ở tư thế nào cũng biết ground truth.
Vẽ trực tiếp (siêu lấy mẫu ×4, mờ quang học σ 1, nhiễu σ 2), **không xoay ảnh** ⇒ không có sai số nội suy như
buổi 10.

`samples/plate/`: `train.png`, 6 ảnh `lech_*` (dời, xoay ±6.5…41°, đặt ngược 176°), 3 ảnh `loi_*`
(thiếu dấu F, vết bẩn r = 4, rãnh 27 px), `ground_truth.json`.

## 5. Kiểm chứng (`scripts/validate_fixture.py`, 24 tư thế ngẫu nhiên, góc −180..180°)

![Fixture thô vs tinh, có/không Fixture](images/validate_fixture.png)

| | Fixture thô: mẫu F (PatternMatch) | Fixture tinh: 2 lỗ cách 240 px |
|---|---|---|
| sai số góc RMS / max | 0.045° / 0.095° | 0.0074° / 0.0115° |
| sai vị trí ROI ở dấu F | 0.011 px | 0.014 px |
| … ở lỗ phải (cách F 282 px) | 0.22 px (max 0.46) | 0.032 px (max 0.043) |
| … ở góc phải dưới (cách F 372 px) | 0.29 px (max 0.61) | 0.043 px (max 0.061) |

Đo được (24/24 ảnh ĐẠT, ~0.6 s/ảnh cho 8 bước, phần lớn là PatternMatch −180..180°):

- bề rộng rãnh **24.002 ± 0.010 px** (thật 24.0); khoảng cách 2 lỗ **240.000 ± 0.009 px**.
- **Không Fixture** (cùng ROI, không gắn fx): chỉ **1/24** ảnh đo đúng bề rộng.

Nhận xét thẳng:

1. **Sai vị trí ROI ≈ sai góc × cánh tay đòn.** Fixture thô đúng ở chính dấu F (0.01 px) nhưng xa 282 px thì
   0.045° = 0.00079 rad × 282 ≈ 0.22 px. Góc từ PatternMatch đo trên mẫu chỉ 45×53 px nên kém; hai lỗ cách 240 px
   cho góc tốt hơn ~6 lần. Đó là lý do làm **2 tầng**: thô để đặt ROI tìm lỗ (ROI rộng 22 px, sai 0.5 px không sao),
   tinh để đặt ROI đo. Giống fiducial ở 2 góc tấm PCB trong máy SMT.
2. Ở dự án thật, sai ROI 0.2 px thường **không làm sai phép đo** (Caliper đo bề rộng trong ROI, dời ROI 0.2 px
   cạnh vẫn nằm trong ROI). Nó quan trọng khi: ROI hẹp sát cạnh, đo khoảng cách từ điểm mốc, hoặc đổi kết quả về hệ
   train để so dung sai. Test `test_results_mapped_back_to_train_frame_repeat` cho thấy: đổi tâm lỗ phải về hệ
   train qua Fixture thô lệch tới ~0.3 px, qua Fixture tinh ≤ 0.05 px.
3. **min_score là ranh giới an toàn.** Ảnh thiếu dấu F: PatternMatch vẫn thấy chỗ "giống" với điểm 0.69 (góc
   rãnh). Với min_score 0.6 (thử lúc đầu), Fixture đặt nhầm và 1 lỗ vẫn "tìm thấy". Ảnh tốt cho 0.99 ⇒ chọn 0.8.
   Bài học: chọn min_score dựa trên **khoảng cách giữa điểm của ảnh tốt và điểm của ảnh không có vật**, không
   chọn theo cảm giác.
4. **Bán kính lỗ đo 21.92 thay vì 22.0** (lệch đều −0.08 px, độ lặp 0.004 px). Đây là sai số **hệ thống** của
   CircleFinder trên lỗ nhỏ: caliper rộng 5 px cắt một cung cong (trung bình cạnh lùi ra ~w²/(24r) ≈ 0.05 px)
   cộng làm mờ trên biên cong. Ước tính ~0.09 px, khớp cỡ độ lớn nhưng **chưa kiểm chứng riêng**. Không ảnh hưởng
   tâm (đối xứng). Khi có Calibration (pixel → mm), sai số hệ thống kiểu này sẽ được bù bằng mẫu chuẩn.

## 6. Viewer

![Viewer chạy Pipeline trên tấm xoay 38°](images/viewer_pipeline.png)

![Ảnh thiếu dấu F: Fixture lỗi, mọi bước phụ thuộc BỎ QUA](images/viewer_pipeline_loi.png)

![Ảnh có vết bẩn: bước vet_ban KHÔNG ĐẠT, bấm dòng để xem chi tiết blob + histogram](images/viewer_pipeline_vet_ban.png)

- Menu **Pipeline**: Mở (Ctrl+Shift+P), Chạy (F6), Train lại Fixture trên ảnh này, Lưu, Đóng.
- **Train lại chỉ dùng trên ảnh train** (hoặc ảnh vật đặt đúng chỗ như ảnh train). Lý do: Train lại đo lại pose_train trên ảnh đang mở, còn ROI các bước giữ nguyên tọa độ vẽ trên ảnh train. Trên ảnh lệch, ROI không trùm lên vật nên tool không thấy gì, viewer báo "Không train được" kèm tên ảnh train, và pose_train cũ giữ nguyên (train là giao dịch trọn gói). Giống VisionPro: train trên ảnh chuẩn, không train trên ảnh sản xuất.
- Khung **Pipeline** (trái): từng bước, trạng thái `OK / KHÔNG ĐẠT / LỖI / BỎ QUA`, tóm tắt, tool + fixture dùng.
  Bấm một dòng ⇒ bảng Kết quả bên phải hiện chi tiết bước đó (dùng lại bảng của từng tool, đồ thị histogram/profile).
- ROI đã dời vẽ **xanh lơ** kèm tên bước; mỗi Fixture vẽ trục **đỏ = x**, **lục = y** tại điểm mốc.
- **PgDown / PgUp**: ảnh kế tiếp / trước trong cùng thư mục, Pipeline tự chạy lại. Dùng được cả khi chỉ chạy 1 tool.
- Mở thẳng từ dòng lệnh: `python -m vision_toolkit.gui.viewer vision_toolkit\jobs\buoi11_tam_chi_tiet.json`
  (file job ghi ảnh train ⇒ viewer mở luôn ảnh đó).
- Viewer **chưa dựng/sửa** được Pipeline (thêm bước, vẽ ROI cho từng bước): đó là GUI đầy đủ, Giai đoạn 7.
  Hiện dựng Pipeline bằng Python (`tests/synthetic.plate_pipeline`) rồi lưu JSON.

## 7. Hướng dẫn review trên viewer (mọi tool tới buổi 11)

Mở PowerShell:

```powershell
cd D:\4.project\VisionToolkit          # vào thư mục dự án
git switch main                         # về nhánh chính (sau khi PR buổi 11 đã merge)
git pull                                # tải code mới từ GitHub về máy
.\.venv\Scripts\Activate.ps1            # bật môi trường ảo: từ đây "python" là Python của dự án
pip install -e ".[dev,gui]"             # chỉ cần nếu báo thiếu thư viện; -e = dùng thẳng code trong thư mục
python -m pytest -q                     # chạy toàn bộ test: mong đợi 318 passed
python samples\generate_plate.py        # (tùy chọn) sinh lại ảnh tấm + job: ra đúng file đã có trong git
python -m vision_toolkit.gui.viewer vision_toolkit\jobs\buoi11_tam_chi_tiet.json   # mở viewer kèm Pipeline
```

**A. Pipeline + Fixture (mới)**

1. Viewer mở sẵn `train.png`, khung Pipeline báo **ĐẠT**, hai Fixture "dời (+0.00, +0.00), xoay +0.000°".
2. Bấm **PgDown** liên tục qua 10 ảnh (thứ tự tên file). Mỗi ảnh `lech_*`: ĐẠT; ROI xanh lơ ôm đúng rãnh, lỗ,
   cạnh trên; trục đỏ của `fx_mau` nằm ở dấu F, của `fx_2lo` ở lỗ trái chỉ về lỗ phải. `lech_5_nguoc` (176°):
   trục đỏ chỉ sang TRÁI, mọi thứ vẫn đúng.
3. `loi_mat_dau_F`: **LỖI**, `dinh_vi` KHÔNG ĐẠT (điểm cao nhất ~0.69 < 0.8), mọi bước sau BỎ QUA, không có ROI
   xanh nào. `loi_vet_ban`: **KHÔNG ĐẠT** ở `vet_ban`; bấm dòng đó xem blob (diện tích ~52 px² ≈ π·4²).
   `loi_ranh_27`: ĐẠT nhưng bề rộng 27.0 (chưa có Gauge dung sai).
4. Bấm dòng `fx_2lo` trên ảnh `lech_4_xoay_lon`: so "xoay so với train" với ground truth 38.000°
   (`samples\plate\ground_truth.json`).
5. Bỏ tick "Vẽ ROI đã dời" để chỉ nhìn kết quả các tool.

**B. Từng tool (ôn lại, như buổi 10)** — đóng Pipeline (menu Pipeline ▸ Đóng) để ảnh không tự chạy pipeline:

| Tool | Ảnh (File ▸ Ảnh mẫu) | Làm | Mong đợi |
|---|---|---|---|
| Caliper | `bar_slanted.png` | RotatedRect cắt ngang thanh, mode pair | bề rộng ≈ 80.3 px |
| LineFinder | `edge_slanted.png` | RotatedRect cắt ngang cạnh | góc khớp `edge_slanted` trong `samples\images\ground_truth.json` |
| CircleFinder | `circle.png` / `circle_defect.png` | Annulus: bấm tâm, kéo tới biên | tâm, r; ảnh defect: điểm × ngoại lai |
| Blob | `parts.png` / `blobs.png` | Rect quanh vật, Otsu | số blob, diện tích, trọng tâm |
| Histogram | bất kỳ | không ROI hoặc Rect | mean/std + đồ thị |
| PatternMatch | `Tấm chi tiết ▸ train.png` | Rect quanh dấu F → Train → xóa ROI → PgDown | tìm F ở mọi ảnh lệch, góc đúng (trừ ảnh thiếu F) |
| Lưu/mở Tool | File ▸ Mở Tool + ROI | `jobs\vidu_*.json` | tool + ROI + tham số khôi phục |

## 8. Đã thay đổi gì (cho người đọc code)

- **Mới**: `core/fixture.py` (Fixture, FixtureError, pose_from_result, pose_from_points, offset_from_train),
  `core/pipeline.py` (Pipeline, ToolStep, FixtureStep, StepResult, PipelineResult, roi_outline/roi_graphics/
  axis_graphics), `io/pipeline_file.py` (save/load_pipeline), `samples/generate_plate.py` + `samples/plate/`,
  `vision_toolkit/jobs/buoi11_tam_chi_tiet.json`, `scripts/validate_fixture.py`, `tests/test_fixture_pipeline.py`
  (25 test), bài tập `exercises/buoi11/`.
- **Sửa**: `core/tool.py` (`ToolResult.pose`, có trong `to_dict`), PatternMatch/LineFinder/CircleFinder/Blob đặt
  `pose`; `tests/synthetic.py` (PLATE, make_plate, plate_to_image, plate_pipeline); `gui/viewer.py` (khung + menu
  Pipeline, PgDown/PgUp, mở file .json từ dòng lệnh, ảnh mẫu tấm); `tests/test_viewer.py` (+2 test);
  `core/__init__.py` (xuất Fixture/Pipeline).
- **Không xóa gì.** Tương thích ngược: `ToolResult.pose` mặc định `None`.
