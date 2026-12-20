# Buổi 10 — Chuẩn hóa class Tool + ROI (Giai đoạn 3)

![Sơ đồ khái niệm buổi 10](images/tool_roi_standard_concept.png)

## 1. Vì sao phải chuẩn hóa bây giờ

Sau 9 buổi ta có 6 tool chạy tốt, nhưng mỗi tool tự lo phần "hành chính" theo một kiểu:

| Vấn đề | Trước buổi 10 | Hậu quả |
|---|---|---|
| Tham số khai báo 2 nơi | `__init__` của Tool + `Param(...)` trong `gui/tool_registry.py` | Lệch nhau: PatternMatch góc mặc định 0..0 (Tool) vs −180..180 (viewer); `inlier_tol` "> 0" vs "≥ 0.01" |
| Kiểm tra tham số | mỗi tool tự viết chuỗi `if ... raise` | thông báo lỗi mỗi nơi một kiểu, dễ quên kiểm tra |
| Kiểm tra loại ROI | mỗi tool tự `isinstance` | CircleFinder báo một kiểu, Caliper một kiểu |
| Lưu cấu hình | không có | mỗi lần mở viewer phải vẽ ROI, gõ lại tham số |
| ROI đi theo vật | không có | chưa làm Fixture được |

Giai đoạn 4 (Pipeline + Fixture) và 5 (Job JSON) đều cần ba thứ: **tham số đọc/ghi được theo tên**, **Tool tạo lại được
từ dữ liệu thuần**, **ROI biến đổi được theo vật**. Làm ở đây, một lần, trong lớp cơ sở.

## 2. Param: một nguồn duy nhất cho tham số

```python
class CaliperTool(Tool):
    name = "Caliper"
    ROI_TYPES = (RectROI, RotatedRectROI)
    PARAMS = (
        Param("filter_sigma", "float", 1.0, label="Lọc Gauss σ (px)", minimum=0, maximum=10, step=0.1),
        Param("max_edges", "int", None, label="Số cạnh tối đa", minimum=0, maximum=1000, optional=True),
        ...
    )
```

- `Param.validate(value)` kiểm tra khoảng + kiểu, và **ép kiểu**: ô chọn của GUI trả chữ `"8"` → `8`;
  JSON trả `5.0` cho số nguyên → `5`; `True` không được nhận là số 1.
- `optional=True`: cho phép `None` ("không dùng / tự động"). GUI hiện chữ ở giá trị `minimum`, nên giá trị thật
  phải **lớn hơn** `minimum` (vd `max_edges` phải ≥ 1).
- `hidden=True`: tham số kỹ thuật (seed, số vòng RANSAC) không hiện trên viewer nhưng vẫn lưu vào file.
- Mặc định sai khoảng thì lỗi ngay **lúc import** (khai báo sai bị bắt sớm nhất có thể).
- Viewer (`ToolSpec`) không khai báo tham số nữa: đọc `tool_cls.PARAMS`. Muốn mặc định khác trên viewer thì dùng
  `overrides` (chỉ PatternMatch: tìm mọi góc −180..180).

**Đánh đổi** — vì sao không dùng cách khác:

| Cách | Ưu | Nhược |
|---|---|---|
| Đọc chữ ký `__init__` bằng `inspect.signature` | không phải viết thêm gì | chỉ có tên + mặc định; không có khoảng hợp lệ, nhãn, bước |
| `@dataclass` cho Tool | gọn, có sẵn `__init__`/so sánh | kiểm tra khoảng vẫn phải viết tay trong `__post_init__`; khó gắn nhãn GUI |
| Thư viện ngoài (pydantic) | mạnh, kiểm tra kiểu tự động | thêm phụ thuộc, "phép màu" khó học; ta chỉ cần 4 kiểu |
| **`PARAMS` tự viết (chọn)** | một chỗ, đủ thông tin cho kiểm tra + GUI + JSON, ~100 dòng đọc hiểu được | Tool có thêm phần "mô tả GUI" (label, step) — chấp nhận, VisionPro cũng làm vậy |

## 3. Vòng đời Tool (lớp cơ sở `Tool`)

```
Tool(**params)   chỉ nhận theo TÊN (BlobTool("dark") giờ báo lỗi — phải BlobTool(polarity="dark"))
  → gán mặc định từ PARAMS
  → set_params(**params):  Param.validate từng giá trị → gán → _configure()
                           _configure lỗi (kiểm tra chéo) ⇒ trả lại TOÀN BỘ giá trị cũ rồi báo lỗi
run(image, roi)
  → validate_image (2D, uint8/16) → check_roi (ROI_TYPES, ROI_REQUIRED) → _process (thuật toán)
  → mọi lỗi thành ToolResult(success=False, message=...) — pipeline không sập
```

- `_configure()` là chỗ của lớp con cho: kiểm tra liên quan nhiều tham số (Blob `max_area ≥ min_area`,
  PatternMatch `angle_max ≥ angle_min`) và **giá trị suy ra** (Finder dựng lại Caliper con; PatternMatch
  `_min_distance` tự động). Trước buổi 10, PatternMatch ghi đè `min_distance = None` bằng giá trị tự động ⇒
  đọc lại thì mất thông tin "tự động". Giờ tham số giữ `None`, giá trị dùng nằm ở `_min_distance`.
- **Sổ đăng ký** `Tool._registry`: `__init_subclass__` chạy khi Python đọc xong định nghĩa một lớp con, tự ghi
  `name → lớp`. `Tool.from_dict({"tool": "Caliper", ...})` tra tên là ra lớp, không cần chuỗi `if/elif`.
  `_FinderBase` không đặt `name` nên không đăng ký (nó chỉ là phần chung).
- `to_dict()` / `Tool.from_dict()`; dữ liệu đã "dạy" (mẫu PatternMatch) nằm ở `state`, mã hóa PNG base64
  (không mất dữ liệu, giữ được ảnh 16 bit).
- `ToolResult.to_dict()` + `jsonable()`: đổi `np.float64`, mảng numpy, ROI, Graphic sang kiểu JSON; bỏ mảng dài
  (profile, histogram) để log gọn. Chuẩn bị cho Logging (Giai đoạn 5).

## 4. ROI: một giao diện chung + `Transform2D`

Mọi ROI giờ có: `bounding_box()`, `contains(x, y)` (điểm lẻ, nhận mảng), `mask(shape)` (= `contains` tại tâm
pixel; test kiểm hai hàm luôn khớp), `transformed(T)`, `to_dict()` / `ROI.from_dict()`.

**PolygonROI** (mới): đa giác lồi/lõm cho kiểm tra ngoại quan vùng hình dạng lạ (Blob, Histogram).
Điểm trong đa giác bằng thuật **bắn tia chẵn–lẻ**: bắn tia sang phải, đếm số cạnh cắt; lẻ = trong. Test so với
`cv2.pointPolygonTest` trên 500 điểm ngẫu nhiên. Diện tích bằng công thức dây giày (shoelace).

**Transform2D** `p' = s·R(θ)·p + t` (đồng dạng: dời + xoay + phóng đều):

- `apply`, `inverse`, ghép `A @ B` (làm B trước rồi A — như nhân ma trận), `rotation_about(cx, cy, θ)`, `matrix`
  (2×3, dùng thẳng với `cv2.warpAffine`).
- Phép ngược **không phải** `(−tx, −ty, −θ)`: `t_ngược = −R(−θ)·t / s`. Đây là bài tập 1.
- Vì sao chỉ đồng dạng mà không affine: đồng dạng biến chữ nhật → chữ nhật, tròn → tròn, nên Caliper/Finder vẫn
  chạy. Affine có xô nghiêng (shear) ⇒ chữ nhật thành hình bình hành, chỉ PolygonROI biểu diễn được.
- `RectROI.transformed(T)` luôn trả **RotatedRectROI** (thẳng trục xoay xong không còn thẳng trục). Tâm RectROI
  theo quy ước pixel là `x − 0.5 + w/2` (sửa `RectROI.center`: bản cũ lệch 0.5 px, chưa nơi nào dùng).

## 5. Lưu / mở Tool + ROI (`io/tool_file.py`, menu File của viewer)

```json
{
  "format": "vision_toolkit.tool", "version": 1,
  "tool": {"tool": "Caliper", "params": {"mode": "pair", "expected_width": 80.0, ...}},
  "roi": {"type": "RotatedRectROI", "cx": 160.0, "cy": 120.0, "width": 160.0, "height": 40.0, "angle_deg": -5.0},
  "image": "samples/images/bar_slanted.png"
}
```

JSON chứ không pickle: đọc/sửa tay được, `git diff` được, đổi tên file .py không làm hỏng file cũ, mở file của
người khác không chạy code lạ. Khi mở, **mọi tham số được kiểm tra lại** qua `Param.validate`, loại ROI qua
`check_roi` (file sửa tay sai thì báo ngay khi mở). File JSON hỏng: báo dòng/cột lỗi.

Ba file mẫu trong `vision_toolkit/jobs/`: `vidu_caliper_bar_slanted.json`, `vidu_circlefinder_circle_defect.json`,
`vidu_blob_parts.json` (test kiểm chúng vẫn đo đúng ground truth).

![Viewer sau khi mở file CircleFinder](images/viewer_load_tool.png)

## 6. Kiểm chứng trên ảnh thật: ROI đi theo vật

`scripts/validate_transform.py`: đo trên ảnh gốc (coins.png, camera.png) → dời ±15 px + xoay ±45° cả ảnh bằng
T đã biết (Lanczos, nhiễu σ 2) → đo lại với `roi.transformed(T)` → so với T(kết quả gốc). 24 phép T ngẫu nhiên.

| Phép đo | RMS vị trí | Max | Đại lượng phụ | ROI đứng yên (đối chứng): sai/hụt |
|---|---|---|---|---|
| CircleFinder (đồng xu) | 0.008 px | 0.014 px | bán kính rms 0.004 px | 12/24 |
| Blob mềm, PolygonROI (đồng xu) | 0.051 px | 0.095 px | diện tích rms 11.5 px² (~0.5 %) | 22/24 |
| LineFinder (cạnh tòa nhà) | 0.035 px | 0.043 px | góc rms 0.025° | 20/24 |
| Caliper (cạnh tòa nhà) | 0.033 px | 0.042 px | — | 21/24 |

Nhận xét thẳng: LineFinder/Caliper lệch đều ~0.035 px cùng một phía — là sai số của chính phép xoay ảnh
(nội suy Lanczos trên cạnh thật có răng cưa), không phải của ROI. Blob mềm nhạy hơn (diện tích đổi ~0.5 %)
vì nội suy làm mờ biên khác nhau theo góc. Đối chứng: không biến đổi ROI thì 12–22/24 lần đo sai > 1 px hoặc
hụt hẳn ⇒ đây chính là lý do cần Fixture.

![Sai số khi ROI đi theo vật](images/validate_transform_errors.png)

![Một trường hợp: dời (12, −8) + xoay 30°](images/validate_transform_example.png)

## 7. Đã thay đổi gì (cho người đọc code)

- **Mới**: `core/params.py` (Param), `core/transform.py` (Transform2D), `io/tool_file.py`, `PolygonROI`,
  `scripts/validate_transform.py`, `tests/test_tool_standard.py`, `tests/test_roi_transform.py`,
  3 file mẫu `vision_toolkit/jobs/vidu_*.json`, bài tập `exercises/buoi10/`.
- **Sửa**: `core/tool.py` (Tool: PARAMS, ROI_TYPES, set/get_params, to_dict/from_dict, registry, check_roi;
  ToolResult.to_dict; jsonable, encode/decode_image), `core/roi.py` (contains/transformed/to_dict/registry cho
  mọi ROI), 6 tool chuyển sang PARAMS (bỏ chuỗi `if raise` trong `__init__`), `gui/tool_registry.py` (bỏ Param
  lặp lại, ToolSpec đọc từ Tool), `gui/viewer.py` (menu Lưu/Mở Tool + ROI).
- **Không tương thích ngược**: tham số Tool chỉ truyền theo tên (`BlobTool(polarity="dark")`);
  `RectROI.center` trả tâm đúng quy ước pixel.
