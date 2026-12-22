# Buổi 12 — Gauge: biến số đo thành ĐẠT / KHÔNG ĐẠT

![Sơ đồ khái niệm buổi 12](images/gauge_concept.png)

## 1. Bài toán

Cuối buổi 11, ảnh có rãnh 27 px (đúng ra là 24) vẫn báo ĐẠT: Pipeline chỉ biết "đo được", chưa biết "đo được bao nhiêu là
đúng". Buổi này thêm **Gauge**: lấy kết quả của các bước trước, tính một kích thước, so với danh nghĩa ± dung sai.

Gauge khác mọi tool trước đó ở đầu vào: nó nhận **kết quả** (`ToolResult`), không nhận ảnh. VisionPro cũng tách như vậy
(các tool Distance, Angle nhận điểm / đường của tool khác). Nhờ đó một lỗ chỉ phải tìm một lần rồi dùng cho nhiều phép đo.

## 2. Bốn chế độ đo

| `mode` | Nguồn | Công thức |
|---|---|---|
| `value` | 1 bước + `field` (`"width"`, `"r"`, `"blobs.0.area"`) | lấy thẳng số đó |
| `distance` | 2 điểm | d = \|p2 − p1\| |
| `point_line` | 1 điểm + 1 đường | d = \|n · (p − q)\|, q là một điểm trên đường, n là pháp tuyến đơn vị |
| `angle` | 2 đường | (a2 − a1) + k·180°, chọn k để kết quả gần danh nghĩa nhất |

- **Điểm** = gốc `pose` của nguồn: tâm lỗ, trọng tâm blob, tâm mẫu, gốc Fixture.
- **Đường** = LineFinder hoặc trục x của Fixture. CircleFinder và Blob cũng có `pose` nhưng góc = 0 ở đó nghĩa là "không
  biết góc". Dùng nó làm đường sẽ ra một con số trông hợp lý mà vô nghĩa, nên Gauge từ chối.
- **Vì sao góc phải quấn quanh danh nghĩa**: đường thẳng không có đầu, LineFinder có thể báo cạnh đứng là 89.99° hoặc
  −89.99°. Trừ thẳng thì cùng một góc vuông lúc ra +90, lúc ra −90 (bài học góc nhảy ở buổi 5).
- **Vì sao không cần đổi về hệ ảnh train**: khoảng cách và góc giữa hai phần của cùng một vật không đổi khi vật dời và
  xoay. Tọa độ đơn lẻ (`cx`, `cy`) thì đổi, nên đừng gauge tọa độ, hãy đo khoảng cách tới một mốc trên vật.

Dung sai: `nominal − tol_minus ≤ đo ≤ nominal + tol_plus`. Hai phía có thể khác nhau; `None` = không giới hạn phía đó.
Cả hai phía `None` bị từ chối, vì khi đó số nào cũng ĐẠT.

```python
p.add_gauge("g_rong_ranh", GaugeTool(nominal=24, tol_minus=0.1, tol_plus=0.1), "be_rong_ranh", field="width")
p.add_gauge("g_lo_phai_canh", GaugeTool(mode="point_line", nominal=180, tol_minus=0.15, tol_plus=0.15),
            "lo_phai", "canh_tren")
```

## 3. Ba trạng thái, không phải hai

| Tình huống | `success` | `passed` | Viewer |
|---|---|---|---|
| đo được, trong dung sai | True | True | OK |
| đo được, ngoài dung sai | True | False | KHÔNG ĐẠT |
| nguồn lỗi hoặc bị bỏ qua | False | None | BỎ QUA |
| nguồn chạy nhưng không ra số (Caliper không thấy cặp cạnh) | False | None | LỖI |

Tách "không đạt" khỏi "không đo được" vì cách xử lý khác nhau: không đạt là hàng hỏng, không đo được thường là ánh sáng, gá
đặt hoặc camera. Điểm chung: cả hai không bao giờ cho Pipeline ĐẠT.

## 4. Job mẫu và ảnh lỗi

`vision_toolkit/jobs/buoi12_do_luong.json` = job buổi 11 + 7 phép đo. Danh nghĩa lấy từ kích thước tấm giả lập, dung sai
tự đặt cho ví dụ.

| Ảnh | Kết quả | Bước báo |
|---|---|---|
| `train`, 6 ảnh `lech_*` | ĐẠT | |
| `loi_ranh_27` | KHÔNG ĐẠT | `g_rong_ranh` 27.002 |
| `loi_lo_nho` (mới, r = 21.5) | KHÔNG ĐẠT | `g_r_phai` 21.427 |
| `loi_lo_khoan_lech` (mới, lệch 1 px) | KHÔNG ĐẠT | `g_lo_phai_canh` 180.979, `g_song_song` 0.227° |
| `loi_vet_ban` | KHÔNG ĐẠT | `vet_ban` (Blob, như buổi 11) |
| `loi_mat_dau_F` | LỖI | cả 7 Gauge BỎ QUA |

Ảnh `loi_lo_khoan_lech` đáng chú ý: lỗ lệch theo phương vuông góc với đường nối hai lỗ nên khoảng cách hai lỗ gần như không
đổi (240.008, vẫn ĐẠT). Chỉ phép đo lỗ–cạnh và độ song song bắt được. Một kích thước không thay được kích thước khác.

## 5. Phép đo có đủ tốt để so dung sai không?

`python scripts\validate_gauge.py` trả lời hai câu hỏi khác nhau.

![Độ lặp và độ tuyến tính](images/validate_gauge.png)

### 5.1 Độ lặp: 60 tư thế ngẫu nhiên của tấm tốt (60/60 ĐẠT)

| Phép đo | Dung sai | Lệch trung bình | σ | P/T = 6σ / khoảng dung sai |
|---|---|---|---|---|
| `g_rong_ranh` | ±0.10 px | +0.001 | 0.0093 | 28 % |
| `g_r_trai` / `g_r_phai` | ±0.20 px | −0.085 / −0.083 | 0.004 / 0.005 | 6 % / 7 % |
| `g_kc_2lo` | ±0.15 px | 0.000 | 0.0077 | 15 % |
| `g_lo_trai_canh` / `g_lo_phai_canh` | ±0.15 px | +0.002 / +0.010 | 0.017 / 0.017 | 35 % / 33 % |
| `g_song_song` | ±0.10° | +0.002 | 0.0068 | 21 % |

Theo thói quen chung của MSA (dưới 10 % là tốt, 10–30 % tạm được, trên 30 % là kém), chỉ bán kính ở mức tốt về độ lặp, và hai
phép đo lỗ–cạnh đang **quá 30 %**: dung sai ±0.15 px là chặt so với phép đo này. Đây cũng chưa phải GR&R đầy đủ: ảnh giả lập, chỉ
đổi tư thế và nhiễu, chưa có ánh sáng, tiêu cự, người vận hành.

Bán kính thì ngược lại: lặp rất tốt nhưng lệch đều −0.084 px, tức đã dùng 42 % dung sai trước khi có sai số nào của sản
phẩm (sai số hệ thống của CircleFinder thấy từ buổi 11).

### 5.2 Độ tuyến tính: rãnh thật 23.5 … 24.5 px

Đây là phát hiện chính của buổi này. Ở đúng 24.00 px, Caliper lệch gần 0. Nhưng khi rãnh rộng khác đi, sai số đổi theo:
+0.013 px ở 24.10, +0.036 px ở 24.50, −0.036 px ở 23.50. Hệ quả: **rãnh thật đúng 24.10 (vừa chạm giới hạn) chỉ được báo ĐẠT
4/40 lần**, trong khi một phép đo không lệch sẽ cho khoảng một nửa.

Nguyên nhân: đỉnh parabol 3 điểm có sai số theo **phần lẻ** của vị trí cạnh so với lưới lấy mẫu (tối đa khoảng 0.02 px mỗi
cạnh, đã ghi từ buổi 2). Bình thường phần lẻ ngẫu nhiên nên sai số tự trung hòa. Có Fixture thì ROI luôn nằm giữa rãnh, hai cạnh
luôn rơi vào cùng một phần lẻ đối xứng nhau, nên sai số hai cạnh **cộng lại và lặp y hệt ở mọi ảnh**. Lặp y hệt nghĩa là σ không
thấy được. Hai phép thử xác nhận (ảnh không nhiễu, 12 tư thế mỗi mức):

| Rãnh thật | ROI giữa rãnh | ROI dời 0.25 px | ROI giữa rãnh, parabol trên ln(gradient) |
|---|---|---|---|
| 24.00 | 0.000 | 0.000 | 0.000 |
| 24.10 | +0.017 | −0.002 | 0.000 |
| 24.25 | +0.032 | −0.005 | 0.000 |
| 24.50 | +0.035 | 0.000 | 0.000 |

Cột cuối gợi ý cách sửa: cạnh mờ kiểu Gauss có gradient hình chuông Gauss, và ln của Gauss **đúng là** một parabol, nên lấy ln trước
rồi mới fit thì không còn sai số mô hình. Chưa đưa vào Caliper trong buổi này: nó đổi kết quả của mọi tool dùng Caliper
(LineFinder, CircleFinder) và cần thử với nhiễu và ảnh thật trước. Sai số hiện tại vẫn trong mục tiêu 0.05 px đã chốt.
**Đã sửa ở buổi 14**: [buoi14_fit_dinh_gauss.md](buoi14_fit_dinh_gauss.md). Số trong mục 5 này là số đo trước khi sửa.

Bài học: **độ lặp tốt không có nghĩa là đo đúng**. Kiểm phép đo phải thử ở nhiều kích thước (độ tuyến tính), nhất là sát giới hạn.

## 6. Lựa chọn và đánh đổi

| Vấn đề | Cách khác | Đã chọn | Vì sao / cái giá |
|---|---|---|---|
| Dung sai nằm ở đâu | thêm min/max vào từng tool đo | bước Gauge riêng | đo được giữa hai tool, một chỗ sửa dung sai; đổi lại Pipeline dài hơn |
| Nối dữ liệu | công thức tự do, vd. `"lo_phai.cx - lo_trai.cx"` | 4 chế độ cố định + tên kết quả | kiểm tra được lúc dựng, không phải chạy biểu thức trong file JSON; đổi lại phép đo lạ phải thêm mode |
| Sát giới hạn | thu hẹp vùng ĐẠT theo sai số đo (guard band, ISO 14253-1) | so thẳng với giới hạn | đơn giản, đúng con số trên bản vẽ; đổi lại hàng sát giới hạn là may rủi. Muốn guard band thì nhập dung sai hẹp hơn |
| Đơn vị | mm | px | chưa có Calibration |

## 7. Lỗi có sẵn đã sửa trong buổi này

1. **Lưu Pipeline ghi nhầm ảnh train**: viewer ghi ảnh *đang mở* vào file job thay vì ảnh train. Lưu lúc đang xem ảnh lỗi thì lần
   sau mở job sẽ mở nhầm ảnh đó. Giờ ghi đúng ảnh train, đường dẫn tương đối nếu ảnh nằm trong thư mục dự án.
2. **`load_pipeline` / `load_tool` báo "Không biết Tool"** nếu script chưa tự `import vision_toolkit.tools`: các tool chỉ tự đăng ký
   khi module của chúng được nạp. Viewer không gặp vì nó nạp sẵn. Giờ hai hàm này tự nạp.

## 8. Hướng dẫn review trên viewer

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git fetch origin                                 # tải commit mới từ GitHub, chưa đổi file nào
git switch claude/project-thread-phsrpt          # sang nhánh buổi 12 (sau khi merge: git switch main; git pull)
python -m pytest -q                              # mong đợi 355 passed, khoảng 1–2 phút
python -m vision_toolkit.gui.viewer vision_toolkit\jobs\buoi12_do_luong.json
```

1. Viewer mở `train.png`, 15 bước, **ĐẠT**. Các dòng `g_*` hiện `số đo [giới hạn dưới … giới hạn trên]`.
2. Bấm **PgDown** qua 12 ảnh, so với bảng ở mục 4. Đường kích thước xanh = ĐẠT, đỏ = KHÔNG ĐẠT, số ghi ở giữa đường.
3. Ở `loi_lo_khoan_lech`, bấm dòng `g_lo_phai_canh`: khung Kết quả hiện sai lệch và "đã dùng dung sai" 653 %.
4. **Bấm đúp** `g_rong_ranh` ở ảnh `loi_ranh_27` (hoặc nút **Dung sai…**), sửa Dung sai + thành 3.1, OK: chạy lại ngay và
   ĐẠT. Kéo xuống hết cỡ thì ô hiện "Không giới hạn trên".
5. Pipeline ▸ Lưu Pipeline… sang **tên khác** để giữ job mẫu nguyên vẹn, rồi mở lại: dung sai mới còn đó.
6. Các tool cũ dùng như bảng ở `docs/buoi11_pipeline_fixture.md` mục 7B.

## 9. Đã thay đổi gì

- **Mới**: `tools/gauge.py` (`GaugeTool`, `value_from_result`, `point_from_result`, `line_from_result`, `point_line_foot`,
  `line_angle_near`), `core/tool.py: ResultTool` (tool nhận kết quả), `core/pipeline.py: GaugeStep, Pipeline.add_gauge`,
  `scripts/validate_gauge.py`, `tests/test_gauge.py` (34 test), `jobs/buoi12_do_luong.json`, 2 ảnh `loi_lo_*`.
- **Sửa**: file Pipeline có Gauge ghi `version` 2 (không có thì vẫn 1, file cũ mở bình thường); viewer (dòng Gauge, hộp thoại dung
  sai, lưu đúng ảnh train); `gui/tool_registry.py` (`GAUGE`, `PIPELINE_SPECS`); `io/tool_file.py`, `io/pipeline_file.py`;
  `make_plate` (`hole_shift`, `hole_r`), `plate_gauge_pipeline`; `generate_plate.py`; `tests/test_viewer.py` (+2 test).
- **Xóa**: không.
