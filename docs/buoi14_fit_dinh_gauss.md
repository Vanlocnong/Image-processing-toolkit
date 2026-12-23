# Buổi 14 — Sửa độ lệch của Caliper: fit đỉnh trên ln(gradient)

![Hai cách fit đỉnh gradient](images/subpixel_concept.png)

## 1. Bài toán

Buổi 12 phát hiện: rãnh rộng thật 24.10 px bị đo dư khoảng 0.013–0.017 px, nên hàng nằm đúng giới hạn chỉ ĐẠT 4/40 lần (đáng ra khoảng một
nửa). Đo lặp lại vẫn ra cùng độ lệch, nên nhìn độ lặp không thấy được.

## 2. Vì sao lệch, và vì sao lấy ln thì hết

Caliper tìm chỗ gradient lớn nhất. Đỉnh thật nằm **giữa** hai pixel, nên phải đoán từ 3 mẫu quanh đỉnh. Cách cũ cho parabol đi qua 3
mẫu đó. Nhưng ống kính làm mờ cạnh gần giống Gauss, nên gradient của cạnh là một **hình chuông**, không phải parabol:

    g(x) = A · exp(−(x − c)² / 2s²)          c = vị trí cạnh, s = độ rộng của cạnh mờ
    ln g(x) = ln A − (x − c)² / 2s²           ← đúng là một parabol, đỉnh ở c, với mọi A và s

Fit parabol thẳng lên hình chuông thì đỉnh bị kéo về phía pixel gần nhất, mức kéo tùy **phần lẻ** của vị trí cạnh (ô 4 của hình). Lấy ln
trước thì mô hình khớp dạng thật nên không còn bị kéo.

Vì sao phần lẻ gây hại nhiều khi đo rãnh: Fixture luôn đặt ROI giữa rãnh, nên hai cạnh rơi vào hai phần lẻ đối xứng và sai số của chúng
cộng lại, giống hệt nhau ở mọi ảnh.

## 3. Thay đổi trong code

- Tham số mới `subpixel` (viewer: **Fit đỉnh**) ở Caliper, LineFinder, CircleFinder: `"gauss"` (mặc định mới) hoặc `"parabola"` (cách cũ).
- Hàng xóm của đỉnh bằng 0 hoặc trái dấu thì không lấy ln được: tự quay về parabol. Kết quả luôn nằm trong ±0.5 px quanh mẫu lớn nhất.
- **Job đã lưu không tự đổi số.** File cũ không có `subpixel` được mở với `"parabola"`, đo ra đúng số như trước
  (`Tool.OLD_FILE_PARAMS`). Muốn dùng cách mới: chọn `gauss` rồi lưu lại. Với Pipeline có Fixture lấy từ lỗ hoặc cạnh thì bấm **Train lại**
  trên ảnh train, vì tư thế train cũng được đo bằng các tool này. Job mẫu trong repo đã tạo lại với `gauss`.

## 4. Kết quả

Chạy lại: `python scripts/validate_subpixel.py` (dưới 1 phút). Mọi phép thử chạy cả hai cách trên cùng dữ liệu.

![So hai cách theo độ nét, nhiễu, bề rộng rãnh](images/validate_subpixel.png)

### 4.1 Rãnh và lỗ của tấm chi tiết

| | parabola | gauss |
|---|---|---|
| Rãnh 23.50 … 24.50 px: lệch lớn nhất | 0.038 px | 0.002 px |
| Rãnh thật 24.10 (đúng giới hạn) báo ĐẠT | 4/40 | 23/40 |
| Rãnh thật 23.90 (đúng giới hạn) báo ĐẠT | 2/40 | 24/40 |
| Tâm lỗ, RMS | 0.0059 px | 0.0052 px |
| Bán kính lỗ 22 px, lệch | −0.084 px | −0.073 px |

Cả job, 60 tư thế (`validate_gauge.py`): P/T của khoảng cách lỗ–cạnh từ 33–35 % xuống 26–29 %. Góc của Fixture 2 lỗ (`validate_fixture.py`):
RMS từ 0.0074° xuống 0.0040°.

### 4.2 Độ nét của cạnh: chỗ gauss thua

|sai số| lớn nhất theo phần lẻ, không nhiễu, lọc σ = 1. MTF50 gồm cả khẩu độ pixel:

| σ mờ của ống kính | MTF50 (chu kỳ/pixel) | parabola | gauss |
|---|---|---|---|
| 0 (không mờ) | 0.60 | **0.000** | 0.032 |
| 0.3 | 0.44 | **0.013** | 0.019 |
| 0.4 | 0.38 | 0.020 | **0.010** |
| 0.5 | 0.32 | 0.023 | **0.005** |
| 0.7 | 0.25 | 0.024 | **0.001** |
| 1.0 | 0.18 | 0.019 | **0.000** |

Cạnh không mờ thì pixel cắt nó thành hình thang, gradient không còn là hình chuông, và parabol lại đúng tuyệt đối. Điểm đổi ngôi ở khoảng
σ = 0.35 px, MTF50 ≈ 0.40. Ở trường hợp xấu nhất gauss vẫn dưới mục tiêu 0.05 px **nếu bật lọc σ = 1**; tắt lọc thì tới 0.079 px.
Quy tắc: ảnh nét tới mức cạnh chỉ rộng khoảng 1 pixel thì thử `parabola`, hoặc giữ lọc σ ≥ 1.

### 4.3 Cạnh không giống Gauss, và nhiễu

| Cạnh (lọc σ = 1, không nhiễu) | parabola | gauss |
|---|---|---|
| Nhòe chuyển động 3 px | 0.016 | 0.002 |
| Mất nét, đĩa bán kính 2 px | 0.014 | 0.002 |
| Vệt sáng một phía | 0.023 | 0.010 |
| Bị làm nét (sharpen) | 0.027 | 0.004 |

Lo ngại ban đầu là ln khuếch đại nhiễu. Đo thì không thấy gauss kém hơn ở mức nhiễu nào từ 0.1 đến 10 mức xám trên profile: nhiễu nhỏ thì tốt
hơn rõ (0.004 so với 0.017 px), nhiễu lớn thì hai cách ngang nhau (0.130 so với 0.131 px) vì lúc đó nhiễu quyết định, không phải cách fit.

### 4.4 Ảnh thật công khai

Lấy mọi cửa sổ có đúng một cạnh mạnh trên `camera.png` và `coins.png`, dịch ảnh một lượng biết trước, đo độ lệch chuẩn của sai số:

| | số cạnh | parabola (trung vị) | gauss (trung vị) | gauss tốt hơn ở |
|---|---|---|---|---|
| Độ nét gốc | 623 | 0.022 px | 0.013 px | 87 % số cạnh |
| Ép nét 2 lần (gộp 2×2 pixel) | 468 | 0.020 px | 0.016 px | 58 % |
| Ép nét 3 lần | 195 | 0.021 px | 0.019 px | 58 % |
| Ép nét 4 lần | 71 | 0.021 px | 0.016 px | 55 % |

Lợi ích trên ảnh thật **nhỏ hơn** ảnh giả lập, và 10 % cạnh khó nhất gần như không đổi (0.040 so với 0.042 px): ở đó sai số đến từ nền và
vật bên cạnh, không phải từ cách fit.

**Hai dòng xấu đi trong bảng của buổi 7** (`validate_public.py`), ghi ra để không giấu:

- *Cạnh tòa nhà* (Caliper, LineFinder): RMS từ 0.038 lên 0.044–0.068 px, tùy bộ dịch ngẫu nhiên. Cạnh này có một đường tối rộng đúng 1 pixel
  (212 → 141 → 228), không phải bậc thang, và phép thử lấy **một** ảnh gốc làm mốc nên sai số của mốc cộng vào mọi lần đo. Khi trừ mốc đi,
  hai cách bằng nhau (0.036 px). Tăng lọc lên σ = 2 thì cả hai xuống dưới 0.016 px.
- *CircleFinder với inlier_tol 0.5*: RMS từ 0.041 lên 0.053 px, đổi lại độ lặp tốt hơn (σ 0.055 xuống 0.018). Đây là việc RANSAC lúc nhận lúc
  loại một điểm, đã biết từ buổi 7; với inlier_tol 1.0 thì gauss tốt hơn (0.012 so với 0.016).

## 5. Vì sao lỗ vẫn đo nhỏ hơn thật

Còn −0.073 px ở r = 22. Buổi này tìm ra nguyên nhân (**chưa sửa**), dự đoán bằng công thức khớp số đo ở cả ba cỡ lỗ:

| r (px) | bề dày caliper | đo được | dự đoán | do cung cong | do độ mờ |
|---|---|---|---|---|---|
| 15 | 5 | −0.108 | −0.106 | −0.067 | −0.039 |
| 22 | 5 | −0.074 | −0.072 | −0.046 | −0.027 |
| 22 | 1 | −0.028 | −0.027 | 0 | −0.027 |
| 40 | 5 | −0.041 | −0.040 | −0.025 | −0.015 |

1. **Cung cong**: mỗi caliper lấy trung bình 5 hàng song song. Hàng cách tia t px gặp cung tròn ở r − t²/2r, tức lùi vào trong, nên trung bình
   lệch −mean(t²)/2r.
2. **Độ mờ**: làm mờ một cạnh cong kéo chỗ dốc nhất về phía tâm, khoảng −σ²/2r.

> **Đã sửa ở buổi 16**, cả hai phần: xem [buoi16_bu_ban_kinh.md](buoi16_bu_ban_kinh.md).

Sửa phần 1 dễ và chắc: biết r thì cộng bù được, hoặc giảm bề dày caliper (đổi lại nhiễu hơn). Phần 2 cần biết độ mờ của ống kính, nên hợp với
bước Calibration hơn. Đề xuất làm phần 1 ở một buổi sau, tách riêng để thấy rõ tác dụng của từng thay đổi.

## 6. Lựa chọn và đánh đổi

| Vấn đề | Cách khác | Đã chọn | Vì sao / cái giá |
|---|---|---|---|
| Cách tìm đỉnh | trọng tâm của gradient; fit cả cạnh bằng hàm erf | ln rồi parabol 3 điểm | rẻ, không cần chọn cửa sổ, đúng với cạnh mờ quang học. Fit erf dùng nhiều mẫu hơn nên chịu nhiễu tốt hơn, nhưng chậm và có thể không hội tụ |
| Cạnh cực nét | tự chuyển cách fit theo độ rộng đỉnh | người dùng chọn | tự chuyển gây bước nhảy số đo khi độ nét ở sát ngưỡng: kém ổn định |
| File job cũ | theo mặc định mới | giữ parabola | số đo của job đang dùng không tự đổi khi cập nhật phần mềm; đổi lại phải chủ động chuyển |

## 7. Hướng dẫn review trên viewer

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git fetch origin                                 # tải commit mới từ GitHub, chưa đổi file nào
git switch claude/project-thread-e0epzq          # sang nhánh buổi 14 (sau khi merge: git switch main; git pull)
python -m pytest -q                              # mong đợi 395 passed, khoảng 1–2 phút
python scripts\validate_subpixel.py              # in các bảng ở mục 4 và 5
python -m vision_toolkit.gui.viewer              # mở viewer
```

1. **Mở Tool + ROI** (Ctrl+Shift+O), chọn `vidu_caliper_bar_slanted.json`. Thanh rộng thật **80.300** px. Viewer hiện 80.307.
2. Đổi **Fit đỉnh** sang `parabola`: số thành 80.341. Đổi lại `gauss`.
3. **Pipeline ▸ Mở**, chọn `buoi12_do_luong.json`, bấm PgDown qua 12 ảnh: kết luận ĐẠT / KHÔNG ĐẠT phải giống buổi 12, `g_rong_ranh` quanh 24.00.
4. Mở một job **bạn tự lưu trước buổi này**: ô Fit đỉnh phải là `parabola`, số đo như cũ.
