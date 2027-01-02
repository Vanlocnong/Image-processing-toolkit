# Buổi 26: đổi ảnh Bayer, RAW ↔ ảnh xám

![Ảnh Bayer là gì và các bước đổi](images/convert_concept.png)

## 1. Bài toán

Cảm biến màu không chụp ra ảnh màu. Trên mỗi pixel có một miếng lọc, nên mỗi pixel chỉ đo **một** trong ba màu. Ảnh đó gọi là ảnh Bayer, và file RAW thường chứa đúng
ảnh này. Nó cũng là một mảng 2D một kênh, nên mở bằng tool nào cũng được, và đó chính là chỗ nguy hiểm: tool cạnh, Blob, MTF sẽ đo cả cái bàn cờ của miếng lọc.

Thử với job đo lường buổi 12 trên 5 ảnh Bayer giả lập, trong đó 3 ảnh tốt:

| | ĐẠT | KHÔNG ĐẠT | LỖI |
|---|---|---|---|
| Chạy thẳng trên ảnh Bayer | 0 | 4 | 1 |
| Có bước ImageConvert ở đầu job | **3** | 1 (đúng là hàng lỗi) | 1 (mất dấu định vị, đúng) |

Tool **ImageConvert** làm được:

| Từ | Sang | Dùng ở đâu |
|---|---|---|
| ảnh Bayer RGGB, BGGR, GBRG, GRBG | ảnh xám 8 hoặc 16 bit | cửa sổ File ▸ Chuyển đổi ảnh, hoặc bước đầu của job |
| file `.raw` + `.json` | ảnh xám | mở thẳng như mọi ảnh, kể cả khi chạy cả thư mục |
| ảnh xám | ảnh Bayer kiểu bất kỳ | cửa sổ hoặc bước trong job |
| ảnh xám | file `.raw` + `.json` | cửa sổ |

**Chiều ngược không lấy lại được màu.** Ảnh xám chỉ giữ một số ở mỗi pixel. Một tấm đỏ sẫm và một tấm xám có thể ra cùng số đó, nên không có cách nào biết ngày trước
nó màu gì. Ảnh Bayer tạo ra đúng định dạng, nhưng là của một vật không màu. Nó dùng để thử phần mềm đọc RAW, không dùng để phục hồi màu.

## 2. Ý tưởng chính

**Tên kiểu Bayer** là màu của 2 × 2 pixel ở góc trên trái, đọc từ trái qua phải, từ trên xuống dưới. Cắt ảnh lệch một cột thì RGGB thành GRBG.

**Thứ tự các bước** không đổi chỗ được:

1. **Trừ mức đen.** Pixel không có ánh sáng vẫn cho một số dương, ví dụ 64 ở 10 bit.
2. **Nhân cân bằng trắng.** Cùng một tấm xám, pixel đỏ và lam cho số nhỏ hơn pixel lục. Nhân cho bằng nhau. Nhân trước khi trừ mức đen thì mức đen cũng bị nhân, sai vùng tối.
3. **Nội suy (demosaic).** Điền hai màu còn thiếu ở mỗi pixel từ các pixel bên cạnh.
4. **Cộng thành độ sáng:** 0.299 đỏ + 0.587 lục + 0.114 lam, hệ số của chuẩn BT.601, cũng là hệ số OpenCV dùng.
5. Đổi về 8 hoặc 16 bit.

**Trong job**, tool nằm *dưới* bước ImageConvert nhận ảnh đã đổi, tool nằm *trên* nhận ảnh gốc. Đổi lỗi thì mọi bước dưới BỎ QUA. Khi thêm hoặc sửa bước này,
Fixture bên dưới được train lại, vì vị trí chuẩn phải đo trên cùng một loại ảnh.

## 3. File cấu hình .json (định dạng tự đặt)

File RAW chỉ là một dãy byte, không ghi rộng, cao hay số bit. Bạn đã đồng ý dùng định dạng giả định, và đây là nó:

```json
{
  "width": 640, "height": 480, "bits": 10, "pattern": "RGGB",
  "packing": "unpacked", "align": "low", "endian": "little",
  "offset": 0, "tail": 0, "stride": 0, "black_level": 64, "gain_r": 1.6, "gain_b": 1.4
}
```

| Trường | Bắt buộc | Nghĩa |
|---|---|---|
| `width`, `height` | có | cỡ ảnh, tính bằng pixel |
| `bits` | có | số bit thật, 8 tới 16 |
| `pattern` | có | `RGGB`, `BGGR`, `GBRG`, `GRBG`, hoặc `MONO` cho cảm biến đen trắng |
| `packing` | | `unpacked`: 8 bit dùng 1 byte, trên 8 bit dùng 2 byte. `mipi`: nén, 10 bit để 4 pixel trong 5 byte |
| `align` | | `low`: 10 bit nằm ở bit thấp, 0..1023. `high`: nằm ở bit cao |
| `endian` | | thứ tự byte, `little` hoặc `big` |
| `offset`, `tail`, `stride` | | số byte đầu file và cuối file phải bỏ qua; số byte mỗi hàng, 0 = vừa khít |
| `shift` | | cách nói khác của `align: high`: dữ liệu bị đẩy lên mấy bit. Bỏ các bit đó trước, rồi mới trừ mức đen |
| `container` | | `uint8` hoặc `uint16`, chỉ để kiểm tra chéo với `bits` |
| `black_level`, `gain_r`, `gain_b` | | mức đen và cân bằng trắng |
| `method`, `gray_bits` | | cách nội suy và số bit ảnh xám |

- File cấu hình của `anh.raw` được tìm theo thứ tự `anh.json`, `anh.raw.json`, rồi `raw_config.json` dùng chung cho cả thư mục.
- Một số tên khác cũng được hiểu, ví dụ `bit_depth`, `bayer_pattern`.
- File chép tay thiếu ngoặc kép hay dấu phẩy vẫn đọc được nếu mỗi dòng một mục. Dòng nào không hiểu thì LỖI.
- **Số byte tính ra phải khớp đúng cỡ file**, lệch một byte cũng LỖI. Đọc sai bề rộng vẫn ra “một ảnh”, chỉ là ảnh rác, nên không đoán.
- Khi ghi RAW, chương trình không đè lên một file `.json` không phải là cấu hình RAW.

### Dùng tên trường riêng của bạn

Phần mềm khác thường đặt tên trường theo ý họ. Khai các tên đó trong **một file trên máy bạn**, không phải sửa code:

`%LOCALAPPDATA%\VisionToolkit\raw_ten_truong.json`

File này nằm ngoài thư mục dự án nên không bao giờ lên GitHub. Ví dụ với tên bịa:

```json
{
  "nhom": "khung_anh",
  "ten": {
    "so_cot": "width", "so_hang": "height", "kieu": "pattern", "bit_chua": "bits", "dich_bit": "shift", "thu_tu": "endian",
    "la_raw": {"phai_la": 1},
    "ghi_chu": {"bo_qua": ""}
  },
  "gia_tri": {"endian": {"nho_truoc": "little", "lon_truoc": "big"}}
}
```

- Bên trái là tên của bạn, bên phải là trường trong bảng trên.
- `phai_la`: giá trị khác thì LỖI. Dùng cho những việc chương trình chưa làm, ví dụ xoay hay cắt ảnh, để không đọc sai mà không ai biết.
- `bo_qua`: không ảnh hưởng tới cách đọc; khi ghi file thì ghi giá trị này.
- Có file này thì **Lưu thành RAW + .json** cũng ghi theo tên, thứ tự và nhóm của bạn.

## 4. Chọn cách nội suy: đánh đổi

| Cách | Làm thế nào | Được | Mất |
|---|---|---|---|
| **theo cạnh** (mặc định) | so chênh lệch ngang và dọc, chỉ lấy trung bình theo hướng ít thay đổi | giữ độ nét | chậm hơn; nhiễu mạnh có thể tạo vân nhỏ |
| trung bình | trung bình 4 pixel bên cạnh | đơn giản, nhanh | làm mờ cạnh |
| chỉ kênh lục | bỏ đỏ và lam | không cần cân bằng trắng | vẫn mờ; không thấy vật chỉ khác ở đỏ, lam |
| không nội suy | chỉ nhân cân bằng trắng | giữ nguyên từng pixel | **chỉ đúng với vật không màu**, vật có màu thì còn bàn cờ |

Đo trên ảnh giả lập, nơi biết trước đáp án:

| Cách | Bề rộng lệch tối đa | Khoảng cách lệch tối đa | MTF50 lệch (cạnh nét / vừa / mờ) |
|---|---|---|---|
| **theo cạnh** | 0.028 px | 0.031 px | **+0.1 / +0.6 / +0.2 %** |
| trung bình | 0.025 px | 0.032 px | −30 / −21 / −13 % |
| chỉ kênh lục | 0.021 px | 0.021 px | −23 / −16 / −10 % |
| không nội suy | 0.022 px | 0.042 px | −1.1 / +0.3 / +0.1 % |

**Vì sao đo kích thước thì cách nào cũng được, còn MTF thì không?** Lấy trung bình làm mờ đều hai bên cạnh, nên vị trí giữa cạnh không dời. Nhưng MTF đo chính độ mờ đó.
Với cách “trung bình”, MTF50 thấp đi tới 30 % vì phần mềm, không phải vì ống kính. Đo MTF thì dùng *theo cạnh*, hoặc *không nội suy* khi chart đen trắng đã cân bằng trắng đúng.

Cạnh “nét / vừa / mờ” là σ = 0.5 / 0.7 / 1.0 px. Chạy lại: `python scripts\validate_bayer.py`.

## 5. Kiểm chứng

- Chuột và phím giả lập trên viewer: **23/23** kiểm tra đúng.
- Bốn kiểu Bayer của cùng một cảnh ra cùng một ảnh xám: trung bình từng ô 16 × 16 lệch nhiều nhất 0.65 mức trên thang 255, do mỗi ảnh có nhiễu riêng.
- Ảnh xám → RAW 10 bit nén MIPI → ảnh xám: lệch trung bình dưới 1.5 mức.
- Khi chụp bản đồ UI, tôi thấy và đã sửa một lỗi: mở cửa sổ sửa bước có tham số khác mặc định thì in ra `AttributeError`. Đã có test riêng cho lỗi này.

![Cùng ảnh Bayer, trước khi có bước đổi](images/buoi26/d1_chua_doi.png)

![Sau khi thêm bước ImageConvert](images/buoi26/d2_da_doi.png)

## 6. Giới hạn cần biết

1. **Nhầm RGGB với BGGR (hoặc GBRG với GRBG) thì chương trình không phát hiện được.** Pixel lục vẫn nằm đúng chỗ, chỉ đỏ và lam đổi vai. Nhầm giữa hai nhóm thì có cảnh báo
   (kênh lục lệch 36 % trên ảnh mẫu).
2. Mới thử trên ảnh giả lập ít nhiễu. Chưa thử RAW của cảm biến thật: điểm chết, tối góc và nhiễu mạnh chưa được xử lý hay đo.
3. Số 16 bit kèm `shift` 6 được hiểu là 10 bit thật nằm ở phía trên, và mức đen tính trên thang 10 bit đó. Nếu 6 bit thấp lại có dữ liệu thì cửa sổ chuyển đổi cảnh báo.
   Chưa làm xoay, lật, cắt ảnh và YUV.
4. Chưa đọc kiểu nén 10 / 12 bit liền bit không theo MIPI, và chưa xuất ảnh màu.
5. File `.raw` mở trong viewer đã được đổi sang xám sẵn, nên dùng với job ảnh xám thường. Đưa nó vào job có bước Bayer → xám thì báo LỖI, vì sẽ bị đổi hai lần.

## 7. Thay đổi trong code

Test: **1084 passed** trên Linux, trong đó 115 test mới.

| | File | Nội dung |
|---|---|---|
| Thêm | `tools/image_convert.py` | `ImageConvertTool`, `demosaic`, `bayer_to_gray`, `gray_to_bayer` |
| Thêm | `io/raw_file.py` | `RawConfig`, `find_config`, `load_config`, `load_raw`, `save_raw`, `pack`, `unpack`, `save_gray_as_raw` |
| Thêm | `io/raw_names.py` | `load_names`, `names_file`, `parse`: bảng tên trường riêng trên máy, đọc file chép tay |
| Thêm | `gui/convert_dialog.py` | `ConvertDialog`, `Preview`: cửa sổ xem trước và lưu |
| Thêm | `gui/param_form.py` | `ParamForm`, tách khỏi `viewer.py` để hai cửa sổ dùng chung |
| Thêm | `samples/generate_bayer.py`, `samples/bayer/`, `jobs/buoi26_anh_bayer.json` | ảnh giả lập và job mẫu |
| Thêm | `tests/test_image_convert.py`, `tests/test_convert_viewer.py`, `tests/conftest.py` | 99 và 13 test; bảng tên riêng trên máy không ảnh hưởng tới test |
| Thêm | `scripts/validate_bayer.py`, `capture_buoi26.py`, `ui_map_buoi26.py`, `fig_convert_concept.py` | đo sai số, chuột giả lập, bản đồ UI, sơ đồ |
| Sửa | `core/tool.py`, `core/pipeline.py` | một bước có thể cho ra ảnh mới, các bước dưới dùng ảnh đó. Job có bước này ghi `version` 8, job cũ mở như trước |
| Sửa | `core/terminals.py`, `core/job_edit.py` | dây ảnh đi từ bước đổi ảnh gần nhất; train lại Fixture khi cách đổi ảnh thay đổi |
| Sửa | `core/batch.py`, `io/image_source.py`, `io/result_logger.py` | chạy cả thư mục với `.raw`; ảnh kết quả vẽ trên ảnh đã đổi |
| Sửa | `gui/viewer.py`, `gui/job_tree.py`, `gui/image_view.py`, `gui/tool_registry.py` | menu, phím Ctrl+I, khung ảnh hiện ảnh đã đổi |
| Sửa | `gui/self_test.py`, `dong_goi/vision_viewer.spec` | bản .exe có ảnh mẫu mới và tự kiểm tra |
| Chuyển | `ParamForm` từ `gui/viewer.py` | sang `gui/param_form.py` |

Các thuật toán đo cũ không đổi.

## 8. Hướng dẫn review trên viewer

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git switch main                                  # về nhánh chính
git pull                                         # tải bản mới nhất
python -m pytest -q                              # chạy test, mong đợi 1084 passed, vài phút
python -m vision_toolkit.gui.viewer              # mở viewer
```

**A. Ảnh Bayer → ảnh xám**

1. File ▸ Ảnh mẫu ▸ Ảnh Bayer và RAW ▸ `train.png`. Cuộn chuột phóng to: thấy bàn cờ.
2. Ctrl+I. Gõ *Hệ số kênh đỏ* 1.6, *Hệ số kênh lam* 1.4: ô phóng to bên phải phẳng.
3. Đổi *Kiểu Bayer* sang GRBG: có cảnh báo, ảnh bên phải nổi vân. Đổi lại RGGB.
4. Bấm **Mở kết quả trong viewer** để đo ngay, hoặc **Lưu thành ảnh…**

![Chọn sai kiểu Bayer](images/buoi26/a3_sai_kieu.png)

**B. File RAW**

1. Mở `samples\bayer\raw\train.raw`: viewer hiện ảnh xám, thanh dưới ghi cấu hình đã dùng. Ctrl+I: tham số đã điền sẵn.
2. Chép `train.raw` sang một thư mục trống rồi mở trong cửa sổ đó: báo thiếu `.json` và nói tên file cần có. Bấm **Chọn file .json…**, chọn `train.json` cũ.

![RAW thiếu file cấu hình](images/buoi26/c2_thieu_json.png)

**C. Ảnh xám → RAW**

1. Mở `samples\plate\train.png`, Ctrl+I, *Chiều đổi* = xám → Bayer, *Kiểu Bayer* = GBRG, 10 bit, mức đen 64, *Cách ghi* = nén MIPI.
2. Bấm **Lưu thành RAW + .json…**, rồi mở lại file `.raw` đó: ảnh như cũ.

**D. Trong job**

1. Ctrl+Shift+P, mở `buoi26_anh_bayer.json`, rồi mở `samples\bayer\train.png`: ĐẠT. Mở `loi_ranh_27.png`: KHÔNG ĐẠT, rãnh rộng 27 px.
2. Bấm đúp bước `doi_anh`, đổi *Cách nội suy*, OK: job chạy lại. Ctrl+Z để lấy lại.
3. Bấm **Cả thư mục…**, chọn `samples\bayer`, Chạy: 3 ĐẠT, 1 KHÔNG ĐẠT, 1 LỖI.
4. Mở `buoi12_do_luong.json` rồi mở `samples\bayer\raw\train.raw`: ĐẠT, không cần thêm bước nào.

Muốn máy tự làm lại các bước trên và chụp ảnh: `python scripts\capture_buoi26.py`.

## 9. Bản đồ UI mới của buổi 26

Mọi thứ mới trên giao diện đều có số khoanh trên ảnh, và cùng số đó trong bảng bên dưới. Ảnh chụp từ viewer thật trên Linux, nên viền nút và phông chữ trên Windows
hơi khác. Chụp lại: `python scripts\ui_map_buoi26.py`.

### Menu File

Mở ra: bấm File.

![Menu File](images/buoi26/ui/01_menu_file.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 1 | Chuyển đổi ảnh Bayer / RAW… | Mở cửa sổ chuyển đổi bên dưới, với ảnh đang mở làm nguồn. Phím tắt Ctrl+I. |

### Menu con ảnh mẫu

Mở ra: File ▸ ảnh mẫu.

![Menu con ảnh mẫu](images/buoi26/ui/02_menu_anh_mau.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 2 | Ảnh Bayer và RAW (buổi 26) | 5 ảnh Bayer RGGB, 4 kiểu Bayer của cùng một cảnh, 2 file RAW. Tất cả là ảnh giả lập. |

### Menu Thêm bước

Mở ra: bấm nút Thêm bước trên cây tool.

![Menu Thêm bước](images/buoi26/ui/03_menu_them_buoc.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 3 | ImageConvert: ảnh Bayer → ảnh xám… | Thêm bước đổi ảnh vào **đầu** job. Mọi tool bên dưới nhận ảnh xám. |
| 4 | ImageConvert: ảnh xám → ảnh Bayer… | Chiều ngược lại. |

### Cửa sổ Chuyển đổi ảnh: RAW → xám

Mở ra: mở `samples\bayer\raw\train.raw` rồi bấm Ctrl+I.

![Cửa sổ Chuyển đổi ảnh: RAW → xám](images/buoi26/ui/04_cua_so_raw.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 5 | Chiều đổi | Bayer → xám hoặc xám → Bayer. |
| 6 | Kiểu Bayer | RGGB, BGGR, GBRG, GRBG: màu của 2 × 2 pixel ở góc trên trái. |
| 7 | Cách nội suy | 4 cách, so sánh ở mục 4. Mặc định là theo cạnh. |
| 8 | Số bit của ảnh Bayer | RAW thì lấy từ `.json`. “Theo kiểu ảnh” = 8 hoặc 16 tùy file ảnh. |
| 9 | Mức đen | Giá trị của pixel khi không có ánh sáng. Được trừ đi trước tiên. |
| 10 | Hệ số kênh đỏ | Cân bằng trắng. Chỉnh cho bàn cờ trên vật màu xám biến mất. |
| 11 | Hệ số kênh lam | Như trên, cho kênh lam. |
| 12 | Số bit của ảnh xám | 8 hoặc 16. |
| 13 | Dòng kết quả | Trung bình từng kênh, phần trăm pixel bão hòa, và cảnh báo nếu có. |
| 14 | Cả ảnh, trước và sau | Bấm vào đâu thì ô bên dưới phóng to chỗ đó. |
| 15 | Ô phóng to 8 lần | Bên trái là bàn cờ Bayer, bên phải phải phẳng. Còn bàn cờ ở bên phải là sai kiểu Bayer hoặc sai cân bằng trắng. |

### Cửa sổ Chuyển đổi ảnh: ảnh nguồn

Mở ra: cùng cửa sổ đó, góc trên trái.

![Cửa sổ Chuyển đổi ảnh: ảnh nguồn](images/buoi26/ui/05_cua_so_nguon.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 16 | Ảnh nguồn | Cỡ ảnh, số bit, kiểu Bayer và tên file `.json` đang dùng. Lỗi của RAW cũng hiện ở đây, màu đỏ. |
| 17 | Mở ảnh hoặc RAW… | Chọn ảnh nguồn khác. Nhận PNG, BMP, TIFF, JPG và `.raw`. |
| 18 | Chọn file .json… | Chỉ có khi nguồn là RAW: chọn cấu hình bằng tay khi tên không khớp tự động. |

### Cửa sổ Chuyển đổi ảnh: hàng nút

Mở ra: cùng cửa sổ đó, phía dưới.

![Cửa sổ Chuyển đổi ảnh: hàng nút](images/buoi26/ui/06_cua_so_nut.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 19 | Mở kết quả trong viewer | Đưa ảnh đã đổi vào viewer để đo ngay, không cần lưu. |
| 20 | Lưu thành ảnh… | PNG, TIFF, BMP. Không cho lưu JPEG vì JPEG nén mất dữ liệu. |
| 21 | Lưu thành RAW + .json… | Ghi cả hai file cùng lúc. Mờ khi đang đổi sang xám. |

### Cảnh báo chọn sai kiểu Bayer

Mở ra: mở `samples\bayer\train.png` (RGGB), Ctrl+I, chọn kiểu GRBG.

![Cảnh báo chọn sai kiểu Bayer](images/buoi26/ui/07_sai_kieu.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 22 | Cảnh báo | Hai nửa kênh lục phải gần bằng nhau. Lệch nhiều là đã chọn sai kiểu. **Không bắt được** khi nhầm RGGB với BGGR. |
| 23 | Ảnh sau khi đổi còn bàn cờ | Dấu hiệu nhìn được bằng mắt của sai kiểu hoặc sai cân bằng trắng. |

### Cửa sổ Chuyển đổi ảnh: xám → Bayer / RAW

Mở ra: mở `samples\plate\train.png`, Ctrl+I, chọn chiều xám → Bayer.

![Cửa sổ Chuyển đổi ảnh: xám → Bayer / RAW](images/buoi26/ui/08_cua_so_nguoc.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 24 | Ô mờ | Không có tác dụng với chiều này. |
| 25 | Cách ghi file RAW | Mỗi pixel 1 hoặc 2 byte, hoặc nén MIPI (10, 12, 14 bit). |
| 26 | Nhắc về màu | Ảnh xám không còn thông tin màu, nên Bayer tạo ra là của vật không màu. |

### Cây tool: bước ImageConvert

Mở ra: mở job `buoi26_anh_bayer.json` và ảnh `samples\bayer\train.png`.

![Cây tool: bước ImageConvert](images/buoi26/ui/09_cay_tool.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 27 | Bước đổi ảnh | Bấm đúp để sửa. |
| 28 | Ảnh xám | Dây dày đi từ đây tới mọi tool đọc ảnh phía dưới. Tool phía trên bước này vẫn nhận ảnh gốc. |
| 29 | Số đo của ảnh | Trung bình đỏ, lục, lam, độ lệch hai nửa lục, phần trăm bão hòa. Kéo vào Gauge hoặc [Outputs] được. |

### Menu chuột phải trên bước ImageConvert

Mở ra: chuột phải lên tên bước.

![Menu chuột phải trên bước ImageConvert](images/buoi26/ui/10_menu_buoc.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 30 | Sửa cách đổi ảnh… | Mở cửa sổ xem trước bên dưới. |

### Cửa sổ sửa bước ImageConvert

Mở ra: bấm đúp bước trên cây. Tiêu đề cửa sổ: “ImageConvert: doi_anh”.

![Cửa sổ sửa bước ImageConvert](images/buoi26/ui/11_cua_so_buoc.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 31 | Tham số | Giống cửa sổ chuyển đổi, không có nút chọn và lưu file. |
| 32 | OK | Áp dụng, train lại Fixture vì ảnh để đo đã khác, chạy lại job. Ctrl+Z để hoàn tác. |
