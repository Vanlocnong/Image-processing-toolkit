# Buổi 25: dựng đường, vòng tròn, giao điểm

![Ba tool dựng hình](images/geometry_concept.png)

## 1. Bài toán

Có những thứ cần đo mà **không có trên ảnh**: góc nhọn của một tấm đã bo tròn, tâm của tấm, đường nối hai lỗ, trục giữa. Không tool tìm cạnh nào thấy được chúng,
nhưng tính ra được từ những thứ đã đo.

| Bạn gọi là | Tool | Trong VisionPro | Cho ra |
|---|---|---|---|
| Make Line | **CreateLine** | CogCreateLineTool | một đường thẳng |
| Make Circle From Point | **CreateCircle** | CogCreateCircleTool | tâm và bán kính |
| Make Intersect Line | **IntersectLineLine** | CogIntersectLineLineTool | giao điểm và góc |

**“Make Circle From Point” có thể hiểu hai cách.** Cách chính ở đây là *một điểm làm tâm + bán kính*, đúng với CogCreateCircleTool (CenterX, CenterY, Radius).
Cách thứ hai là *vòng tròn đi qua ba điểm*. Cả hai đều đã có, chọn trong menu.

## 2. Ý tưởng chính

Ba tool này **không nhìn ảnh**. Đầu vào của chúng là điểm và đường mà bước trên đã đo, đầu ra lại là điểm và đường. Vì vậy bước sau dùng hình dựng ra y như hình đo
được: đưa vào Gauge để so dung sai, vào Fixture để định vị, hoặc vào một tool dựng hình khác.

```
LineFinder cạnh trên ─┐
                      ├─► IntersectLineLine ► góc trên trái ─┐
LineFinder cạnh trái ─┘                                      ├─► CreateCircle qua 3 điểm ► TÂM TẤM ─► Gauge
                          góc trên phải, góc dưới trái ──────┘
```

Mỗi bước dựng có mấy cách, chọn trong menu hoặc trong hộp thoại:

| Tool | Cách dựng | Khi nào dùng |
|---|---|---|
| CreateLine | qua hai điểm | đường nối hai lỗ |
| | qua một điểm, song song / vuông góc với đường khác | trục giữa của tấm |
| | qua một điểm, góc cố định trên ảnh | so với phương ngang của camera. **Không** xoay theo vật |
| | gõ số x, y, góc | giống CogCreateLineTool. Số đọc trên ảnh train, dời theo Fixture |
| CreateCircle | từ tâm và bán kính | vòng đệm quanh lỗ. Bán kính gõ vào, hoặc nhận từ số đo qua dây |
| | qua ba điểm | tìm tâm khi ở đó không có lỗ |
| | gõ số tâm và bán kính | số đọc trên ảnh train, dời theo Fixture |
| IntersectLineLine | | góc của tấm, chỗ hai trục gặp nhau |

## 3. Vì sao cách dựng quyết định độ chính xác

Hình dựng ra không bao giờ chính xác hơn số đo đưa vào, và **có thể kém hơn nhiều**. Mức phóng to đó được tính và ghi ra ở `error_gain`: đầu vào lệch cỡ 1 px thì
điểm dựng được lệch cỡ bao nhiêu px.

**Giao điểm.** Hai cây thước vuông góc, xê dịch một cây 1 mm thì chỗ cắt chạy khoảng 1 mm. Hai cây gần song song thì cũng 1 mm đó làm chỗ cắt chạy rất xa.
Công thức là √2 / sin θ:

| Góc gặp nhau | 90° | 30° | 10° | 5° |
|---|---|---|---|---|
| error_gain | 1.4 | 2.8 | 8.1 | 16 |

**Vòng tròn qua ba điểm.** Ba điểm dồn về một phía thì cung gần như thẳng, tâm nằm đâu cũng gần khớp:

| Ba điểm trải trên cung | 240° (đều quanh vòng) | 180° | 90° | 60° | 40° |
|---|---|---|---|---|---|
| error_gain | 1.2 | 1.4 | 4.3 | 9.3 | 20 |

Bảng này đã được đối chiếu bằng cách cho ba điểm lệch ngẫu nhiên 4000 lần rồi đo độ lệch của tâm: khớp trong 1 %.

**Vì sao báo LỖI chứ không trả số.** Hai đường lệch nhau 0.01° vẫn tính ra một giao điểm, ở cách đó hàng chục nghìn px. Con số ấy là nhiễu, nhưng nhìn thì giống số thật.
Vì vậy các trường hợp sau là LỖI, và mọi bước dùng nó thành BỎ QUA:

- hai đường gặp nhau dưới 5° (sửa được trong *Góc nhỏ nhất*),
- ba điểm có `error_gain` trên 20,
- hai điểm trùng nhau, cách dưới 1 px.

VisionPro cho `Intersects = False` khi hai đường song song, và người viết job phải tự nhớ kiểm tra. Ở đây chương trình tự chặn.

## 4. Lựa chọn và đánh đổi

| Vấn đề | Các cách | Đã chọn | Vì sao và cái giá |
|---|---|---|---|
| Nhiều cách dựng một đường | Mỗi cách một tool, như VisionPro (CreateLine, CreateLineParallel, CreateLinePerpendicular…) | | Tên khớp hệt, nhưng menu dài và đổi cách phải xóa bước rồi nối lại |
| | **Một tool, chọn cách dựng** | ✔ | Đổi tại chỗ, dây cùng kiểu được giữ. Cái giá: tên không khớp một-một với VisionPro |
| Giao điểm có kèm góc không | Kèm góc của đường 1 | | LineFinder cho góc trong ±90°. Cạnh gần thẳng đứng có thể nhảy từ 90° sang −90° giữa hai ảnh, Fixture sẽ lật cả job |
| | **Chỉ là một điểm** | ✔ | Muốn Fixture có góc thì dùng hai điểm. Cái giá: thêm một bước |
| Hình gõ số mà chưa nối Fixture | Để đứng yên theo ảnh | | Vật xê dịch thì hình sai chỗ mà không ai biết |
| | **Báo LỖI cho tới khi chọn** | ✔ | Muốn đứng yên thì chuột phải chọn rõ ràng |
| Số đo chạy vào tọa độ gõ tay | Cho phép | | Tọa độ đó đã được Fixture dời, nhận thêm số đo của ảnh đang chạy thì bị dời hai lần |
| | **Chặn, có chỉ cách khác** | ✔ | Dùng cách dựng qua một điểm rồi nối dây điểm đó |

## 5. Kiểm chứng

Job mẫu `buoi25_dung_hinh.json` chạy trên bộ ảnh giả lập `samples\plate`, nơi biết trước tọa độ thật:

- **Góc tấm, tâm tấm và điểm giữa hai lỗ sai tối đa 0.046 px** trên các ảnh tốt, kể cả khi tấm xoay 38° và 176°.
- Chạy cả thư mục 12 ảnh: 9 ĐẠT, 2 KHÔNG ĐẠT, 1 LỖI.

| Ảnh | Kết luận | Vì sao |
|---|---|---|
| `train` và 6 ảnh `lech_…` | ĐẠT | vật chỉ xê dịch và xoay |
| `loi_lo_khoan_lech` | KHÔNG ĐẠT | góc tấm tới lỗ phải 194.06 px, phải là 193.13 ± 0.2. Lỗ vẫn tròn, vẫn đúng cỡ: chỉ phép đo từ góc tấm mới thấy |
| `loi_vet_ban` | KHÔNG ĐẠT | Blob thấy vết bẩn |
| `loi_mat_dau_F` | LỖI | không định vị được, mọi bước sau BỎ QUA |
| `loi_ranh_27`, `loi_lo_nho` | ĐẠT | **đúng như job này được viết**: nó không có Gauge cho bề rộng rãnh và cỡ lỗ. Hai lỗi đó do job buổi 12 bắt |

Chuột giả lập trên viewer: 26/26 bước đúng. Toàn bộ test: xem dòng đầu mục 7.

![Lỗ khoan lệch](images/buoi25/d1_lo_lech.png)

## 6. Giới hạn cần biết

1. **Camera nghiêng thì “vuông góc” trên ảnh không còn là vuông góc trên vật.** Hình được dựng trong tọa độ pixel. Hiệu chuẩn mm (buổi 18) đổi được khoảng cách và góc
   của Gauge sang mm, nhưng đường vuông góc hay song song thì đã dựng xong trên ảnh trước đó. Camera chụp thẳng thì không ảnh hưởng. Mức sai khi nghiêng **chưa đo**.
2. `error_gain` là mức phóng to tính theo **vị trí** của đường. Nếu đường được kéo dài ra rất xa chỗ có caliper thì sai số góc còn cộng thêm, và số này chưa tính phần đó.
   Nên đặt các caliper trải dài hết cạnh.
3. Đường “góc cố định trên ảnh” không xoay theo vật. Muốn xoay theo thì chọn “song song / vuông góc với đường khác”.
4. Mới thử trên ảnh giả lập, chưa có ảnh chụp thật.
5. Chưa làm các tool còn lại của nhóm này: đoạn thẳng, giao của đường với vòng tròn, giao của hai vòng tròn, đường phân giác.

## 7. Thay đổi trong code

Test: **969 passed** trên Linux, trong đó 41 test mới.

| | File | Nội dung |
|---|---|---|
| Thêm | `tools/geometry.py` | `CreateLineTool`, `CreateCircleTool`, `IntersectLineLineTool`; hàm toán `line_through`, `intersect`, `circle_through`, `clip_to_image` |
| Thêm | `gui/geometry_dialog.py` | `GeometryDialog`: chọn cách dựng, gõ số |
| Thêm | `jobs/buoi25_dung_hinh.json` | job mẫu 24 bước |
| Thêm | `tests/test_geometry.py` | 38 test: toán, job, lưu / mở, sửa job, viewer |
| Thêm | `scripts/capture_buoi25.py`, `scripts/ui_map_buoi25.py`, `scripts/fig_geometry_concept.py` | chuột giả lập, bản đồ UI, sơ đồ đầu trang |
| Sửa | `core/tool.py` | `GeometryTool`: lớp nền cho tool dựng hình; `why_not_linkable` để tool tự nói vì sao một tham số không nhận dây |
| Sửa | `core/pipeline.py` | `GeometryStep`, `add_geometry`, cách chạy và kiểm tra. File job có bước dựng hình ghi `version` 7, job cũ mở như trước |
| Sửa | `core/terminals.py`, `core/links.py`, `core/job_edit.py` | đầu nối “Dời theo”; nối, đổi tên, xóa, train lại đúng với bước mới; `new_geometry`, `set_geometry` |
| Sửa | `tools/gauge.py` | Gauge nhận đường của CreateLine |
| Sửa | `gui/viewer.py`, `gui/job_tree.py`, `gui/tool_registry.py` | menu Dựng hình, bấm đúp để sửa, menu chuột phải |
| Sửa | `gui/self_test.py` | bản .exe tự kiểm tra cả dựng hình |
| Sửa | `samples/generate_plate.py`, `tests/synthetic.py`, `tests/test_job_tree.py` | sinh job mẫu; test dây nối biết loại bước mới |

Không xóa hàm hay file nào. Các thuật toán đo cũ không đổi.

## 8. Hướng dẫn review trên viewer

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git switch main                                  # về nhánh chính
git pull                                         # tải bản mới nhất
python -m pytest -q                              # chạy test, mong đợi 969 passed, vài phút
python -m vision_toolkit.gui.viewer              # mở viewer
```

**A. Tìm góc của tấm bằng giao điểm**

1. Ctrl+Shift+P, mở `buoi25_dung_hinh.json`. File ▸ Mở ảnh, chọn `samples\plate\train.png`: ĐẠT. Mọi hình màu tím là hình dựng ra.
2. Thêm bước ▸ Dựng hình ▸ **IntersectLineLine: Giao điểm hai đường**. Bước `giao_1` hiện LỖI vì chưa nối.
3. Kéo *Đường thẳng* của `canh_phai` vào *Đường 1*, của `canh_duoi` vào *Đường 2*: dấu + hiện đúng góc dưới phải, khoảng (510, 360).
4. Thử kéo *Tâm* của `lo_trai` vào *Đường 1*: bị từ chối, thanh dưới nói một điểm không có góc.
5. Mở `lech_5_nguoc.png` (tấm lộn ngược): dấu + vẫn ở đúng góc đó của tấm.

![Kéo đường vào giao điểm](images/buoi25/a3_dang_keo.png)

**B. Vòng tròn từ tâm**

1. Mở lại `train.png`. Thêm bước ▸ Dựng hình ▸ **CreateCircle: Vòng tròn từ tâm và bán kính**. Kéo *Tâm* của `lo_trai` vào *Tâm*.
2. Bấm đúp bước đó, gõ bán kính 30, OK.
3. Kéo *Bán kính* của `lo_trai` thả lên **tên** của bước đó. Nhân với 2, giới hạn 40 tới 50, OK: bán kính thành khoảng 44, và từ giờ đổi theo lỗ.

![Bán kính nhận số đo](images/buoi25/b2_noi_ban_kinh.png)

**C. Đường gõ số, đi theo vật**

1. Thêm bước ▸ Dựng hình ▸ **CreateLine: Đường gõ số x, y, góc**: LỖI, vì chưa chọn *Dời theo*. Kéo đầu ra của `fx_2lo` vào đó.
2. Bấm đúp, gõ x = 320, y = 240, góc = 30, OK.
3. Mở `lech_4_xoay_lon.png` (tấm xoay 38°): đường thành 68° và vẫn đi qua giữa tấm.

![Tấm xoay 38°, hình dựng đi theo](images/buoi25/c3_xoay.png)

**D. Khi nó phải từ chối**

1. Mở lại job mẫu và `loi_lo_khoan_lech.png`: KHÔNG ĐẠT ở `g_goc_toi_lo_phai`.
2. Mở `train.png`, thêm một giao điểm rồi nối `canh_trai` và `canh_phai`: LỖI, hai đường gần song song.
3. Chọn `canh_tren`, bấm Delete: các bước dùng nó thành chưa nối. Ctrl+Z để lấy lại.
4. Bấm **Cả thư mục…**, chọn `samples\plate`, Chạy: 9 ĐẠT, 2 KHÔNG ĐẠT, 1 LỖI.

![Hai cạnh song song](images/buoi25/d2_song_song.png)

Muốn máy tự làm lại các bước trên và chụp ảnh: `python scripts\capture_buoi25.py`.

## 9. Bản đồ UI mới của buổi 25

Mọi thứ mới trên giao diện đều có số khoanh trên ảnh, và cùng số đó trong bảng bên dưới. Ảnh chụp từ viewer thật trên Linux, nên viền nút và phông chữ trên Windows
hơi khác. Chụp lại: `python scripts\ui_map_buoi25.py`.

### Menu Thêm bước

Mở ra: bấm nút Thêm bước.

![Menu Thêm bước](images/buoi25/ui/01_menu_them_buoc.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 1 | Dựng hình (đường, vòng tròn, giao điểm) | Mở menu con bên dưới. |

### Menu con Dựng hình

Mở ra: Thêm bước ▸ Dựng hình.

![Menu con Dựng hình](images/buoi25/ui/02_menu_dung_hinh.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 2 | CreateLine: Đường qua hai điểm | Ví dụ đường nối tâm hai lỗ. |
| 3 | CreateLine: Đường qua một điểm, song song / vuông góc với đường khác | Ví dụ trục giữa: qua tâm tấm, vuông góc với cạnh trên. |
| 4 | CreateLine: Đường qua một điểm, góc cố định trên ảnh | Đường không xoay theo vật. |
| 5 | CreateLine: Đường gõ số x, y, góc | Giống CogCreateLineTool: gõ số đọc trên ảnh train, dời theo Fixture. |
| 6 | CreateCircle: Vòng tròn từ tâm và bán kính | Giống CogCreateCircleTool. **Đây là “Make Circle From Point”.** |
| 7 | CreateCircle: Vòng tròn qua ba điểm | Cách hiểu thứ hai của “from point”. Tìm được tâm khi không có lỗ nào ở đó. |
| 8 | CreateCircle: Vòng tròn gõ số tâm và bán kính | Gõ số đọc trên ảnh train, dời theo Fixture. |
| 9 | IntersectLineLine: Giao điểm hai đường | Ví dụ góc của tấm = cạnh trên gặp cạnh trái. |

### Hộp thoại Dựng hình: đường

Mở ra: bấm đúp `truc_giua`.

![Hộp thoại Dựng hình: đường](images/buoi25/ui/03_hop_thoai_duong.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 10 | Cách dựng | Đổi cách dựng tại chỗ. Đầu vào cùng kiểu, cùng vị trí thì giữ dây, còn lại thành “chưa nối”. |
| 11 | Ô mờ | Không có tác dụng với cách dựng đang chọn. |
| 12 | Góc (°) | Ở cách này: góc so với đường được nối. 90 = vuông góc. |
| 13 | Giải thích | Cách dựng này tính thế nào, và cần nối những gì trên cây. |
| 14 | OK | Áp dụng và chạy lại job. Ctrl+Z để hoàn tác. |

### Hộp thoại Dựng hình: giao điểm

Mở ra: bấm đúp `goc_tren_trai`.

![Hộp thoại Dựng hình: giao điểm](images/buoi25/ui/04_hop_thoai_giao.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 15 | Góc nhỏ nhất (°) | Hai đường gặp nhau ở góc nhỏ hơn mức này thì báo LỖI. |

### Cây tool: giao điểm

Mở ra: mở job `buoi25_dung_hinh.json` và ảnh `train.png`.

![Cây tool: giao điểm](images/buoi25/ui/05_cay_giao_diem.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 16 | Đường 1, Đường 2 | Kéo đầu ra “Đường thẳng” của LineFinder hoặc CreateLine vào đây. Kéo một điểm vào thì bị từ chối, có nói lý do. |
| 17 | Giao điểm | Dùng như mọi điểm đo được: nối vào Gauge, Fixture, CreateLine, CreateCircle. |
| 18 | Góc | Góc giữa hai đường, từ 0° tới 180°. Nối vào Gauge để kiểm độ vuông. |
| 19 | error_gain | Đầu vào lệch cỡ 1 px thì điểm này lệch cỡ bao nhiêu px. 1.4 là tốt nhất. |

### Cây tool: vòng tròn nhận bán kính qua dây

Mở ra: cùng job đó.

![Cây tool: vòng tròn nhận bán kính qua dây](images/buoi25/ui/06_cay_vong_tron.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 20 | Tâm | Kéo một điểm vào: tâm lỗ, giao điểm, góc Fixture. |
| 21 | Bán kính (px) nhận qua dây | Ở đây là 1.5 × bán kính lỗ phải. Có giới hạn, ra ngoài thì LỖI. Bấm đúp để sửa. |

### Cây tool: hình gõ số, chưa chọn Fixture

Mở ra: thêm bước “Đường gõ số x, y, góc”.

![Cây tool: hình gõ số, chưa chọn Fixture](images/buoi25/ui/07_cay_chua_noi.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 22 | Bước mới báo LỖI | Chưa nối đủ thì không chạy. Bước dựng hình được chèn ngay dưới bước tool hoặc Fixture cuối cùng. |
| 23 | Dời theo | Kéo một Fixture vào để hình đi theo vật. |

### Menu chuột phải trên dòng Dời theo

Mở ra: chuột phải lên *Dời theo* của bước vừa thêm.

![Menu chuột phải trên dòng Dời theo](images/buoi25/ui/08_menu_doi_theo.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 24 | Nối từ | Chọn Fixture trong danh sách, không cần kéo. |
| 25 | Bỏ dây, cho hình đứng yên theo ảnh | Dùng khi vật không bao giờ xê dịch. Phải tự chọn, chương trình không tự cho đứng yên. |

### Menu chuột phải trên tên một bước dựng hình

Mở ra: chuột phải lên `vong_dem`.

![Menu chuột phải trên tên một bước dựng hình](images/buoi25/ui/09_menu_buoc.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 26 | Sửa cách dựng… | Mở hộp thoại bên dưới. Giống bấm đúp. |
| 27 | Cho tham số nhận số đo… | Nối số đo vào bán kính hoặc góc mà không cần kéo. |

### Hình dựng trên ảnh

Mở ra: job `buoi25_dung_hinh.json`, ảnh `train.png`.

![Hình dựng trên ảnh](images/buoi25/ui/10_tren_anh.png)

| Số | Trên màn hình | Để làm gì |
|---|---|---|
| 28 | Dấu + tím | Giao điểm. Hai cạnh được kéo dài tới đó bằng nét tím. |
| 29 | Vòng tròn tím | `vong_dem`: vòng đệm vẽ quanh lỗ phải, bán kính lấy từ số đo. |
| 30 | Đường tím dài hết ảnh | Đường dựng dài vô hạn nên vẽ tới mép ảnh. Màu tím = hình **dựng ra**, không phải cạnh thấy trên ảnh. |
