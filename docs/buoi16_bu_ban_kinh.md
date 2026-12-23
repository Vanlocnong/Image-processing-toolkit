# Buổi 16 — Bù sai số bán kính của CircleFinder

![Vì sao lỗ đo nhỏ hơn thật, và cách bù](images/radius_concept.png)

## 1. Bài toán

Lỗ thật r = 22 px luôn bị đo ra khoảng 21.927 px. Độ lặp rất tốt (σ 0.0034 px) nên nhìn số lặp lại không thấy gì bất thường, nhưng riêng độ
lệch này đã dùng hết 37 % dung sai ±0.2 px. Đây là sai số **hệ thống**: đo thêm nhiều lần rồi lấy trung bình không làm nó nhỏ đi.

## 2. Hai nguyên nhân

Cả hai đều sinh ra vì cạnh **cong**. Cạnh thẳng không bị, nên Caliper và LineFinder không cần sửa.

1. **Cung cong (−0.046 px).** Mỗi caliper lấy trung bình 5 hàng song song để giảm nhiễu. Hàng cách tia t px gặp vòng tròn ở √(r² − t²), ngắn hơn
   r một đoạn khoảng t²/2r. Trung bình các hàng vì thế lùi vào tâm mean(t²)/2r.
2. **Độ mờ (−0.027 px khi σ = 1).** Ống kính làm mờ theo mọi hướng. Tại một điểm trên cạnh cong, phía ngoài và phía trong không cân nhau, nên chỗ
   dốc nhất lùi vào tâm khoảng σ²/2r. Lỗ tối hay đĩa sáng đều lùi vào như nhau.

Cả hai tỉ lệ với 1/r: lỗ càng nhỏ, lệch càng nhiều (r = 6 px lệch tới −0.27 px).

## 3. Cách bù

Phần 1 chỉ là hình học: biết r và số hàng thì tính được chính xác.

Phần 2 cần biết σ của ảnh. Buổi 14 dự định chờ bước Calibration. Buổi này có cách tốt hơn: **đọc σ ngay từ cạnh đang đo**. Buổi 14 đã lấy ln
của gradient để tìm đỉnh; cũng 3 điểm đó cho luôn độ rộng s của hình chuông:

    ln g(−1) − 2·ln g(0) + ln g(+1) = −1/s²
    σ² của ảnh = s² − σ²(lọc) − 1/3 − (phần do các hàng lệch nhau trên cung)
    r = r_đo + bù cung cong + σ²/2r

1/3 là độ nhòe của phép sai phân trung tâm (tương đương lấy trung bình trên 2 px, phương sai 2²/12). Phương sai cộng được với nhau nên trừ được.
σ lấy **trung vị** trên các điểm inlier, nên một vài cạnh lạ không kéo lệch cả phép đo.

Lợi ích của cách này: lấy nét thay đổi thì phần bù tự thay đổi theo từng ảnh.

## 4. Kết quả trên ảnh giả lập

Chạy lại: `python scripts/validate_radius.py` (khoảng 1 phút).

![Sai số theo cỡ lỗ, độ mờ, nhiễu](images/validate_radius.png)

| đo − thật (px) | không bù | bù cung cong | bù đủ |
|---|---|---|---|
| Tấm chi tiết, 24 tư thế × 2 lỗ | −0.0732 | −0.0276 | **+0.0015** |
| … lệch lớn nhất | 0.080 | 0.034 | **0.009** |
| r = 6 | −0.271 | −0.097 | +0.015 |
| r = 10 | −0.163 | −0.061 | +0.004 |
| r = 70 | −0.023 | −0.009 | +0.000 |
| Mờ σ = 2.5 | −0.192 | −0.147 | +0.003 |
| Mất nét (đĩa bán kính 5 px) | −0.469 | −0.423 | +0.009 |
| Nhòe chuyển động 3 px | −0.070 | −0.025 | +0.003 |
| Ảnh bị làm nét | −0.067 | −0.022 | +0.001 |
| Caliper dày 9 px | −0.180 | −0.027 | +0.002 |
| Caliper dày 15 px | −0.446 | −0.014 | +0.016 |
| Cung 120° | −0.075 | −0.029 | −0.000 |

**Độ lặp không xấu đi.** Ở nhiễu 3 mức xám, σ là 0.0049 px cả trước và sau khi bù. Phần bù nhỏ và được lấy trung vị nên gần như không mang thêm
nhiễu.

**Tâm lỗ không đổi**, vì mọi điểm lùi vào tâm như nhau. Các phép đo khoảng cách lỗ–lỗ, lỗ–cạnh và Fixture 2 lỗ giữ nguyên số.

## 5. Ảnh thật: mới xác nhận được một nửa

Đồng xu trong `coins.png` không có bán kính chuẩn, nên thử gián tiếp: đổi một điều kiện mà bán kính thật không đổi, rồi xem số đo có đổi không.
13 đồng xu, trung vị của mức thay đổi:

| | không bù | bù cung cong | bù đủ | kết luận |
|---|---|---|---|---|
| Caliper dày 9 thay vì 1 | −0.171 | +0.003 | +0.005 | bù cung cong **đúng** trên ảnh thật |
| Làm mờ thêm σ = 1.5 px | +0.037 | +0.037 | +0.088 | **không kết luận được** cho phần độ mờ |

Ở phép thử thứ hai, lý thuyết nói r không bù phải *giảm*, nhưng nó lại tăng, và từng đồng xu lệch khoảng 0.11 px dù bù hay không. Viền đồng
xu có gờ nổi và nền sáng không đều, không phải một bậc thang sạch, nên sai số của viền lớn hơn hẳn thứ đang muốn đo.

Vì vậy phần bù độ mờ hiện chỉ được chứng minh trên ảnh giả lập (có cả mất nét, nhòe chuyển động và làm nét). Muốn chắc trên ảnh thật thì cần chụp một
vòng tròn có đường kính biết trước, ví dụ hình in hoặc vòng chuẩn. Việc đó hợp với bước Calibration pixel → mm.

## 6. Giới hạn

- Bán kính dưới khoảng 6 px: công thức σ²/2r chỉ là gần đúng, còn lệch +0.015 px hoặc hơn.
- Caliper dày so với bán kính (15 px với r = 22): còn lệch +0.016 px. Nên giữ bề dày dưới khoảng r/3.
- Viền có gờ, bóng đổ hoặc vát mép: σ đo được gồm cả hình dạng của viền, phần bù có thể sai. Khi đó chọn `arc`.
- Phép bù chỉ cho đường tròn, không áp dụng cho ellipse.

## 7. Thay đổi trong code

- **CircleFinder:** tham số mới `r_comp` (viewer: **Bù bán kính**): `arc_blur` (mặc định), `arc`, `none`. Kết quả có thêm `r_raw`, `comp_arc`,
  `comp_blur`, `blur_sigma`. `residual` và `rms` vẫn tính với vòng chưa bù.
- **Caliper:** mỗi cạnh có thêm `sigma` (độ rộng của cạnh). Con số này cũng cho biết ảnh nét hay mờ.
- Hàm mới: `edge_sigma` (caliper.py), `arc_shift`, `blur_variance`, `compensate_radius` (circle_line_fit.py).
- **Job cũ không tự đổi số.** File lưu trước buổi 16 không có `r_comp` nên mở với `none`. Muốn dùng: chọn `arc_blur` rồi lưu lại. Không cần train
  lại Fixture vì tâm không đổi. Job mẫu trong repo đã chuyển sang `arc_blur`.
- Với job đang dùng thật: nếu trước đây đã chỉnh danh nghĩa để "né" độ lệch thì phải trả danh nghĩa về giá trị bản vẽ khi bật bù, nếu không sẽ
  bù hai lần.

## 8. Lựa chọn và đánh đổi

| Vấn đề | Cách khác | Đã chọn | Vì sao / cái giá |
|---|---|---|---|
| Phần cung cong | caliper dày 1 px | giữ 5 px rồi bù | caliper mỏng hết lệch nhưng mất tác dụng giảm nhiễu |
| Biết σ của ảnh | nhập tay hoặc hiệu chuẩn một lần | tự đo trên từng ảnh | theo kịp thay đổi lấy nét; cái giá là viền không sạch thì σ sai |
| Cách khác hẳn | fit cả ảnh 2D bằng mô hình đĩa mờ | công thức bậc nhất | fit 2D đúng cả với lỗ rất nhỏ, nhưng chậm và có thể không hội tụ |
| Job cũ | bật bù luôn | giữ số cũ | cập nhật phần mềm không được tự làm đổi kết quả đo |

## 9. Hướng dẫn review trên viewer

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git fetch origin                                 # tải thông tin commit mới, chưa đổi file nào
git switch claude/project-thread-1bpcai          # sang nhánh buổi 16 (sau khi merge: git switch main)
git pull                                         # cập nhật nhánh lên bản mới nhất
python -m pytest -q                              # mong đợi 479 passed, khoảng 1–2 phút
python -m vision_toolkit.gui.viewer              # mở viewer
```

1. **Lỗ của tấm chi tiết (r thật 22.000).** Ctrl+Shift+P, chọn `buoi12_do_luong.json`, mở File ▸ Ảnh mẫu ▸ Tấm chi tiết ▸ `train.png`.
   Mong đợi `g_r_trai` 22.004 và `g_r_phai` 22.001 (trước đây 21.929 và 21.926). Bấm dòng `lo_phai`: nhãn ghi "đã bù +0.075 px".
2. **So hai cách.** Ctrl+Shift+O, chọn `vidu_circlefinder_circle_defect.json` (r thật 70.500). Viewer hiện 70.494. Đổi **Bù bán kính** sang
   `none`: còn 70.471.
3. **Bề dày caliper không còn làm đổi bán kính.** Vẫn ở `none`, đổi **Bề dày caliper** từ 5 sang 15: tụt xuống 70.358. Đổi lại
   `arc_blur`: về 70.500.
4. **Hàng hỏng vẫn bị bắt.** Mở lại `buoi12_do_luong.json`, chọn ảnh `loi_lo_nho.png` (lỗ phải r = 21.5): `lo_phai` vẫn KHÔNG ĐẠT.
