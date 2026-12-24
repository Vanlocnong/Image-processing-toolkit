# Buổi 17 — Tool MTF/SFR từ cạnh nghiêng

![Bốn bước từ cạnh nghiêng tới đường SFR](images/mtf_concept.png)

## 1. Kết quả

Tool mới `MtfSfr` đo MTF50, MTF tại một tần số tùy chọn và cả đường SFR từ một cạnh nghiêng. Trên cạnh giả lập biết trước MTF, không nhiễu, cạnh
nghiêng 1–10°, SFR lệch công thức tối đa 0.0002 tới Nyquist. Có nhiễu 2 mức xám và cạnh dài 80 px thì MTF50 dao động σ = 0.002 cy/px (khoảng 1 %).

**Chưa kiểm chứng được:** chưa có ảnh chụp thật nào biết trước MTF, và chưa so với phần mềm khác (Imatest, sfrmat). Xem mục 6.

Mọi ảnh và giới hạn trong buổi này là số tự đặt.

## 2. Vì sao đo được MTF từ một cạnh

MTF(f) là phần tương phản còn lại của chi tiết có tần số f. Đo trực tiếp thì phải chụp nhiều bộ vạch ở nhiều tần số. Một cạnh sắc nét chứa sẵn mọi
tần số, nên chỉ cần xem cạnh bị nhòe ra sao:

1. **ESF** (edge spread function): mức xám khi đi ngang qua cạnh.
2. **LSF** (line spread function) = đạo hàm của ESF: hình ảnh của một vạch vô cùng mảnh sau khi qua ống kính và cảm biến.
3. **SFR** = độ lớn biến đổi Fourier của LSF, chia cho giá trị tại f = 0.

**Vì sao cạnh phải nghiêng.** Một hàng pixel chỉ cho mỗi pixel một mẫu (chấm đỏ ở hình 2), quá thưa để thấy gần Nyquist. Cạnh nghiêng 5° thì mỗi hàng cắt
cạnh lệch thêm 0.087 px, khoảng 11 hàng là đủ mọi vị trí lẻ. Xếp tất cả pixel theo khoảng cách d tới cạnh, ta có đường cong dày gấp 4 lần pixel.

## 3. Tool làm gì

    ROI → trọng tâm gradient từng hàng → fit đường cạnh → ESF ô 1/4 px → đạo hàm → cửa sổ → Fourier → bù sinc² → MTF50

Ba chi tiết quyết định độ chính xác:

- **Khoảng cách vuông góc.** d nhân với cos(góc nghiêng). Bỏ qua thì cạnh trông rộng hơn thật.
- **Đưa ô về đúng tâm.** Pixel trong một ô 1/4 px không rải đều, nên trung bình của ô không nằm ở tâm ô. Dời theo độ dốc làm sai số SFR ở 5° giảm
  từ 0.0036 xuống 0.0001.
- **Bù sinc²(f/4).** Gom ô và lấy hiệu hai ô kề đều là phép làm mờ nhẹ do chính cách tính sinh ra, biết trước nên chia trả lại được.

**ROI xoay chỉ dùng để chọn pixel, không nội suy ảnh.** Caliper nội suy thì vô hại vì vị trí cạnh không đổi. Với MTF, nội suy lệch nửa pixel làm
MTF50 tụt 10 %.

## 4. Sai số trên ảnh giả lập

Chạy lại: `python scripts/validate_mtf.py` (khoảng 15 giây trên máy cloud).

![Cửa sổ, độ lặp, điều kiện sai](images/validate_mtf.png)

| Góc nghiêng (σ = 1, không nhiễu) | MTF50 lệch (cy/px) | SFR lệch tối đa |
|---|---|---|
| 1° đến 10°, và cạnh ngang/dọc, tối/sáng đảo chiều | ≤ 0.00004 | 0.0002 |
| 14.04° (tan = 1/4) | +0.0006 | 0.0023 |
| 18.4°, 26.6°, 45° (tan = 1/3, 1/2, 1) | từ chối đo | |

Ở các góc có tan là phân số đơn giản, các hàng lặp lại đúng vài vị trí lẻ nên không đủ mẫu. Tool báo lỗi thay vì trả số sai.

| σ của MTF50 (thật 0.180) | cạnh dài 20 px | 40 px | 80 px | 120 px |
|---|---|---|---|---|
| nhiễu 1 mức xám | 0.0023 | 0.0012 | 0.0011 | 0.0008 |
| nhiễu 2 | 0.0038 | 0.0026 | 0.0020 | 0.0018 |
| nhiễu 4 | 0.0076 | 0.0061 | 0.0044 | 0.0035 |
| nhiễu 8 | 0.0150 | 0.0091 | 0.0078 | 0.0071 |

Mỗi ô 60 ảnh, tương phản 160 mức xám. Độ lệch trung bình lớn nhất là +0.0018 (nhiễu 8).

## 5. Điều kiện chụp làm sai số đo

| Điều kiện (cạnh 5°, σ = 1) | MTF50 lệch |
|---|---|
| Vùng sáng bị bão hòa, mất 10 % | **+17.6 %** |
| Ảnh đã qua gamma 1/2.2 | −6.0 % |
| Độ sáng thay đổi 10 % ngang ROI | −3.7 % |
| Cạnh cong 1 px do ống kính méo, fit bậc 1 | −3.9 % |
| Cùng cạnh cong đó, fit bậc 2 | 0.0 % |

Bão hòa nguy hiểm nhất vì nó làm ảnh trông **nét hơn** thật. Tool cảnh báo khi hơn 1 % pixel chạm 0 hoặc mức trắng tối đa của file. Nếu ảnh bị cắt sáng
ở mức thấp hơn rồi mới lưu thì tool không biết được. Gamma và sáng không đều tool cũng không tự phát hiện: cần ảnh tuyến tính và chiếu sáng đều.

## 6. Ảnh thật: chỉ mới thử gián tiếp

`camera.png` không có MTF biết trước. Cách thử: làm mờ thêm một lượng σ biết trước, khi đó tỉ số SFR sau/trước phải đúng bằng một hàm Gauss, dù MTF ban
đầu là bao nhiêu. Thử 5 cạnh áo khoác × 3 mức mờ, tới 0.25 cy/px:

- Lệch trung bình của tỉ số: 0.004 đến 0.048. Đúng xu hướng ở cả 15 phép thử.
- Lệch lớn nhất: 0.13, ở cạnh kém phẳng nhất.

Mép áo không thẳng và nền hai bên không phẳng, nên đây chỉ là bằng chứng một phần. Muốn chắc thì cần chụp chart cạnh nghiêng (in ra giấy cũng được để so
tương đối), rồi đo cùng ảnh đó bằng một phần mềm khác.

## 7. Lựa chọn và đánh đổi

| Vấn đề | Cách khác | Đã chọn | Vì sao / cái giá |
|---|---|---|---|
| Cửa sổ LSF | Hamming (ISO 12233 các bản trước) | Tukey, vẫn chọn được Hamming | Hamming đọc cao tới 2.3 % khi ảnh mờ. Bản ISO 2023 cũng chuyển sang Tukey [1]. So số với phần mềm cũ thì chọn `hamming` |
| Đường cạnh | bậc 5 (bản ISO 2023 cho phép đa thức) | bậc 1, chỉnh được tới 5 | bậc cao theo được cạnh cong nhưng cũng theo cả nhiễu |
| Phổ | FFT | tính tổng Fourier tại từng tần số | có đúng tần số cần đọc; chậm hơn nhưng chỉ vài trăm mẫu |
| Cạnh không đủ nghiêng | nội suy ô trống | từ chối đo | nội suy cho ra một số trông hợp lý mà sai |

Độ vuốt của Tukey (α = 0.6) lấy theo khuyến nghị của tác giả MTF Mapper [2], không phải số tra từ văn bản ISO. Tôi chưa đọc được toàn văn tiêu chuẩn, nên
**không nên gọi tool này là "đạt chuẩn ISO 12233"**, chỉ là cùng nguyên lý.

[1] [IS&T, Digital Capture Resolution Measurements](https://www.imaging.org/IST/IST/Standards/Digital_Camera_Resolution_Tools.aspx) ·
[2] [MTF Mapper, Improved apodization and bias correction](https://mtfmapper.blogspot.com/2015/06/improved-apodization-and-bias-correction.html)

## 8. Cách đặt ROI

- Đúng **một** cạnh, chạy suốt từ mép này sang mép kia của ROI. Không để góc ô vuông lọt vào.
- Nghiêng 3–10°, dài từ 60 px trở lên nếu ảnh nhiễu.
- Mỗi bên cạnh ít nhất 15 px nền phẳng; ảnh mờ thì cần rộng hơn (tool báo "ROI hẹp").
- Dùng với Fixture: ROI xoay theo vật thì được, nhưng nếu vật xoay làm cạnh thành thẳng đứng hoặc nằm ngang thì tool từ chối đo.

## 9. Thay đổi trong code

- **Thêm:** `tools/mtf_sfr.py` (`MtfSfrTool`, `row_centroids`, `fit_edge`, `edge_spread`, `window`, `sfr_from_lsf`, `crossing`), `samples/generate_sfr.py`,
  `samples/sfr/` (3 ảnh + đáp án), `jobs/buoi17_mtf_5_vung.json`, `jobs/vidu_mtf_edge_slanted.json`, `scripts/validate_mtf.py`, `tests/test_mtf_sfr.py`,
  `tests/synthetic.slanted_edge_mtf`.
- **Sửa:** `gui/tool_registry.py` (tool mới), `gui/profile_plot.py` (vẽ đường SFR), `gui/viewer.py` (menu ảnh mẫu), `tools/gauge.py` (đơn vị cy/px, lp/mm;
  vị trí ghi nhãn), `gui/self_test.py` và `dong_goi/vision_viewer.spec` (gói thêm ảnh và job mới).
- **Xóa:** không có. Số đo của các tool cũ không đổi.

## 10. Hướng dẫn review trên viewer

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git fetch origin                                 # tải thông tin commit mới, chưa đổi file nào
git switch claude/project-thread-8lye69          # sang nhánh buổi 17 (sau khi merge: git switch main)
git pull                                         # cập nhật nhánh lên bản mới nhất
python -m pytest -q                              # mong đợi 527 passed, khoảng 2–3 phút
python -m vision_toolkit.gui.viewer              # mở viewer
```

![Tool MtfSfr trên viewer](images/viewer_mtf.png)

1. **Một cạnh.** Ctrl+Shift+O, chọn `vidu_mtf_edge_slanted.json`. Mong đợi MTF50 = 0.177 (công thức: 0.180, ảnh có nhiễu 3 mức xám), nghiêng +4.99°.
   Đồ thị dưới là đường SFR, vạch vàng là MTF50, nền tối bên phải là vùng quá Nyquist.
2. **Đổi tần số đọc.** Đổi **Đọc MTF tại** từ 0.25 sang 0.1: vạch xanh trên đồ thị chạy theo.
3. **Đổi ra lp/mm.** Nhập **Cỡ pixel** 2.0 (số ví dụ): bảng kết quả có thêm dòng MTF50 trên cảm biến.
4. **Tool từ chối đo.** File ▸ Ảnh mẫu ▸ `edge_vertical.png`: báo lỗi cạnh không đủ nghiêng.
5. **Đo 5 vùng.** Ctrl+Shift+P, chọn `buoi17_mtf_5_vung.json`, rồi File ▸ Ảnh mẫu ▸ Chart đo MTF ▸ `loi_lech_ong_kinh.png`. Mong đợi KHÔNG ĐẠT, chỉ hai góc bên phải
   (0.097 và 0.098, giới hạn 0.140). Bấm dòng `mtf_tren_phai` để xem đường SFR của góc đó.
6. **Cả thư mục.** Ctrl+F6, chọn `samples\sfr`: 1 ĐẠT, 2 KHÔNG ĐẠT, CSV có một cột MTF50 cho mỗi vùng.

![Job đo 5 vùng trên ảnh lệch ống kính](images/viewer_mtf_pipeline.png)
