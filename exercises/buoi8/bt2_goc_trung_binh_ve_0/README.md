# Thử thách 2 — Góc trung bình "về 0" (mức: vừa)

## Triệu chứng

Kiểm tra độ lặp lại (repeatability) của góc: chụp cùng một vật 5 lần, vật nằm gần **180°**, chỉ rung ±0.4°.
`goc_trung_binh()` báo trung bình **≈ 0°** hoặc vài chục độ, và `do_lech_chuan_goc()` báo độ lệch chuẩn
**≈ 180°**. Với vật nằm quanh 0° hay 45° thì mọi thứ đúng, nên test "thường" không bắt được.
Trong nhà máy, lỗi này làm một trạm GR&R tốt bị đánh FAIL (hoặc tệ hơn: Fixture xoay ROI đi 180°).

Xem tận mắt:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi8\bt2_goc_trung_binh_ve_0\xem_trieu_chung.py
```

Kiểm tra lời giải:

```powershell
python -m pytest exercises\buoi8\bt2_goc_trung_binh_ve_0 -q
```

Sửa cả `goc_trung_binh` và `do_lech_chuan_goc` trong `goc_trung_binh.py`.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Trung bình cộng của 179° và −179° là bao nhiêu? Hai hướng đó trên mặt đồng hồ cách nhau bao nhiêu độ?
</details>

<details><summary>Tầng 2</summary>

Góc là đại lượng "tròn": 359° và 1° là hai hướng sát nhau. Đổi biểu diễn (về (−180, 180] hay [0, 360)) chỉ dời
chỗ đứt gãy đi nơi khác, không xóa được nó. Cần một cách lấy trung bình không phụ thuộc chỗ đứt gãy.
Còn độ lệch chuẩn: hiệu (a − trung bình) cũng là một góc, cũng phải xử lý như góc.
</details>

<details><summary>Tầng 3</summary>

Coi mỗi góc là một vector đơn vị (cos a, sin a), cộng các vector lại, góc của vector tổng là góc trung bình:
`atan2(mean(sin a), mean(cos a))` (trung bình tròn, circular mean). Hiệu góc thì quấn về (−180, 180] trước
khi bình phương: `(d + 180) % 360 − 180`.
</details>
