# Thử thách 1 — Chạy riêng thì đúng, import vào thì sai (mức: nhỏ)

## Triệu chứng

`do_be_rong.py` là một module nhỏ đo bề rộng thanh sáng trên profile 1D. Chạy riêng nó thì demo đo
đúng 40.000 px. Nhưng script trạm đo `kiem_tra_san_pham.py` import đúng hàm đó, đo một thanh cũng rộng
40 px trên ảnh sáng bình thường, lại báo **43.1 px → FAIL**. Trên màn hình trạm đo còn hiện một dòng
`[demo] ...` không ai gọi.

Xem tận mắt:

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
cd exercises\buoi9\bt1_chay_rieng_thi_dung
python do_be_rong.py            # chạy riêng: đúng
python kiem_tra_san_pham.py     # import vào: sai, kèm dòng [demo] lạ
cd ..\..\..
```

Kiểm tra lời giải (từ thư mục dự án):

```powershell
python -m pytest exercises\buoi9\bt1_chay_rieng_thi_dung -q
```

Chỉ sửa `do_be_rong.py`. Hàm `do_be_rong` và phần demo (ảnh tối, ngưỡng 60) phải giữ nguyên tác dụng khi
chạy riêng.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Dòng `[demo]` lạ là manh mối. Khi Python gặp `from do_be_rong import ...`, nó làm gì với file
`do_be_rong.py`? Chỉ lấy hàm, hay chạy từ dòng đầu đến dòng cuối?
</details>

<details><summary>Tầng 2</summary>

Import = chạy toàn bộ file một lần, từ trên xuống. Phần demo nằm ở cuối file, không thụt vào trong
điều kiện nào, nên nó chạy cả khi bị import. Nó gán lại biến toàn cục `NGUONG`. Hàm `do_be_rong` đọc
`NGUONG` lúc nào: lúc định nghĩa hàm, hay lúc được GỌI?
</details>

<details><summary>Tầng 3</summary>

Khi chạy riêng, Python đặt `__name__ = "__main__"`; khi bị import, `__name__ = "do_be_rong"`. Đặt phần demo
dưới `if __name__ == "__main__":`. Xem `vision_toolkit/__main__.py` và cuối các file trong `scripts/`
để thấy cùng một cách làm.
</details>
