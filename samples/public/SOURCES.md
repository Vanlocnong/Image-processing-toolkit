# Ảnh thật công khai dùng để kiểm chứng (buổi 7)

Lấy nguyên bản (không chỉnh sửa) từ bộ dữ liệu mẫu đi kèm scikit-image 0.26 (`skimage.data`).
Không dùng ảnh/dữ liệu của công ty nào.

| File | Nội dung | Nguồn và giấy phép (theo docstring của skimage.data) |
|---|---|---|
| `camera.png` | 512×512, người cầm máy quay, chân máy, tòa nhà | Ảnh của Lav Varshney, CC0 (không hạn chế bản quyền) |
| `coins.png` | 384×303, 24 đồng xu Hy Lạp trên nền xám không đều | Brooklyn Museum Collection, "no known copyright restrictions" |

Ảnh thật không có ground truth vị trí tuyệt đối. Cách kiểm chứng (xem `scripts/validate_public.py`):
dịch ảnh một lượng lẻ biết trước bằng pha Fourier (`tests.synthetic.fourier_shift`), thêm nhiễu,
rồi so lượng dịch tool đo được với lượng dịch thật; và đo độ lặp lại khi chỉ nhiễu thay đổi.
