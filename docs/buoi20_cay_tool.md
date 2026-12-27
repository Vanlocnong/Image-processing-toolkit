# Buổi 20: hiện job thành cây tool

![Từ tên bước tới đầu nối có kiểu và dây](images/job_tree_concept.png)

## 1. Bài toán

Tới buổi 19, "bước sau dùng kết quả bước trước" chỉ là tên bước ghi trong file job. Máy hiểu, còn người phải tự nhớ bước nào lấy gì của bước nào. Job 15 bước có 25 mối
nối như vậy.

Từ buổi này, khung Pipeline hiện job như cây tool của VisionPro: mỗi bước một nút, dưới nút là đầu vào (mũi tên tím) và đầu ra (mũi tên xanh), dây nối ở bên phải.
Đây là phần xem. Thêm, xóa, đổi thứ tự tool và kéo dây là buổi 21.

![Cây tool, đang chọn lo_trai](images/buoi20/b2_chon_lo_trai.png)

## 2. Ba khái niệm

**Đầu nối (terminal) có kiểu.** Mỗi tool khai báo nó cho ra những gì và mỗi thứ thuộc kiểu nào. Tâm lỗ là *điểm*, cạnh là *đường thẳng*, `width` là *số*.

**Dây nối (link).** Một dây đi từ một đầu ra tới một đầu vào. Pipeline chạy từ trên xuống và chỉ cho tham chiếu ngược lên, nên dây luôn đi từ trên xuống và không thể có vòng lặp.

**Đồ thị (graph).** Tập các bước cộng các dây. Hàm `job_graph(pipeline)` dịch Pipeline thành đồ thị mỗi lần cần vẽ.

## 3. Vì sao đầu nối cần có kiểu

Đo góc giữa một lỗ tròn và một cạnh là vô nghĩa, vì lỗ tròn không có hướng. Trước đây chỉ biết điều này khi chạy ảnh và Gauge báo lỗi. Có kiểu thì trả lời được
"nối được không" trước khi chạy. Luật nằm trọn trong bảng `ACCEPTS` của `core/terminals.py`:

| Đầu vào cần | Nhận đầu ra kiểu |
|---|---|
| điểm | điểm, tư thế, đường thẳng (hai kiểu sau có chứa một điểm) |
| đường thẳng | chỉ đường thẳng: từ một điểm không suy ra được góc |
| tư thế (Fixture 1 nguồn) | tư thế, điểm, đường thẳng. Nguồn là điểm thì Fixture chỉ bù được vị trí |
| số, phép dời T, ảnh, px → mm | đúng kiểu đó |

Dây sai kiểu vẽ nét đứt màu đỏ. Có test thử 30 cặp nguồn cho mỗi kiểu đo hai nguồn (khoảng cách, điểm tới đường, góc): dây báo hợp kiểu khi và chỉ khi Gauge đo được thật.

## 4. Lựa chọn và đánh đổi

| Vấn đề | Cách khác | Đã chọn | Vì sao và cái giá |
|---|---|---|---|
| Đồ thị lưu ở đâu | Lưu danh sách dây riêng trong file job | Dịch từ Pipeline mỗi lần vẽ | Hình không thể lệch với thứ thực sự chạy, file job cũ dùng được ngay. Mỗi lần vẽ phải dịch lại |
| Kiểu hiển thị | Sơ đồ khối tự do (kéo hộp trên nền trống) | Cây dọc như VisionPro | Thứ tự chạy đọc được từ trên xuống, giá trị nằm ngay cạnh tên. Job dài thì phải cuộn |
| Số đầu ra hiện ra | Mọi trường mà tool trả về | Vài đầu ra chính, khai báo trong tool | Cây đọc được. Gauge đo trường ngoài danh sách thì trường đó tự hiện thêm |
| Dây sai kiểu | Từ chối mở job | Vẽ đỏ, vẫn chạy và báo lỗi như trước | Job cũ không bị khóa. Chặn lúc kéo dây để sang buổi 21 |

**Xếp dây thế nào để không rối.** Mọi dây từ cùng một đầu ra dùng chung một đường dọc. Hai đường dọc chỉ nằm chung làn khi khoảng hàng của chúng không chạm nhau. Đường ngắn
nằm sát chữ, dây ảnh đậm nằm ngoài cùng. Mọi làn đều nằm bên phải dòng chữ dài nhất, nên dây không đè lên chữ. Dây ngang vẫn cắt qua dây dọc, chỗ cắt không phải chỗ nối: chỗ
nối luôn là góc vuông.

## 5. Đọc cây

| Ký hiệu | Nghĩa |
|---|---|
| chấm xanh / đỏ / xám cạnh tên | OK / KHÔNG ĐẠT hoặc LỖI / BỎ QUA (kèm chữ, trừ khi OK) |
| `—` cạnh đầu ra | lần chạy này không có giá trị |
| "đứng yên theo ảnh" ở *Dời ROI theo* | bước này không dùng Fixture |
| "chưa nối", "sai kiểu" màu đỏ | bước này sẽ báo lỗi khi chạy |

Số cạnh *Phép dời T* là vật đã dời (x, y) và xoay bao nhiêu so với lúc train, tính tại điểm mốc.

## 6. Thay đổi trong code

| | File | Nội dung |
|---|---|---|
| Thêm | `core/terminals.py` | `Terminal`, `Node`, `Link`, `Graph`, `ACCEPTS`, `can_connect`, `job_graph`, `read_output` |
| Thêm | `gui/job_tree.py` | `JobTree` (cây + vẽ dây), `assign_lanes` (xếp làn), `format_value` |
| Thêm | `tests/test_job_tree.py`, `scripts/capture_buoi20.py` | 32 test; script chạy và chụp các bước review |
| Sửa | `core/tool.py` | `Tool.OUTPUTS`, `Tool.outputs()`, `ResultTool.source_terminals()` |
| Sửa | 7 file trong `tools/` | khai báo đầu ra; Gauge khai báo thêm đầu vào theo kiểu đo. Thuật toán không đổi |
| Sửa | `gui/viewer.py` | khung Pipeline có hai tab "Cây tool" và "Bảng kết quả", chọn ở tab nào thì tab kia theo |
| Sửa | `gui/self_test.py` | bản .exe tự kiểm tra thêm cây tool |
| Sửa lỗi | `gui/viewer.py` | mở job khác thì bỏ viền trắng của bước đang chọn ở job trước (trước đây còn sót) |

## 7. Hướng dẫn review trên viewer

```powershell
cd D:\4.project\VisionToolkit                    # vào thư mục dự án
.\.venv\Scripts\Activate.ps1                     # bật môi trường ảo: "python" là Python của dự án
git fetch origin                                 # tải thông tin commit mới, chưa đổi file nào
git switch claude/project-thread-ufq5l5          # sang nhánh buổi 20 (sau khi merge: git switch main)
git pull                                         # cập nhật nhánh lên bản mới nhất
python -m pytest -q                              # chạy test, mong đợi 635 passed, vài phút
python -m vision_toolkit.gui.viewer              # mở viewer
```

1. **Mở job.** Ctrl+Shift+P, mở `buoi12_do_luong.json`. Tab "Cây tool" hiện từ *Ảnh vào* xuống tới `g_song_song`, kết luận ĐẠT.
2. **Lần theo một số đo.** Bấm dòng `r` dưới `lo_trai`: chỉ còn một dây đậm, đi xuống `g_r_trai`. Bấm dòng *Tâm*: ba dây đậm, tới `fx_2lo`, `g_kc_2lo`, `g_lo_trai_canh`.
3. **Xem một bước.** Bấm dòng tên `lo_trai`: mọi dây vào và ra đậm lên, nhãn trên ảnh có viền trắng, bảng chi tiết hiện bên phải.
4. **Ảnh lỗi.** File ▸ Ảnh mẫu ▸ Tấm chi tiết ▸ `loi_ranh_27.png`. Dòng `g_rong_ranh` hiện chấm đỏ KHÔNG ĐẠT. Bấm đúp vào đó: mở hộp thoại dung sai. Bấm Cancel.
5. **Lỗi dây chuyền.** Mở `loi_mat_dau_F.png`: `dinh_vi` không thấy mẫu, `fx_mau` LỖI, các bước dùng nó BỎ QUA. Lần theo dây *Phép dời T* là thấy vì sao.
6. **Gọn cây.** Tích "Chỉ hiện đầu nối có dây", rồi thử "Gập hết" và "Mở hết".
7. **Job đo mm.** Mở `buoi19_do_mm_ca_thu_muc.json`: có thêm nút *Hiệu chuẩn*, dây *px → mm* đi tới cả sáu Gauge.

![Lỗi dây chuyền nhìn trên cây](images/buoi20/b4_loi_day_chuyen.png)

## 8. Chưa kiểm chứng

- Ảnh trên chụp trên Linux. `python scripts\capture_buoi20.py` tự chạy và chụp các bước trên máy bạn. Chữ Windows rộng hơn thì khung cây có thể có thanh kéo ngang.
- Màu cho nền tối đã xem thử trên Linux, chưa xem trên Windows thật.
- Job mẫu dài nhất có 15 bước. Job vài chục bước vẫn vẽ được nhưng chưa thử độ dễ đọc.
