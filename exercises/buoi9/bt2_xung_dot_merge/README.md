# Thử thách 2 — Gỡ xung đột merge (mức: vừa)

Bài này không sửa code Python mà tập một việc chắc chắn sẽ gặp: **hai người sửa cùng một dòng**.
Mọi thứ diễn ra trong một repo NHÁP `repo_nhap/` do script tạo ra, không đụng tới repo VisionToolkit thật
(thư mục này đã nằm trong `.gitignore`).

## Tình huống

File `cau_hinh_job.py` chứa tham số một job đo chốt:

```python
CALIPER = dict(nguong_canh=20, sigma=1.0, so_canh=2)
```

- Đồng nghiệp A (nhánh `tang-nguong`): ảnh lô mới nhiễu, đổi `nguong_canh` 20 → 35, thêm file `GHI_CHU.txt`.
- Đồng nghiệp B (nhánh `main`): ống kính mới cạnh mờ hơn, đổi `sigma` 1.0 → 1.5.

Cả hai đúng, và cả hai sửa **cùng một dòng**. Yêu cầu: trên `main`, gộp `tang-nguong` vào, giữ CẢ HAI
thay đổi.

## Làm

```powershell
cd D:\4.project\VisionToolkit
.\.venv\Scripts\Activate.ps1
python exercises\buoi9\bt2_xung_dot_merge\tao_repo_nhap.py   # tạo repo nháp (chạy lại = làm lại từ đầu)
cd exercises\buoi9\bt2_xung_dot_merge\repo_nhap
git log --oneline --graph --all     # xem 2 nhánh tách nhau từ commit đầu
git merge tang-nguong               # sẽ báo CONFLICT, đó là điều mong đợi
git status                          # file nào đang xung đột?
```

Mở `cau_hinh_job.py` bằng editor (VS Code có sẵn nút "Accept Current / Incoming / Both"), sửa cho đúng,
rồi:

```powershell
git add cau_hinh_job.py             # báo cho git: xung đột ở file này đã gỡ
git commit --no-edit                # tạo merge commit, dùng sẵn lời nhắn mặc định (không mở editor)
git log --oneline --graph --all     # hai nhánh đã nhập lại
cd ..\..\..\..                      # về thư mục dự án
python -m pytest exercises\buoi9\bt2_xung_dot_merge -q
```

Lỡ tay rối tung: `git merge --abort` (hủy merge đang dở, quay về trước lúc merge), hoặc chạy lại
`tao_repo_nhap.py`.

## Gợi ý (mở dần)

<details><summary>Tầng 1</summary>

Đọc khối giữa `<<<<<<< HEAD` và `=======`: đó là phiên bản của nhánh bạn ĐANG ĐỨNG (main). Khối giữa
`=======` và `>>>>>>> tang-nguong` là phiên bản của nhánh đang được gộp VÀO. Mỗi khối khác dòng gốc ở đâu?
</details>

<details><summary>Tầng 2</summary>

Nút "Accept Current" hay "Accept Incoming" đều chỉ giữ MỘT bên, nên mất thay đổi của người kia. Test
`test_giu_ca_hai_thay_doi` sẽ đỏ. Git không hiểu ý nghĩa tham số, nó chỉ thấy hai dòng khác nhau; người
hiểu job mới biết kết quả đúng là gì.
</details>

<details><summary>Tầng 3</summary>

Viết lại thành một dòng có cả hai: `nguong_canh=35, sigma=1.5`, xóa hết ba dòng dấu `<<<<<<<`, `=======`,
`>>>>>>>`. `GHI_CHU.txt` không xung đột (file chỉ một bên sửa) nên git đã tự gộp, không cần làm gì.
</details>
