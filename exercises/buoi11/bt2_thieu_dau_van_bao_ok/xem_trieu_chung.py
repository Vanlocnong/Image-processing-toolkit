"""Ba ảnh nối tiếp nhau trên dây chuyền: một ảnh tốt, rồi hai tấm bị THIẾU dấu định vị F."""
from chung import anh, tao_do_ranh   # noqa: I001  (chung.py tự thêm đường dẫn)
from do_ranh_mini import DoRanh

print("Lần lượt như trên dây chuyền:")
d = tao_do_ranh(DoRanh)
for ten in ("tot_xoay_12", "thieu_dau_F_cung_tu_the", "thieu_dau_F_xoay_30"):
    kq = d.chay(anh(ten))
    w = f"{kq['width']:.3f} px" if kq["width"] is not None else "—"
    print(f"  {ten:26s} ok = {kq['ok']!s:5s}  bề rộng = {w:10s} {kq['ly_do']}")

print("\nMáy vừa bật, ảnh đầu tiên đã thiếu dấu F:")
d = tao_do_ranh(DoRanh)
kq = d.chay(anh("thieu_dau_F_xoay_30"))
print(f"  ok = {kq['ok']}  bề rộng = {kq['width']}  {kq['ly_do']}")
