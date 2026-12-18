"""Script "trạm đo": đo bề rộng thanh sáng ở ảnh sáng bình thường và so với dung sai.

Chạy:  python kiem_tra_san_pham.py
"""
from do_be_rong import do_be_rong, thanh_sang

DUNG_SAI = 0.05     # px

p = thanh_sang(toi=20, sang=236, trai=30.0, phai=70.0)      # nền 20, thanh 236 (giữa = 128), rộng thật 40 px
w = do_be_rong(p)
ket_qua = "PASS" if abs(w - 40.0) <= DUNG_SAI else "FAIL"
print(f"Bề rộng đo được: {w:.3f} px  →  {ket_qua}")
