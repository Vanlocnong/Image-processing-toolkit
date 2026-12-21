"""Đo bề rộng vùng sáng trên một profile 1D (hàng pixel), bằng ngưỡng + nội suy tuyến tính.

Một module nhỏ: dùng được theo 2 cách
  - chạy riêng để xem demo:   python do_be_rong.py
  - import vào script khác:    from do_be_rong import do_be_rong
"""
import numpy as np

NGUONG = 128          # ngưỡng mặc định (mức xám) cho ảnh sáng bình thường


def do_be_rong(profile):
    """Bề rộng (px, subpixel) của đoạn có giá trị > NGUONG: cạnh lên đầu tiên đến cạnh xuống cuối cùng."""
    p = np.asarray(profile, dtype=np.float64)
    tren = p > NGUONG
    idx = np.flatnonzero(tren)
    if idx.size == 0:
        return 0.0
    i0, i1 = idx[0], idx[-1]
    # nội suy tuyến tính chỗ profile cắt ngưỡng, giữa pixel (i-1, i) và (i, i+1)
    trai = i0 - 1 + (NGUONG - p[i0 - 1]) / (p[i0] - p[i0 - 1])
    phai = i1 + (p[i1] - NGUONG) / (p[i1] - p[i1 + 1])
    return float(phai - trai)


def thanh_sang(n=100, trai=30.0, phai=70.0, toi=20.0, sang=230.0, do_mo=2.0):
    """Profile giả lập: thanh sáng từ `trai` đến `phai`, cạnh mờ dạng tanh. Bề rộng thật = phai − trai."""
    x = np.arange(n, dtype=np.float64)
    s = 0.5 * (np.tanh((x - trai) / do_mo) - np.tanh((x - phai) / do_mo))
    return toi + (sang - toi) * s


# ----- demo: thử với ảnh TỐI (đèn yếu), cần hạ ngưỡng -----
# LỜI GIẢI: import = chạy cả file. Đặt demo dưới `if __name__ == "__main__":` để nó chỉ chạy khi chạy riêng
# file này; khi bị import, NGUONG giữ nguyên 128.
if __name__ == "__main__":
    NGUONG = 60
    p_toi = thanh_sang(toi=10, sang=110)
    print(f"[demo] ảnh tối, ngưỡng {NGUONG}: bề rộng = {do_be_rong(p_toi):.3f} px (thật 40.000)")
