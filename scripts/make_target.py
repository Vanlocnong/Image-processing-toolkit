"""Tạo tấm mẫu A4 để in: docs/tam_mau_a4.pdf (buổi 18). PDF vẽ bằng véc-tơ nên in ở độ phân giải nào cũng nét.

Chạy:  python scripts/make_target.py      (cần matplotlib)
In: khổ A4 nằm ngang, tỉ lệ 100 % ("Actual size"), KHÔNG chọn "Fit to page". In xong vẫn phải đo lại bằng thước.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vision_toolkit.calibration.target import A4_TARGET as T       # noqa: E402

W, H = 297.0, 210.0
O = (148.5 - (T.cols - 1) / 2 * T.pitch + T.origin[0] * T.pitch, 32.0 + T.origin[1] * T.pitch)      # chấm O trên giấy (mm)
SQUARES = [(52.0 + 38 * k, 170.0) for k in range(3)]     # ô vuông nghiêng 5° để đo MTF
CHECK = [(180.0, 170.0, 20.0), (222.0, 170.0, 30.0)]      # hình tròn kiểm chứng (x, y, đường kính)
SIDE, TILT = 24.0, 5.0


def main(out: Path = ROOT / "docs" / "tam_mau_a4.pdf") -> Path:
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, W), ylim=(H, 0))                       # 1 đơn vị = 1 mm, y hướng xuống như ảnh
    ax.axis("off")
    for i, j, d in T.dots():
        ax.add_patch(Circle((O[0] + i * T.pitch, O[1] + j * T.pitch), d / 2, fc="black", lw=0))
    t = np.deg2rad(TILT)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    for x, y in SQUARES:
        c = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * SIDE / 2
        ax.add_patch(Polygon(c @ R.T + (x, y), fc="black", lw=0))
    for x, y, d in CHECK:
        ax.add_patch(Circle((x, y), d / 2, fc="black", lw=0))
        ax.text(x, y + d / 2 + 5, f"Ø{d:g}", ha="center", va="center", fontsize=8)
    ax.text(148.5, 13, "Vision Toolkit · tấm mẫu hiệu chuẩn A4", ha="center", va="center", fontsize=11, weight="bold")
    ax.text(148.5, 20, f"In 100 %, không co giãn. Đo lại sau khi in: {T.cols - 1} bước ngang = {(T.cols - 1) * T.pitch:g} mm, "
            f"{T.rows - 1} bước dọc = {(T.rows - 1) * T.pitch:g} mm (mép trái tới mép trái, mép trên tới mép trên).",
            ha="center", va="center", fontsize=8)
    ax.text(148.5, 200, "Ngang thật: ______ mm    Dọc thật: ______ mm    Ø20 thật: ______ mm    Ø30 thật: ______ mm    Ngày in: ____________",
            ha="center", va="center", fontsize=8)
    fig.savefig(out, metadata={"Title": "Vision Toolkit: tấm mẫu hiệu chuẩn A4", "CreationDate": None})
    plt.close(fig)
    print(f"Đã ghi {out}")
    return out


if __name__ == "__main__":
    main()
