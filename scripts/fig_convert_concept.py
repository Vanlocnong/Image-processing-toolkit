"""Sơ đồ khái niệm buổi 26 (ảnh Bayer, RAW ↔ ảnh xám) → docs/images/convert_concept.png

    python scripts/fig_convert_concept.py [file_ra]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
K, D, ACC = "#222222", "#5B6270", "#8A3FD1"
FILL = {"R": "#E9A79B", "G": "#A9D6A5", "B": "#A3BFE8"}
fig, ax = plt.subplots(figsize=(20, 11))
fig.patch.set_facecolor("#F5F4EF")
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 200), ylim=(0, 110), aspect="equal")
ax.axis("off")


def panel(x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec="#C9C5B8", lw=1.2))
    ax.text(x + 3, y + h - 4.5, title, fontsize=16, weight="bold", color=K, va="center")


def note(x, y, t, c=D, **k):
    ax.text(x, y, t, color=c, va="center", linespacing=1.5, **{"ha": "center", "fontsize": 13, **k})


def cells(x, y, rows, s, pattern, cell=2):
    """Lưới màu theo kiểu Bayer, hàng đầu ở trên."""
    for r in range(rows):
        for c in range(rows):
            ch = pattern[(r % 2) * 2 + c % 2]
            ax.add_patch(Rectangle((x + c * s, y + (rows - 1 - r) * s), s, s, fc=FILL[ch], ec="white", lw=1.5))
            ax.text(x + (c + .5) * s, y + (rows - .5 - r) * s, ch, ha="center", va="center", color=K, fontsize=12, weight="bold")
    ax.add_patch(Rectangle((x, y + (rows - cell) * s), cell * s, cell * s, fc="none", ec=K, lw=3))


panel(3, 58, 92, 49, "1. Mỗi pixel chỉ thấy MỘT màu")
cells(9, 64, 6, 5.2, "RGGB")
note(66, 92, "Khung đen = 2 × 2 pixel góc trên trái.\nĐọc trái → phải, trên → dưới: R G G B", K)
for i, p in enumerate(("RGGB", "BGGR", "GBRG", "GRBG")):
    cells(47 + i * 12, 73, 2, 4.4, p)
    note(51.4 + i * 12, 69.5, p, K, weight="bold")
note(68, 63, "Bốn kiểu chỉ khác nhau ở chỗ bắt đầu")

panel(99, 58, 98, 49, "2. Nhầm là ảnh xám thì vật phẳng thành bàn cờ")
vals = {"R": 103, "G": 165, "B": 118}
for k, (x, title) in enumerate(((106, "tấm xám phẳng, đọc thẳng"), (157, "sau khi đổi"))):
    for r in range(4):
        for c in range(4):
            v = vals["RGGB"[(r % 2) * 2 + c % 2]] if k == 0 else 165
            ax.add_patch(Rectangle((x + c * 7.4, 66 + (3 - r) * 7.4), 7.4, 7.4, fc=str(v / 255), ec="none"))
            ax.text(x + (c + .5) * 7.4, 66 + (3.5 - r) * 7.4, str(v), ha="center", va="center", fontsize=12, color="white" if v < 110 else "black")
    note(x + 14.8, 62, title, K)
ax.add_patch(FancyArrowPatch((138, 81), (154, 81), arrowstyle="-|>", mutation_scale=26, color=ACC, lw=3))
note(146, 88, "đỏ × 1.6\nlam × 1.4", ACC)

panel(3, 4, 194, 50, "3. Các bước, và chiều ngược lại")
steps = (("file .raw + .json", "đọc byte theo\nrộng, cao, số bit"), ("trừ mức đen", "pixel tối không\nbằng 0"), ("× cân bằng trắng", "ba kênh bằng nhau\ntrên vật xám"),
         ("nội suy theo cạnh", "điền hai màu còn thiếu,\nđi dọc cạnh,\nkhông cắt ngang"), ("ảnh xám", "0.299 R + 0.587 G\n+ 0.114 B"))
for i, (a, b) in enumerate(steps):
    x = 8 + i * 38
    ax.add_patch(FancyBboxPatch((x, 24), 30, 19, boxstyle="round,pad=0,rounding_size=1.2", fc="#F1EAF9", ec=ACC, lw=1.6))
    note(x + 15, 39.5, a, K, weight="bold")
    note(x + 15, 31, b, fontsize=12.5)
    if i:
        ax.add_patch(FancyArrowPatch((x - 7.6, 33.5), (x - .6, 33.5), arrowstyle="-|>", mutation_scale=22, color=ACC, lw=2.6))
ax.add_patch(FancyArrowPatch((175, 23), (23, 23), connectionstyle="arc3,rad=-0.07", arrowstyle="-|>", mutation_scale=22, color=D, lw=2.2, ls="--"))
note(100, 9.5, "Chiều ngược: chia cân bằng trắng, cộng mức đen, ghi .raw + .json.  Màu gốc KHÔNG lấy lại được, vì ảnh xám không còn giữ nó.", K, bbox=dict(fc="white", ec="none", pad=3))
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs" / "images" / "convert_concept.png"
fig.savefig(out, dpi=100)
