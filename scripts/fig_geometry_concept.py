"""Sơ đồ khái niệm buổi 25 (dựng đường, vòng tròn, giao điểm) → docs/images/geometry_concept.png

    python scripts/fig_geometry_concept.py [file_ra]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
BUILT, SEEN, BAD, K, D = "#8A3FD1", "#00796B", "#C0392B", "#222222", "#5B6270"
fig, ax = plt.subplots(figsize=(20, 9.4))
fig.patch.set_facecolor("#F5F4EF")
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 200), ylim=(0, 94), aspect="equal")
ax.axis("off")


def panel(x, w, title):
    ax.add_patch(FancyBboxPatch((x, 4), w, 76, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec="#C9C5B8", lw=1.6))
    ax.text(x, 84, title, weight="bold", fontsize=16, va="center", color=K)


def note(x, y, t, c=D, **k):
    ax.text(x, y, t, color=c, va="center", linespacing=1.5, **{"ha": "center", "fontsize": 12.5, **k})


def line(p, q, c, lw=2.6, ls="-"):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=c, lw=lw, ls=ls, solid_capstyle="round")


def dot(p, c, r=.95):
    ax.add_patch(Circle(p, r, fc=c, ec="white", lw=1.2, zorder=5))


ax.text(3, 90, "Xanh = đo được trên ảnh      ", color=SEEN, weight="bold", fontsize=14, va="center")
ax.text(47, 90, "Tím = dựng ra từ số đo", color=BUILT, weight="bold", fontsize=14, va="center")

panel(3, 62, "1. IntersectLineLine: góc của tấm")
t = np.linspace(np.pi / 2, np.pi, 30)
cx, cy, r = 27, 57, 9                                   # góc bo tròn: chỗ hai cạnh gặp nhau không có trên ảnh
ax.fill(np.r_[60, 60, cx, cx + r * np.cos(t), cx - r], np.r_[34, cy + r, cy + r, cy + r * np.sin(t), 34], color="#E7E5DD")
line((30, cy + r), (60, cy + r), SEEN, 4)
line((cx - r, 54), (cx - r, 34), SEEN, 4)
line((30, cy + r), (12, cy + r), BUILT, 2.2, "--")
line((cx - r, 54), (cx - r, 73), BUILT, 2.2, "--")
dot((cx - r, cy + r), BUILT, 1.3)
note(45, 70, "cạnh trên (LineFinder)", SEEN)
note(21, 38, "cạnh trái\n(LineFinder)", SEEN, ha="left")
note(39, 52, "Góc bo tròn:\ngiao điểm KHÔNG có trên ảnh,\nchỉ tính ra được", K)
note(34, 25, "Góc gặp nhau θ quyết định sai số", K, weight="bold")
note(34, 18, "hai đường lệch cỡ 1 px  →  điểm lệch cỡ √2 / sin θ px\n90°: 1.4 px        30°: 2.8 px        5°: 16 px, nhỏ hơn 5° → LỖI")

panel(69, 62, "2. CreateLine: đường nối, trục giữa")
ax.add_patch(FancyBboxPatch((78, 38), 44, 32, boxstyle="round,pad=0,rounding_size=2", fc="#E7E5DD", ec="none"))
line((78, 70), (122, 70), SEEN, 4)
A, B, C = (87, 46), (113, 46), (100, 54)
line((72, 46), (128, 46), BUILT)
line((100, 76), (100, 33.5), BUILT)
for p in (A, B):
    ax.add_patch(Circle(p, 3.2, fc="#3A3A3A", ec=SEEN, lw=2.6))
    dot(p, SEEN, .8)
dot(C, BUILT, 1.2)
ax.plot([100, 102, 102], [68, 68, 70], color=K, lw=1.4)
note(90, 73.5, "cạnh trên", SEEN)
note(102, 57, "tâm tấm", BUILT, ha="left")
note(100, 25, "Qua hai điểm:  đường nối hai lỗ", K, weight="bold")
note(100, 20, "Qua một điểm + 90° so với cạnh trên:  trục giữa", K, weight="bold")
note(100, 12, "Hai đường gặp nhau ở đâu thì đó là giữa hai lỗ,\nso với tâm tấm là biết lỗ có khoan đúng giữa không.")

panel(135, 62, "3. CreateCircle: từ tâm, hoặc qua ba điểm")
ax.add_patch(Circle((150, 57), 6, fc="#3A3A3A", ec=SEEN, lw=2.6))
ax.add_patch(Circle((150, 57), 10, fc="none", ec=BUILT, lw=2.6))
dot((150, 57), SEEN, .9)
line((150, 57), (157.07, 64.07), BUILT, 1.8)
note(150, 73, "Tâm + bán kính", K, weight="bold")
note(150, 40, "tâm = lỗ đo được\nR gõ vào, hoặc lấy\n1.5 × bán kính lỗ", D)
o, R = (181, 57), 11
ax.add_patch(Circle(o, R, fc="none", ec=BUILT, lw=2.6))
for a in (90, 210, 330):
    dot((o[0] + R * np.cos(np.radians(a)), o[1] + R * np.sin(np.radians(a))), SEEN, 1.2)
dot(o, BUILT, 1.2)
note(181, 73, "Qua ba điểm", K, weight="bold")
note(181, 40, "tâm không có trên ảnh\nvẫn tìm được\n(tâm tấm từ ba góc)", D)
note(166, 25, "Ba điểm phải trải đều quanh vòng", K, weight="bold")
note(166, 18, "cách đều 120°: tâm lệch cỡ 1.2 × sai số của điểm\ndồn trong cung 30°: hơn 20 lần → LỖI")
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs" / "images" / "geometry_concept.png"
fig.savefig(out, dpi=100)
