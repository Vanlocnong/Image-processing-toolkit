"""Vẽ icon của viewer (khung ROI + cạnh + điểm đo). Chạy: python dong_goi/make_icon.py"""
from pathlib import Path

from PIL import Image, ImageDraw

S = 1024
im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
d.rounded_rectangle([32, 32, S - 32, S - 32], 190, fill="#16202B")
d.rectangle([512, 250, 790, 774], fill="#C9D3DC")                       # vật sáng, cạnh trái ở x = 512
d.rectangle([232, 372, 830, 652], outline="#F0A030", width=36)          # ROI Caliper cắt ngang cạnh
d.line([512, 180, 512, 844], fill="#35C46A", width=44)                  # cạnh tìm được
d.ellipse([442, 442, 582, 582], fill="#35C46A", outline="#16202B", width=22)
out = Path(__file__).resolve().parents[1] / "vision_toolkit" / "gui" / "vision_viewer.ico"
im.save(out, sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
print(out)
