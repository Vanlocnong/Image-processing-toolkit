"""Buổi 24 — đọc mã và đọc chữ đáng tin tới đâu? Ảnh giả lập, hai câu hỏi:

1. MÃ: ô mã nhỏ tới mấy pixel thì còn đọc được, và mục "Cố đọc mã khó" (phóng to, làm nét, xoay) thêm được gì? Đọc SAI bao nhiêu lần?
2. CHỮ: dạy mỗi ký tự một mẫu hay ba mẫu lệch nhau phần lẻ pixel? Chữ cao 14 và 18 px, năm kiểu ảnh.

Với cả hai, đọc SAI nguy hiểm hơn KHÔNG ĐỌC ĐƯỢC rất nhiều: không đọc được thì hàng bị loại ra xem lại, đọc sai thì hàng sai đi tiếp.

Chạy:  python scripts/validate_code_ocr.py          (dưới 1 phút; ảnh ra output/validate/buoi24_ma_va_chu.png)
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.synthetic import code_modules                         # noqa: E402
from vision_toolkit.core import RectROI                          # noqa: E402
from vision_toolkit.tools import CodeReaderTool, OcrTool         # noqa: E402

OUT = ROOT / "output" / "validate"
KINDS = {"DataMatrix": "Data Matrix", "QRCode": "QR", "Code128": "Code 128"}
PIXELS = (1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0)
N_CODE = 24
SERIAL = "VT24A00187"
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-/."
CONDITIONS = {"tốt": {}, "mờ": {"blur": 1.3}, "nhiễu": {"noise": 10}, "sáng lệch": {"grad": 0.8}, "nhạt": {"ink": 150, "noise": 4}}
FONTS = ("DejaVuSans", "DejaVuSansMono")
LINES, LENGTH = 25, 12


def code_image(kind: str, px: float, angle: float, rng, size=480) -> np.ndarray:
    m = code_modules(SERIAL, kind)
    m = np.repeat(m[:1], 24, 0) if kind == "Code128" else m
    k, (h, w) = 3, m.shape
    y, x = (np.mgrid[0:size * k, 0:size * k] + 0.5) / k - size / 2 + rng.random(2)[:, None, None]
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    u, v = np.floor((x * c + y * s) / px + w / 2).astype(int), np.floor((-x * s + y * c) / px + h / 2).astype(int)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ink = np.zeros(u.shape)
    ink[ok] = m[v[ok], u[ok]]
    ink = cv2.GaussianBlur(ink.reshape(size, k, size, k).mean((1, 3)), (0, 0), 0.7)
    return np.clip(205 - 160 * ink + rng.normal(0, 3, ink.shape), 0, 255).astype(np.uint8)


def code_case(task):
    """(loại mã, px/ô) → số lần đọc đúng khi tắt / bật Cố đọc mã khó, và số lần đọc sai."""
    cv2.setNumThreads(1)
    kind, px = task
    rng = np.random.default_rng(int(px * 100))
    good, wrong = [0, 0], 0
    for i in range(N_CODE):
        img = code_image(kind, px, i * 15 + 3, rng)
        for j, robust in enumerate((False, True)):
            text = CodeReaderTool(robust=robust).run(img)["text"]
            good[j] += text == SERIAL
            wrong += text not in ("", SERIAL)
    return kind, px, good, wrong


def text_image(text: str, font: str, height: int, sub=(0.0, 0.0), blur=0.7, noise=3, grad=0.0, ink=50, back=190, rng=None) -> np.ndarray:
    from matplotlib import get_data_path
    from PIL import Image, ImageDraw, ImageFont
    k = 4
    f = ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / f"{font}.ttf"), int(height * k / 0.73))
    w, h = int(f.getlength(text) / k + 40), int(height * 2.2)
    im = Image.new("L", (w * k, h * k), 0)
    ImageDraw.Draw(im).text(((20 + sub[0]) * k, (h * 0.5 + sub[1]) * k), text, font=f, fill=255, anchor="lm")
    a = cv2.GaussianBlur(np.asarray(im, float).reshape(h, k, w, k).mean((1, 3)) / 255, (0, 0), blur)
    g = (back - (back - ink) * a) * (1 + grad * np.linspace(-0.5, 0.5, w))[None]
    return np.clip(g + rng.normal(0, noise, g.shape), 0, 255).astype(np.uint8)


def text_case(task):
    """(font, cỡ, số mẫu mỗi ký tự, kiểu ảnh) → số ký tự đúng, ?, sai, và số dòng tách sai số ký tự."""
    cv2.setNumThreads(1)
    font, height, samples, cond = task
    rng = np.random.default_rng(height * 10 + samples + len(font) * 1000)
    roi = lambda im: RectROI(1, 1, im.shape[1] - 2, im.shape[0] - 2)          # noqa: E731
    glyphs = ()
    for k in range(samples):
        im = text_image(" ".join(CHARS), font, height, (k * 0.5, k * 0.5), rng=rng)
        glyphs = OcrTool(glyphs).teach(im, roi(im), CHARS)
    tool = OcrTool(glyphs)
    n = np.zeros(4, int)
    for _ in range(LINES):
        text = "".join(rng.choice(list(CHARS), LENGTH))
        im = text_image(" ".join(text), font, height, tuple(rng.random(2)), rng=rng, **CONDITIONS[cond])
        r = tool.run(im, roi(im))
        if r["count"] != LENGTH:
            n[3] += 1
            continue
        got = r["text"]
        n[:3] += (sum(a == b for a, b in zip(got, text)), got.count("?"), sum(a not in ("?", b) for a, b in zip(got, text)))
    return task, n


def figure(codes, texts, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, aqua, ink, soft = "#2a78d6", "#1baf7a", "#222222", "#6B7280"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": ink, "axes.edgecolor": "#C9C5B8", "xtick.color": soft, "ytick.color": soft})
    fig, ax = plt.subplots(2, 3, figsize=(14, 8.4), sharey="row", gridspec_kw={"hspace": 0.5, "wspace": 0.08})
    for a, (kind, name) in zip(ax[0], KINDS.items()):
        for j, (c, lab) in enumerate(((soft, "tắt Cố đọc mã khó"), (blue, "bật Cố đọc mã khó"))):
            a.plot(PIXELS, [100 * codes[kind, p][j] / N_CODE for p in PIXELS], "-o", color=c, lw=2, ms=7, label=lab)
        a.set(title=f"Mã {name}", xlabel="px mỗi ô mã (vạch hẹp nhất)", ylim=(-5, 105))
    ax[0, 0].set_ylabel("% ảnh đọc đúng")
    ax[0, 0].legend(frameon=False, loc="lower right")
    for a, (title, i) in zip(ax[1], (("Không chắc, ghi “?”", 1), ("Đọc SAI", 2), ("Dòng tách sai số ký tự", 3))):
        for j, (s, c) in enumerate(((1, soft), (3, aqua))):
            v = []
            for cond in CONDITIONS:
                tot = sum(texts[f, h, s, cond] for f in FONTS for h in (14, 18))
                v.append(100 * tot[i] / (tot[:3].sum() if i < 3 else 4 * LINES))
            x = np.arange(len(v)) + (j - 0.5) * 0.38
            a.bar(x, v, 0.34, color=c, label=f"{s} mẫu mỗi ký tự")
            for xx, vv in zip(x, v):
                a.text(xx, vv + 0.4, f"{vv:.1f}" if vv else "0", ha="center", fontsize=9)
        a.set_xticks(range(len(CONDITIONS)), list(CONDITIONS))
        a.set_title(f"Chữ in: {title}")
        a.margins(y=0.12)
    ax[1, 0].set_ylabel("%")
    ax[1, 0].legend(frameon=False, loc="upper right")
    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#EEEBE2")
        a.set_axisbelow(True)
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    text_tasks = [(f, h, s, c) for f in FONTS for h in (14, 18) for s in (1, 3) for c in CONDITIONS]
    with ProcessPoolExecutor(min(os.cpu_count() or 1, 8)) as ex:
        a = ex.map(code_case, [(k, p) for k in KINDS for p in PIXELS])
        b = ex.map(text_case, text_tasks)
        rows, texts = list(a), dict(b)
    codes = {(k, p): g for k, p, g, _ in rows}
    print(f"1. MÃ, {N_CODE} góc mỗi ô: số ảnh đọc đúng, tắt → bật Cố đọc mã khó")
    for k in KINDS:
        print(f"   {k:<11}" + "  ".join(f"{p:g} px: {codes[k, p][0]}→{codes[k, p][1]}" for p in PIXELS))
    print(f"   Đọc SAI: {sum(r[3] for r in rows)} / {2 * N_CODE * len(rows)} lần chạy")
    print("2. CHỮ: đúng / ? / SAI (dòng tách sai số ký tự)")
    for f in FONTS:
        for h in (14, 18):
            for s in (1, 3):
                print(f"   {f:<15}{h} px, {s} mẫu   " + "   ".join(f"{c}: {n[0]}/{n[1]}/{n[2]} ({n[3]})" for c in CONDITIONS for n in [texts[f, h, s, c]]))
    figure(codes, texts, OUT / "buoi24_ma_va_chu.png")
    print(f"{time.perf_counter() - t0:.0f} s. Hình: {OUT / 'buoi24_ma_va_chu.png'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
