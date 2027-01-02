"""Ảnh tự sinh cho test: cạnh và thanh sáng ở vị trí lẻ bất kỳ, theo đúng thứ tự vật lý của camera.

    cạnh lý tưởng ─▶ ống kính làm mờ (PSF Gauss, liên tục) ─▶ pixel tích phân ─▶ nhiễu ─▶ làm tròn

Thứ tự này quan trọng. Nếu lấy mẫu pixel trước rồi mới GaussianBlur thì ảnh ở vị trí lẻ chỉ là
trộn tuyến tính của hai ảnh ở vị trí nguyên; với ảnh kiểu đó parabol 3 điểm cho sai số đúng bằng 0,
tức là test dễ hơn thực tế và giấu mất sai số hệ thống của thuật toán.

Pixel cột c phủ [c − 0.5, c + 0.5]. Tích phân tính bằng công thức nên vị trí cạnh chính xác.
"""
from __future__ import annotations

from math import erf, exp, pi, sqrt

import cv2
import numpy as np

DARK, LIGHT = 40, 200


def _right_of(edge: float, width: int, blur: float) -> np.ndarray:
    """Phần ánh sáng mỗi pixel nhận được từ nửa mặt phẳng sáng bên phải vị trí edge."""
    borders = np.arange(width + 1) - 0.5 - edge
    if blur == 0:
        integral = np.maximum(borders, 0)
    else:
        # Nguyên hàm của cạnh mờ Φ(u/blur) là blur·(z·Φ(z) + φ(z)), với z = u/blur.
        integral = np.array([blur * (z * 0.5 * (1 + erf(z / sqrt(2))) + exp(-z * z / 2) / sqrt(2 * pi))
                             for z in borders / blur])
    return np.diff(integral)


def _finish(light: np.ndarray, height: int, noise: float, seed: int, dtype) -> np.ndarray:
    img = np.tile(DARK + (LIGHT - DARK) * light, (height, 1))
    if noise > 0:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    if dtype == np.uint16:
        img = img * 256  # cùng cảnh, bước làm tròn nhỏ hơn 256 lần
    return np.clip(np.rint(img), 0, np.iinfo(dtype).max).astype(dtype)


def make_edge(edge_x: float, width=320, height=240, blur=1.0, noise=3.0, seed=0, dtype=np.uint8) -> np.ndarray:
    """Cạnh dọc tối→sáng tại edge_x. blur = sigma của PSF (px)."""
    return _finish(_right_of(edge_x, width, blur), height, noise, seed, dtype)


def make_bars(bars: list[tuple[float, float]], width=320, height=240, blur=1.0, noise=3.0, seed=0,
              dtype=np.uint8) -> np.ndarray:
    """Các thanh sáng dọc (trái, phải) trên nền tối."""
    light = sum(_right_of(a, width, blur) - _right_of(b, width, blur) for a, b in bars)
    return _finish(light, height, noise, seed, dtype)


# --- Cạnh / thanh nghiêng góc bất kỳ ---------------------------------------------------------
#
# Cạnh nghiêng không có công thức tích phân pixel gọn như cạnh dọc, nên làm số theo đúng thứ tự vật lý:
#   1. vẽ cảnh sắc nét trên lưới mịn gấp ss lần (pixel con bị cạnh cắt lấy theo tỉ lệ diện tích)
#   2. làm mờ PSF ở chính lưới mịn đó (σ = blur·ss pixel con)   ← mờ trước, như ống kính
#   3. gộp mỗi khối ss×ss thành 1 pixel (lấy trung bình)          ← rồi mới tích phân pixel
# Kiểm tra trong test: với góc 0 kết quả khớp công thức chính xác của make_edge tới < 0.02 mức xám.

SS = 8


def _render(coverage_fn, width: int, height: int, blur: float, ss: int = SS) -> np.ndarray:
    """coverage_fn(x, y, ss) → phần sáng (0..1) của pixel con tâm (x, y), tọa độ pixel gốc."""
    import cv2  # chỉ cần ở đây; giữ phần trên của file chạy được không có OpenCV

    yy, xx = np.mgrid[0:height * ss, 0:width * ss].astype(np.float64)
    fine = coverage_fn((xx + 0.5) / ss - 0.5, (yy + 0.5) / ss - 0.5, ss)
    if blur > 0:
        fine = cv2.GaussianBlur(fine, (0, 0), blur * ss, borderType=cv2.BORDER_REPLICATE)
    return fine.reshape(height, ss, width, ss).mean(axis=(1, 3))


def _band(d: np.ndarray, a: float, b: float, ss: int) -> np.ndarray:
    """Phần pixel con nằm trong dải a ≤ d ≤ b (d = khoảng cách có dấu, đơn vị px).

    Coi cạnh cắt pixel con như một dốc tuyến tính rộng 1/ss px: đúng tuyệt đối với cạnh song song
    trục, gần đúng (sai ≪ 1/ss²) với cạnh nghiêng, và sai số này bị bước làm mờ xóa gần hết.
    """
    return np.clip((d - a) * ss + 0.5, 0, 1) - np.clip((d - b) * ss + 0.5, 0, 1)


def make_slanted_bars(bars: list[tuple[float, float]], angle_deg: float, center=None, width=320, height=240,
                      blur=1.0, noise=3.0, seed=0, dtype=np.uint8) -> np.ndarray:
    """Các thanh sáng nghiêng trên nền tối.

    Đo dọc pháp tuyến n = (cos a, sin a), cùng quy ước góc với RotatedRectROI: d = (P − center)·n.
    Mỗi thanh (a, b) là dải a ≤ d ≤ b. Vì vậy RotatedRectROI(center, ..., angle_deg) quét đúng theo n
    và cạnh nằm ở pos = a và pos = b.
    """
    cx, cy = center if center is not None else ((width - 1) / 2, (height - 1) / 2)
    t = np.deg2rad(angle_deg)

    def coverage(x, y, ss):
        d = (x - cx) * np.cos(t) + (y - cy) * np.sin(t)
        return sum(_band(d, a, b, ss) for a, b in bars)
    return _finish_2d(_render(coverage, width, height, blur), noise, seed, dtype)


def make_slanted_edge(angle_deg: float, offset=0.0, center=None, **kw) -> np.ndarray:
    """Cạnh tối→sáng nghiêng: sáng ở phía d > offset (theo pháp tuyến n như make_slanted_bars)."""
    return make_slanted_bars([(offset, 1e6)], angle_deg, center, **kw)


def slanted_edge_mtf(freqs, blur: float, angle_deg: float, ss: int = SS) -> np.ndarray:
    """MTF THẬT (theo pháp tuyến) của ảnh do make_slanted_edge vẽ ra, để đối chiếu với tool MTF (buổi 17).

    Mỗi phép làm mờ là một thừa số: PSF Gauss × pixel vuông chiếu lên pháp tuyến. Pixel ở đây là trung bình của ss×ss
    pixel con, và cạnh có dốc rộng 1/ss px, nên dùng đúng công thức rời rạc thay cho sinc lý tưởng (khác nhau < 1 %).
    """
    f, t = np.asarray(freqs, np.float64), np.deg2rad(angle_deg)
    box = lambda c: np.sinc(f * c) / np.sinc(f * c / ss)
    return np.exp(-2 * (np.pi * blur * f) ** 2) * box(np.cos(t)) * box(np.sin(t)) * np.sinc(f / ss)


def _finish_2d(light: np.ndarray, noise: float, seed: int, dtype) -> np.ndarray:
    img = DARK + (LIGHT - DARK) * light
    if noise > 0:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    if dtype == np.uint16:
        img = img * 256
    return np.clip(np.rint(img), 0, np.iinfo(dtype).max).astype(dtype)


# --- Blob: đĩa, elip xoay, vành khuyên ở vị trí lẻ (buổi 6) ------------------------------------
#
# Diện tích thật biết chính xác bằng công thức (πr², πab, π(R² − r²)). Làm mờ không đổi tổng ánh sáng,
# nên Σ (I − nền)/(vật − nền) trên cả ảnh vẫn bằng diện tích thật: đó là đích của đo diện tích "mềm".

def _ellipse_coverage(x, y, cx, cy, a, b, angle_deg, ss):
    """Phần pixel con nằm trong elip bán trục a (dọc góc angle_deg), b. Khoảng cách có dấu gần đúng
    bằng (1 − ρ)·bán trục theo hướng đó, đủ để khử răng cưa ở mức 1/ss px."""
    t = np.deg2rad(angle_deg)
    dx, dy = x - cx, y - cy
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    rho = np.sqrt((u / a) ** 2 + (v / b) ** 2)
    phi = np.arctan2(v / b, u / a)
    radius = np.hypot(a * np.cos(phi), b * np.sin(phi))
    return np.clip((1 - rho) * radius * ss + 0.5, 0, 1)


def make_blobs(shapes: list[dict], width=320, height=240, blur=1.0, noise=3.0, seed=0, dtype=np.uint8,
               dark_on_light=False) -> np.ndarray:
    """Các vật sáng trên nền tối (dark_on_light=True: đảo lại). Mỗi shape là dict:
        {"kind": "disc", "cx", "cy", "r"}
        {"kind": "ellipse", "cx", "cy", "a", "b", "angle"}
        {"kind": "ring", "cx", "cy", "r_in", "r_out"}            (vòng đệm: blob có 1 lỗ)
    """
    def coverage(x, y, ss):
        light = np.zeros_like(x)
        for s in shapes:
            if s["kind"] == "disc":
                c = np.clip((s["r"] - np.hypot(x - s["cx"], y - s["cy"])) * ss + 0.5, 0, 1)
            elif s["kind"] == "ellipse":
                c = _ellipse_coverage(x, y, s["cx"], s["cy"], s["a"], s["b"], s.get("angle", 0.0), ss)
            elif s["kind"] == "ring":
                d = np.hypot(x - s["cx"], y - s["cy"])
                c = _band(d, s["r_in"], s["r_out"], ss)
            else:
                raise ValueError(s["kind"])
            light = np.maximum(light, c)
        return 1 - light if dark_on_light else light
    return _finish_2d(_render(coverage, width, height, blur), noise, seed, dtype)


def shape_area(s: dict) -> float:
    if s["kind"] == "disc":
        return float(np.pi * s["r"] ** 2)
    if s["kind"] == "ellipse":
        return float(np.pi * s["a"] * s["b"])
    return float(np.pi * (s["r_out"] ** 2 - s["r_in"] ** 2))


def fourier_shift(image: np.ndarray, dx: float, dy: float, pad: int = 64) -> np.ndarray:
    """Dịch ảnh THẬT đi (dx, dy) pixel lẻ, trả về float64 (chưa làm tròn). Dùng để kiểm chứng trên ảnh thật.

    Ảnh thật không có ground truth vị trí tuyệt đối, nhưng có thể có ground truth TƯƠNG ĐỐI: dịch ảnh một
    lượng biết trước rồi xem tool đo ra đúng lượng dịch đó không. Dịch bằng pha Fourier (định lý dịch:
    f(x − d) ⇔ F(k)·e^(−2πi·k·d)) là phép dịch "lý tưởng" cho ảnh giới hạn băng tần, không làm mờ như
    nội suy song tuyến (song tuyến tại 0.5 px = trung bình 2 pixel = một bộ lọc thông thấp).
    Đệm phản xạ `pad` px để chỗ nối vòng (FFT coi ảnh tuần hoàn) nằm ngoài vùng trả về.
    """
    p = np.pad(np.asarray(image, np.float64), pad, mode="reflect")
    fy = np.fft.fftfreq(p.shape[0])[:, None]
    fx = np.fft.fftfreq(p.shape[1])[None, :]
    out = np.real(np.fft.ifft2(np.fft.fft2(p) * np.exp(-2j * np.pi * (fx * dx + fy * dy))))
    return out[pad:-pad, pad:-pad]


def to_uint8(img: np.ndarray, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Thêm nhiễu Gauss rồi làm tròn (rint, không cắt cụt) về uint8."""
    if noise > 0:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def rotate_about(image: np.ndarray, angle_deg: float, center: tuple[float, float],
                 shift: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Xoay ảnh THẬT angle_deg quanh `center` rồi dịch `shift`: điểm center → center + shift. Trả float64.

    angle > 0 = thuận chiều kim đồng hồ trên màn hình (như RotatedRectROI). Ground truth của PatternMatch:
    vật có tâm tại `center` lúc train ⇒ ở ảnh mới tâm = center + shift, góc = angle_deg.
    Nội suy Lanczos 8×8 (gần "lý tưởng" như phép dịch Fourier, ít làm mờ hơn song tuyến/bicubic) và biên
    phản xạ. OpenCV làm tròn vị trí lẻ về 1/32 px ⇒ sai số ground truth ≤ 1/64 px, đủ nhỏ để kiểm 0.1 px.
    """
    a = np.deg2rad(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(center, np.float64)
    t = c + np.asarray(shift, np.float64) - R @ c
    M = np.hstack([R, t[:, None]])
    h, w = image.shape
    return cv2.warpAffine(np.asarray(image, np.float32), M, (w, h), flags=cv2.INTER_LANCZOS4,
                          borderMode=cv2.BORDER_REFLECT).astype(np.float64)


# --- Tấm chi tiết cho Pipeline + Fixture (buổi 11) -------------------------------------------------
#
# Một tấm kim loại sáng trên nền tối, mọi kích thước tính trong HỆ TỌA ĐỘ GẮN VÀO TẤM (u, v), gốc ở tâm tấm,
# trục u dọc cạnh dài. Vẽ tấm ở tư thế (x, y, góc) nào cũng được ⇒ ground truth mọi phép đo biết chính xác.
#
#        ┌───────────────────────────────────────────┐ v = −120 (cạnh trên: LineFinder)
#        │  ▐▀▀            ┃ ┃ rãnh (slot) rộng 24   │
#        │  ▐▀   dấu F     ┃ ┃ (Caliper pair)        │
#        │  ▐    (mẫu)     ┗━┛                       │
#        │                     vùng soi vết bẩn      │
#        │    ( )  lỗ trái                ( ) lỗ phải│
#        └───────────────────────────────────────────┘
#
PLATE = {
    "size": (380.0, 240.0),                 # (dài theo u, rộng theo v)
    "hole_r": 22.0,
    "holes": ((-120.0, 60.0), (120.0, 60.0)),      # tâm lỗ trái, lỗ phải (cách nhau 240 px)
    "slot": (40.0, -55.0, 24.0, 70.0),      # (u tâm, v tâm, rộng theo u, cao theo v)
    "mark": (-130.0, -70.0),                # tâm dấu F (nét đậm 8 px, cao 40)
    "spot": (30.0, 40.0, 4.0),              # vết bẩn tròn (u, v, r) — chỉ có khi spot=True
    "levels": {"bg": 45.0, "plate": 190.0, "mark": 70.0, "spot": 120.0},
}


def plate_mark_rects(mark=PLATE["mark"]):
    """Ba nét chữ F (u0, v0, u1, v1) trong hệ tấm. Chữ F không đối xứng ⇒ PatternMatch phân biệt được 0° với 180°."""
    mu, mv = mark
    return [(mu - 14, mv - 20, mu - 6, mv + 20),       # nét dọc
            (mu - 14, mv - 20, mu + 14, mv - 12),      # nét ngang trên (dài)
            (mu - 14, mv - 4, mu + 6, mv + 4)]         # nét ngang giữa (ngắn)


def plate_to_image(pose: tuple[float, float, float], u, v):
    """Điểm (u, v) trên tấm → (x, y) trên ảnh khi tấm ở tư thế pose = (x_tâm, y_tâm, góc°, θ > 0 = cùng chiều kim đồng hồ)."""
    x0, y0, a = pose
    t = np.deg2rad(a)
    u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
    return x0 + u * np.cos(t) - v * np.sin(t), y0 + u * np.sin(t) + v * np.cos(t)


def make_plate(pose=(320.0, 240.0, 0.0), width=640, height=480, slot_width=None, mark=True, spot=False,
               hole_shift=(0.0, 0.0), hole_r=None, blur=1.0, noise=2.0, seed=0, ss=4) -> np.ndarray:
    """Ảnh uint8 của tấm chi tiết ở tư thế `pose`. slot_width: đổi bề rộng rãnh (ảnh lỗi); mark=False: mất dấu F.
    hole_shift: khoan lệch lỗ PHẢI (du, dv) px trong hệ tấm; hole_r: đổi bán kính lỗ phải (buổi 12)."""
    x0, y0, a = pose
    t = np.deg2rad(a)
    L = PLATE["levels"]
    su, sv, sw, sh = PLATE["slot"]
    if slot_width is not None:
        sw = slot_width

    def box(u, v, u0, v0, u1, v1):
        return np.clip((np.minimum(u - u0, u1 - u)) * ss + 0.5, 0, 1) * np.clip((np.minimum(v - v0, v1 - v)) * ss + 0.5, 0, 1)

    def disc(u, v, cu, cv, r):
        return np.clip((r - np.hypot(u - cu, v - cv)) * ss + 0.5, 0, 1)

    yy, xx = np.mgrid[0:height * ss, 0:width * ss].astype(np.float32)
    x = (xx + 0.5) / ss - 0.5 - x0
    y = (yy + 0.5) / ss - 0.5 - y0
    u = x * np.cos(t) + y * np.sin(t)               # ảnh → hệ tấm: xoay ngược −θ
    v = -x * np.sin(t) + y * np.cos(t)
    del xx, yy, x, y
    W2, H2 = PLATE["size"][0] / 2, PLATE["size"][1] / 2
    plate = box(u, v, -W2, -H2, W2, H2)
    cut = box(u, v, su - sw / 2, sv - sh / 2, su + sw / 2, sv + sh / 2)
    (lu, lv), (ru, rv) = PLATE["holes"]
    cut = np.maximum(cut, disc(u, v, lu, lv, PLATE["hole_r"]))
    cut = np.maximum(cut, disc(u, v, ru + hole_shift[0], rv + hole_shift[1], hole_r or PLATE["hole_r"]))
    img = L["bg"] + (L["plate"] - L["bg"]) * plate * (1 - cut)
    if mark:
        m = np.zeros_like(u)
        for r in plate_mark_rects():
            m = np.maximum(m, box(u, v, *r))
        img -= (L["plate"] - L["mark"]) * m
    if spot:
        cu, cv, r = PLATE["spot"]
        img -= (L["plate"] - L["spot"]) * disc(u, v, cu, cv, r)
    del u, v
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur * ss, borderType=cv2.BORDER_REPLICATE)
    img = img.reshape(height, ss, width, ss).mean(axis=(1, 3))
    return to_uint8(img, noise, seed)


def plate_pipeline(train_image: np.ndarray, train_pose=(320.0, 240.0, 0.0)):
    """Pipeline mẫu cho tấm chi tiết: định vị F → Fixture thô → 2 lỗ → Fixture tinh → đo rãnh, cạnh, soi vết bẩn.

    Mọi ROI tính từ kích thước trong hệ tấm (PLATE) rồi đặt lên ảnh train theo train_pose, nên đổi PLATE là ROI
    tự đi theo. Trả về Pipeline ĐÃ train trên train_image.
    """
    from vision_toolkit.core import AnnulusROI, RectROI, RotatedRectROI
    from vision_toolkit.core.pipeline import Pipeline
    from vision_toolkit.tools import BlobTool, CaliperTool, CircleFinderTool, LineFinderTool
    from vision_toolkit.tools.pattern_match import PatternMatchTool, train_template

    a = train_pose[2]

    def at(u, v):
        x, y = plate_to_image(train_pose, u, v)
        return float(x), float(y)

    mx, my = at(*PLATE["mark"])
    tpl = train_template(train_image, RectROI(int(round(mx)) - 22, int(round(my)) - 26, 45, 53))
    hole = PLATE["hole_r"]
    su, sv, _, _ = PLATE["slot"]
    p = Pipeline("tam_chi_tiet")
    # min_score 0.8: ảnh mất dấu F vẫn có chỗ "giống" 0.69 (góc rãnh) ⇒ 0.6 sẽ định vị nhầm. Ảnh tốt: 0.99.
    p.add_tool("dinh_vi", PatternMatchTool(tpl, min_score=0.8, angle_min=-180, angle_max=180))
    p.add_fixture("fx_mau", "dinh_vi")
    for name, (hu, hv) in zip(("lo_trai", "lo_phai"), PLATE["holes"]):
        p.add_tool(name, CircleFinderTool(polarity="dark_to_light", inlier_tol=1.0),
                   AnnulusROI(*at(hu, hv), hole - 10, hole + 12), fixture="fx_mau")
    p.add_fixture("fx_2lo", "lo_trai", "lo_phai")
    p.add_tool("be_rong_ranh", CaliperTool(mode="pair", polarity="light_to_dark"),
               RotatedRectROI(*at(su, sv), 60, 30, a), fixture="fx_2lo")
    p.add_tool("canh_tren", LineFinderTool(polarity="dark_to_light"),
               RotatedRectROI(*at(0, -PLATE["size"][1] / 2), 40, 200, a + 90), fixture="fx_2lo")
    p.add_tool("vet_ban", BlobTool(polarity="dark", threshold_mode="fixed", threshold=160, min_area=8,
                                   expected_count=0),
               RotatedRectROI(*at(0, 55), 160, 90, a), fixture="fx_2lo")
    p.train(train_image)
    return p


# Bản vẽ của tấm chi tiết: (tên bước, mode, nguồn, field, danh nghĩa, dung sai −, dung sai +). Buổi 12.
# Danh nghĩa lấy từ PLATE; dung sai do ta tự đặt cho ví dụ.
PLATE_GAUGES = (
    ("g_rong_ranh", "value", ("be_rong_ranh",), "width", 24.0, 0.10, 0.10),
    ("g_r_trai", "value", ("lo_trai",), "r", 22.0, 0.20, 0.20),
    ("g_r_phai", "value", ("lo_phai",), "r", 22.0, 0.20, 0.20),
    ("g_kc_2lo", "distance", ("lo_trai", "lo_phai"), None, 240.0, 0.15, 0.15),
    ("g_lo_trai_canh", "point_line", ("lo_trai", "canh_tren"), None, 180.0, 0.15, 0.15),
    ("g_lo_phai_canh", "point_line", ("lo_phai", "canh_tren"), None, 180.0, 0.15, 0.15),
    ("g_song_song", "angle", ("canh_tren", "fx_2lo"), None, 0.0, 0.10, 0.10),
)


def plate_gauge_pipeline(train_image: np.ndarray, train_pose=(320.0, 240.0, 0.0)):
    """plate_pipeline + 7 phép đo có dung sai (PLATE_GAUGES)."""
    from vision_toolkit.tools import GaugeTool

    p = plate_pipeline(train_image, train_pose)
    p.name = "tam_chi_tiet_do_luong"
    for name, mode, sources, field, nominal, tm, tp in PLATE_GAUGES:
        p.add_gauge(name, GaugeTool(mode=mode, nominal=nominal, tol_minus=tm, tol_plus=tp), *sources, field=field)
    return p



# Phép đo của job dựng hình (buổi 25). Danh nghĩa tính từ PLATE: góc tấm (±190, −120), lỗ (±120, 60), tâm tấm (0, 0).
GEOMETRY_GAUGES = (
    ("g_goc_vuong", "value", ("goc_tren_trai",), "angle_deg", 90.0, 0.15, 0.15),
    ("g_goc_toi_lo_trai", "distance", ("goc_tren_trai", "lo_trai"), None, float(np.hypot(70, 180)), 0.20, 0.20),
    ("g_goc_toi_lo_phai", "distance", ("goc_tren_phai", "lo_phai"), None, float(np.hypot(70, 180)), 0.20, 0.20),
    ("g_hai_lo_song_song", "angle", ("canh_tren", "noi_hai_lo"), None, 0.0, 0.10, 0.10),
    ("g_lech_giua", "distance", ("giua_hai_lo", "tam_tam"), None, 60.0, 0.20, 0.20),
)


def geometry_pipeline(train_image: np.ndarray, train_pose=(320.0, 240.0, 0.0)):
    """plate_pipeline + bốn cạnh tấm ⇒ ba góc, tâm tấm, đường nối hai lỗ, trục giữa vuông góc với cạnh trên (buổi 25).

    Góc nhọn, tâm tấm và trục giữa không có trên ảnh: chỉ dựng ra mới đo được."""
    from vision_toolkit.core import RotatedRectROI
    from vision_toolkit.core.links import ParamLink
    from vision_toolkit.tools import CreateCircleTool, CreateLineTool, GaugeTool, IntersectLineLineTool, LineFinderTool

    p = plate_pipeline(train_image, train_pose)
    p.name = "dung_hinh"
    W2, H2 = PLATE["size"][0] / 2, PLATE["size"][1] / 2
    # ROI quét từ ngoài vào trong tấm, nên cạnh nào cũng là tối → sáng
    for name, (u, v), length, turn in (("canh_trai", (-W2, 0), 160, 0), ("canh_phai", (W2, 0), 160, 180), ("canh_duoi", (0, H2), 200, 270)):
        x, y = (float(c) for c in plate_to_image(train_pose, u, v))
        p.add_tool(name, LineFinderTool(polarity="dark_to_light"), RotatedRectROI(x, y, 40, length, train_pose[2] + turn), fixture="fx_2lo")
    p.add_geometry("goc_tren_trai", IntersectLineLineTool(), "canh_tren", "canh_trai")
    p.add_geometry("goc_tren_phai", IntersectLineLineTool(), "canh_tren", "canh_phai")
    p.add_geometry("goc_duoi_trai", IntersectLineLineTool(), "canh_duoi", "canh_trai")
    p.add_geometry("tam_tam", CreateCircleTool(mode="points"), "goc_tren_trai", "goc_tren_phai", "goc_duoi_trai")
    p.add_geometry("noi_hai_lo", CreateLineTool(mode="points"), "lo_trai", "lo_phai")
    p.add_geometry("truc_giua", CreateLineTool(mode="point_line", angle_deg=90), "tam_tam", "canh_tren")
    p.add_geometry("giua_hai_lo", IntersectLineLineTool(), "noi_hai_lo", "truc_giua")
    p.add_geometry("vong_dem", CreateCircleTool(mode="center"), "lo_phai", links=(ParamLink("radius", "lo_phai", "r", 25, 40, gain=1.5),))
    for name, mode, sources, field, nominal, tm, tp in GEOMETRY_GAUGES:
        p.add_gauge(name, GaugeTool(mode=mode, nominal=round(nominal, 3), tol_minus=tm, tol_plus=tp), *sources, field=field)
    p.add_output("goc_vuong", "g_goc_vuong", "measured").add_output("goc_toi_lo_trai", "g_goc_toi_lo_trai", "measured")
    p.add_output("goc_toi_lo_phai", "g_goc_toi_lo_phai", "measured").add_output("song_song", "g_hai_lo_song_song", "measured")
    return p


def light_pipeline(train_image: np.ndarray, train_pose=(320.0, 240.0, 0.0)):
    """plate_gauge_pipeline + ngưỡng soi vết bẩn đi theo độ sáng nền + mục [Outputs] (buổi 22)."""
    from vision_toolkit.core import RotatedRectROI, job_edit
    from vision_toolkit.core.links import ParamLink
    from vision_toolkit.core.pipeline import ToolStep
    from vision_toolkit.tools import HistogramTool

    p = plate_gauge_pipeline(train_image, train_pose)
    p.name = "nguong_theo_nen"
    x, y = (float(v) for v in plate_to_image(train_pose, -70, -10))      # vùng nền luôn sạch, xa dấu F, lỗ và rãnh
    nen = ToolStep("nen", HistogramTool(), RotatedRectROI(x, y, 70, 40, train_pose[2]), "fx_2lo")
    job_edit.insert_step(p, nen, p.names().index("vet_ban"))
    job_edit.link_param(p, "vet_ban", ParamLink("threshold", "nen", "mean", 100, 215, gain=0.84))
    p.add_output("rong_ranh", "g_rong_ranh", "measured").add_output("kc_hai_lo", "g_kc_2lo", "measured")
    p.add_output("so_vet", "vet_ban", "count").add_output("do_sang_nen", "nen", "mean")
    return p


# --- Mặt phẳng chụp nghiêng: tấm mẫu hiệu chuẩn + chi tiết biết kích thước mm (buổi 18) ----------------------
#
# Camera lỗ kim: điểm (X, Y) mm trên mặt phẳng → xoay (tilt quanh trục Y, pitch quanh trục X, roll) → lùi ra Z mm → chiếu với tiêu cự
# f px. Tích của các bước đó là một ma trận 3×3 G (mm → px) biết chính xác, là đáp án để so với kết quả hiệu chuẩn.

def plane_camera(tilt=0.0, pitch=0.0, roll=0.0, Z=400.0, f=2300.0, size=(1280, 960), shift=(0.0, 0.0), height=0.0) -> np.ndarray:
    """G (mm → px). shift: dời mặt phẳng (mm); height: mặt đo cao hơn mặt tấm mẫu bao nhiêu mm về phía camera."""
    a, b, c = np.deg2rad([tilt, pitch, roll])
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    R = Rx @ Ry @ Rz
    t = R @ np.array([*shift, -height]) + (0, 0, Z)
    K = np.array([[f, 0, (size[0] - 1) / 2], [0, f, (size[1] - 1) / 2], [0, 0, 1]])
    G = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return G / G[2, 2]


def render_plane(G: np.ndarray, scene, size=(1280, 960), blur=1.0, noise=2.0, seed=0, ss=4, k1=0.0, shade=0.0) -> np.ndarray:
    """Ảnh uint8 của mặt phẳng qua camera G. scene(X, Y, k) → mức xám; k = số pixel con trên 1 mm tại đó (để làm mịn mép).

    k1: méo ống kính r' = r(1 + k1·r²), r tính theo nửa đường chéo ảnh. shade: độ sáng giảm dần từ trái sang phải (0.3 = còn 70 %).
    """
    w, h = size
    P = np.linalg.inv(G)
    xs = ((np.arange(w * ss) + 0.5) / ss - 0.5).astype(np.float32)
    out = np.empty((h * ss, w * ss), np.float32)
    R = np.hypot(w, h) / 2
    for r0 in range(0, h * ss, 512):                        # từng dải cho đỡ tốn RAM
        ys = ((np.arange(r0, min(r0 + 512, h * ss)) + 0.5) / ss - 0.5).astype(np.float32)
        x, y = np.meshgrid(xs, ys)
        if k1:                                               # ảnh méo → tọa độ không méo (lặp điểm bất động)
            dx, dy = x - (w - 1) / 2, y - (h - 1) / 2
            ux, uy = dx, dy
            for _ in range(8):
                s = 1 + k1 * (ux * ux + uy * uy) / R ** 2
                ux, uy = dx / s, dy / s
            x, y = ux + (w - 1) / 2, uy + (h - 1) / 2
        q = P[2, 0] * x + P[2, 1] * y + P[2, 2]
        X = (P[0, 0] * x + P[0, 1] * y + P[0, 2]) / q
        Y = (P[1, 0] * x + P[1, 1] * y + P[1, 2]) / q
        k = ss * np.sqrt(np.abs(q ** 3 / np.linalg.det(P)))
        out[r0:r0 + len(ys)] = scene(X, Y, k)
    if blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur * ss, borderType=cv2.BORDER_REPLICATE)
    img = out.reshape(h, ss, w, ss).mean(axis=(1, 3))
    if shade:
        img = img * (1 - shade * np.arange(w) / (w - 1))
    return to_uint8(img, noise, seed)


def _fill(d, k):
    """d = khoảng cách vào trong hình (mm, > 0 là bên trong) → phần pixel con bị phủ."""
    return np.clip(d * k + 0.5, 0, 1)


def target_scene(target=None, pitch=None, paper=210.0, ink=40.0, stain=None):
    """Tấm mẫu chấm tròn, gốc ở chấm O. pitch: bước in thật (ngang, dọc). stain: ((i, j), dx, dy, r) vết bẩn cạnh một chấm."""
    from vision_toolkit.calibration.target import A4_TARGET
    t = target or A4_TARGET
    px, py = pitch or (t.pitch, t.pitch)

    def scene(X, Y, k):
        i, j = np.rint(X / px), np.rint(Y / py)
        inside = (i >= -t.origin[0]) & (i < t.cols - t.origin[0]) & (j >= -t.origin[1]) & (j < t.rows - t.origin[1])
        r = np.full_like(X, t.dot_d / 2)
        for a, b in t.big:
            r[(i == a) & (j == b)] = t.big_d / 2
        r *= np.sqrt(px * py) / t.pitch
        c = _fill(r - np.hypot(X - i * px, Y - j * py), k) * inside
        if stain:
            (a, b), dx, dy, rs = stain
            c = np.maximum(c, _fill(rs - np.hypot(X - a * px - dx, Y - b * py - dy), k))
        return paper + (ink - paper) * c
    return scene


# Chi tiết mẫu buổi 18 (mm, số tự đặt): tấm 90×60, hai lỗ Ø12 cách nhau 60, rãnh rộng 10
PART = {"size": (90.0, 60.0), "hole_d": 12.0, "holes": ((-30.0, 12.0), (30.0, 12.0)), "slot": (0.0, 12.0, 10.0, 20.0),
        "mark": (-28.0, -16.0)}


def part_scene(slot_width=None, hole_d=None):
    W2, H2 = PART["size"][0] / 2, PART["size"][1] / 2
    su, sv, sw, sh = PART["slot"]
    sw, d = slot_width or sw, hole_d or PART["hole_d"]
    mu, mv = PART["mark"]

    def box(X, Y, k, x0, y0, x1, y1):
        return _fill(np.minimum(X - x0, x1 - X), k) * _fill(np.minimum(Y - y0, y1 - Y), k)

    def scene(X, Y, k):
        cut = box(X, Y, k, su - sw / 2, sv - sh / 2, su + sw / 2, sv + sh / 2)
        for u, v in PART["holes"]:
            cut = np.maximum(cut, _fill(d / 2 - np.hypot(X - u, Y - v), k))
        img = 45 + 145 * box(X, Y, k, -W2, -H2, W2, H2) * (1 - cut)
        for x0, y0, x1, y1 in ((-4, -6, -1.5, 6), (-4, -6, 5, -3.5), (-4, -1, 3, 1.5)):          # chữ F
            img = img - 120 * box(X, Y, k, mu + x0, mv + y0, mu + x1, mv + y1)
        return img
    return scene


# (tên bước, mode, nguồn, field, danh nghĩa, dung sai ±): đơn vị mm, độ
PART_GAUGES = (
    ("g_rong_ranh", "value", ("ranh",), "width", 10.0, 0.05),
    ("g_r_trai", "value", ("lo_trai",), "r", 6.0, 0.05),
    ("g_r_phai", "value", ("lo_phai",), "r", 6.0, 0.05),
    ("g_kc_2lo", "distance", ("lo_trai", "lo_phai"), None, 60.0, 0.05),
    ("g_lo_canh_duoi", "point_line", ("lo_trai", "canh_duoi"), None, 18.0, 0.05),
    ("g_vuong_goc", "angle", ("canh_duoi", "canh_trai"), None, 90.0, 0.1),
)


def part_pipeline(train_image: np.ndarray, G: np.ndarray, calib):
    """Job đo chi tiết PART bằng mm. G (mm → px) của ảnh train, chỉ dùng để đặt ROI đúng chỗ."""
    from vision_toolkit.calibration.pixel_to_mm import apply_h
    from vision_toolkit.core import AnnulusROI, Pipeline, RectROI, RotatedRectROI
    from vision_toolkit.tools import CaliperTool, CircleFinderTool, GaugeTool, LineFinderTool
    from vision_toolkit.tools.pattern_match import PatternMatchTool, train_template

    def at(u, v):
        return tuple(float(c) for c in apply_h(G, (u, v))[0])

    mx, my = at(*PART["mark"])
    tpl = train_template(train_image, RectROI(int(mx) - 34, int(my) - 45, 74, 90))
    p = Pipeline("do_mm")
    p.calibration = calib
    # Vật dời chỗ thì to nhỏ vài % vì camera nghiêng: điểm NCC giảm nhẹ, nên min_score thấp hơn job buổi 11
    p.add_tool("dinh_vi", PatternMatchTool(tpl, min_score=0.7, angle_min=-20, angle_max=20))
    p.add_fixture("fx", "dinh_vi")
    for name, (u, v) in zip(("lo_trai", "lo_phai"), PART["holes"]):
        p.add_tool(name, CircleFinderTool(polarity="dark_to_light", inlier_tol=2.0), AnnulusROI(*at(u, v), 22, 50), fixture="fx")
    p.add_tool("ranh", CaliperTool(mode="pair", polarity="light_to_dark"),
               RotatedRectROI(*at(PART["slot"][0], PART["slot"][1]), 100, 40, 0), fixture="fx")
    p.add_tool("canh_duoi", LineFinderTool(polarity="light_to_dark"), RotatedRectROI(*at(0, PART["size"][1] / 2), 50, 360, 90),
               fixture="fx")
    p.add_tool("canh_trai", LineFinderTool(polarity="dark_to_light"), RotatedRectROI(*at(-PART["size"][0] / 2, 0), 50, 260, 0),
               fixture="fx")
    for name, mode, sources, field, nominal, tol in PART_GAUGES:
        p.add_gauge(name, GaugeTool(mode=mode, nominal=nominal, tol_minus=tol, tol_plus=tol, unit="mm"), *sources, field=field)
    p.train(train_image)
    return p


# --- nhãn có mã và chữ in (buổi 24) --------------------------------------------------------------
LABEL = {"size": (400, 230), "mark": (-165, -80), "dm": (-140, 35, 4.0), "bar": (50, 60, 1.7, 46), "text": (50, -25, 26), "title": (45, -80, 15)}
LABEL_SERIAL, LABEL_PATTERN = "VT24A00187", "VT##@#####"          # số tự đặt
FONT_LINES = ("0123456789", "ABCDEFGHIJKLM", "NOPQRSTUVWXYZ")
_K = 6                                                            # vẽ nhãn phóng to 6 lần rồi thu lại: mép chữ và ô mã có phần lẻ pixel như ảnh thật


def code_modules(text: str, kind: str) -> np.ndarray:
    """Ma trận ô của một mã, 1 = ô tối, chưa có viền trắng. Dùng bộ TẠO mã của zxing-cpp."""
    import zxingcpp
    img = np.array(zxingcpp.create_barcode(text, getattr(zxingcpp.BarcodeFormat, kind)).to_image(scale=1, add_quiet_zones=False))
    return (img < 128).astype(np.uint8)


def _put_text(ink: np.ndarray, text: str, cx: float, cy: float, height: float, gap: float = 0.32, skip=()):
    """Từng ký tự một, cách đều nhau: khoảng hở gap × chiều cao. skip: vị trí ký tự không in (đầu phun tắc)."""
    face, h = cv2.FONT_HERSHEY_DUPLEX, height * _K
    unit = cv2.getTextSize("0", face, 1.0, 1)[0][1]
    s, th = h / unit, max(int(round(h * 0.13)), 1)
    widths = [cv2.getTextSize(c, face, s, th)[0][0] for c in text]
    x = cx * _K - (sum(widths) + gap * h * (len(text) - 1)) / 2
    for i, (c, w) in enumerate(zip(text, widths)):
        if i not in skip:
            cv2.putText(ink, c, (int(round(x)), int(round(cy * _K + h / 2))), face, s, 255, th, cv2.LINE_AA)
        x += w + gap * h


def _put_modules(ink: np.ndarray, m: np.ndarray, cx: float, cy: float, px: float, px_y: float | None = None):
    big = cv2.resize(m * 255, None, fx=px * _K, fy=(px_y or px) * _K, interpolation=cv2.INTER_NEAREST)
    y, x = int(cy * _K - big.shape[0] / 2), int(cx * _K - big.shape[1] / 2)
    ink[y:y + big.shape[0], x:x + big.shape[1]] = big


def _place(ink: np.ndarray, paper: np.ndarray, pose, size, blur, noise, seed, grad, dark, light, back) -> np.ndarray:
    """Đặt tờ nhãn (đã vẽ to _K lần) lên ảnh theo tư thế (x, y, góc)."""
    H, W = size[1], size[0]
    ss, a = 3, np.radians(pose[2])
    c, s = np.cos(a), np.sin(a)
    X, Y = np.meshgrid((np.arange(W * ss) + 0.5) / ss - 0.5 - pose[0], (np.arange(H * ss) + 0.5) / ss - 0.5 - pose[1])
    u, v = ((X * c + Y * s) + paper.shape[1] / _K / 2) * _K, ((-X * s + Y * c) + paper.shape[0] / _K / 2) * _K
    gray = back + (light - back) * (paper / 255.0) - (light - dark) * (ink / 255.0)
    img = cv2.remap(gray.astype(np.float32), u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=back)
    img = img.reshape(H, ss, W, ss).mean((1, 3))
    img = cv2.GaussianBlur(img, (0, 0), blur) * (1 + grad * np.linspace(-0.5, 0.5, W))[None]
    return to_uint8(img, noise, seed)


def make_label(pose=(320.0, 240.0, 0.0), code=LABEL_SERIAL, printed=None, skip=(), scratch=0, smudge=None, blur=0.7, noise=2.0, seed=0, grad=0.0,
               dark=45.0, light=205.0, back=110.0) -> np.ndarray:
    """Nhãn dán: dấu định vị, Data Matrix, Code 128, dòng số sê-ri in. printed khác code = máy in in nhầm.
    scratch: bề rộng (px) vết xước qua Data Matrix. smudge: số thứ tự ký tự bị nhòe."""
    w, h = LABEL["size"]
    paper, ink = np.full((h * _K, w * _K), 255, np.uint8), np.zeros((h * _K, w * _K), np.uint8)
    at = lambda p: (p[0] + w / 2, p[1] + h / 2)          # noqa: E731
    mx, my = (int(v * _K) for v in at(LABEL["mark"]))
    r = 14 * _K                                            # dấu định vị: tam giác vuông có lỗ, không trùng với chính nó ở góc xoay nào
    cv2.fillPoly(ink, [np.array([(mx - r, my - r), (mx + r, my - r), (mx - r, my + r)])], 255, cv2.LINE_AA)
    cv2.circle(ink, (mx - r // 3, my - r // 3), r // 4, 0, -1, cv2.LINE_AA)
    cx, cy = at(LABEL["dm"])
    _put_modules(ink, code_modules(code, "DataMatrix"), cx, cy, LABEL["dm"][2])
    if scratch:
        cv2.line(ink, (int((cx - 30) * _K), int((cy - 14) * _K)), (int((cx + 30) * _K), int((cy + 12) * _K)), 0, scratch * _K)
    bx, by = at(LABEL["bar"])
    bars = code_modules(code, "Code128")[:1]
    _put_modules(ink, bars, bx, by, LABEL["bar"][2], LABEL["bar"][3])
    tx, ty = at(LABEL["text"])
    _put_text(ink, printed or code, tx, ty, LABEL["text"][2], skip=skip)
    if smudge is not None:
        x = tx + (smudge - (len(code) - 1) / 2) * 27
        cv2.ellipse(ink, (int(x * _K), int(ty * _K)), (13 * _K, 9 * _K), 20, 0, 360, 255, -1, cv2.LINE_AA)
    lx, ly = at(LABEL["title"])
    _put_text(ink, "VISION TOOLKIT DEMO", lx, ly, LABEL["title"][2], gap=0.1)
    return _place(ink, paper, pose, (640, 480), blur, noise, seed, grad, dark, light, back)


SHEET_SHIFTS = ((0.0, 0.0), (0.35, 0.6), (0.7, 0.25))


def make_font_sheet(k=0) -> np.ndarray:
    """Bảng chữ để dạy: ba dòng, cùng cỡ và cùng nét với số sê-ri trên nhãn. k = 0, 1, 2: ba lần chụp, lệch nhau một phần lẻ của pixel."""
    dx, dy = SHEET_SHIFTS[k]
    paper, ink = np.full((400 * _K, 600 * _K), 255, np.uint8), np.zeros((400 * _K, 600 * _K), np.uint8)
    for i, line in enumerate(FONT_LINES):
        _put_text(ink, line, 300, 100 + 100 * i, LABEL["text"][2])
    return _place(ink, paper, (320.0 + dx, 240.0 + dy, 0.0), (640, 480), 0.7, 2.0, 5 + k, 0.0, 45.0, 205.0, 110.0)


def font_rois() -> list:
    from vision_toolkit.core.roi import RectROI
    return [RectROI(50, 113 + 100 * i, 540, 54) for i in range(3)]


def taught_font(sheets) -> tuple:
    """Dạy cả bảng chữ từ mỗi ảnh. Nhiều ảnh lệch nhau một phần pixel thì phân biệt 8/B, O/D chắc hơn hẳn một ảnh."""
    from vision_toolkit.tools.ocr import OcrTool
    font = ()
    for sheet in sheets:
        for roi, line in zip(font_rois(), FONT_LINES):
            font = OcrTool(font).teach(sheet, roi, line)
    return font


def label_pipeline(train_image: np.ndarray, font: tuple):
    """Tìm dấu định vị → Fixture → đọc Data Matrix, Code 128, chữ in → chữ in và mã phải giống nhau."""
    from vision_toolkit.core.pipeline import Pipeline
    from vision_toolkit.core.roi import RectROI, RotatedRectROI
    from vision_toolkit.tools import CodeReaderTool, GaugeTool, OcrTool, PatternMatchTool
    from vision_toolkit.tools.pattern_match import train_template
    at = lambda k: (320.0 + LABEL[k][0], 240.0 + LABEL[k][1])          # noqa: E731
    mx, my = at("mark")
    p = Pipeline("nhan_ma_va_chu")
    p.add_tool("dau", PatternMatchTool(train_template(train_image, RectROI(int(mx) - 19, int(my) - 19, 39, 39)), angle_min=-180, angle_max=180))
    p.add_fixture("fx", "dau")
    p.add_tool("ma_2d", CodeReaderTool(formats="DataMatrix", pattern=LABEL_PATTERN), RotatedRectROI(*at("dm"), 96, 110), fixture="fx")
    p.add_tool("ma_1d", CodeReaderTool(formats="Code128", pattern=LABEL_PATTERN), RotatedRectROI(*at("bar"), 286, 64), fixture="fx")
    p.add_tool("chu_in", OcrTool(font, pattern=LABEL_PATTERN), RotatedRectROI(*at("text"), 294, 52), fixture="fx")
    text = lambda: GaugeTool(mode="text")          # noqa: E731
    p.add_gauge("ma_1d_dung", text(), "ma_2d", "ma_1d")
    p.add_gauge("chu_dung", text(), "ma_2d", "chu_in")
    for name, step, out in (("so_seri", "ma_2d", "text"), ("chu_in", "chu_in", "text"), ("chu_dung", "chu_dung", "passed"),
                            ("sua_loi_du", "ma_2d", "uec"), ("diem_chu", "chu_in", "worst_score")):
        p.add_output(name, step, out)
    p.train(train_image)
    return p


# --- ảnh Bayer (buổi 26) ---------------------------------------------------------------------------
# Cảm biến giả lập: nền xanh, tấm cam, kênh đỏ và lam kém nhạy hơn lục nên cần cân bằng trắng. Mọi con số là SỐ TỰ ĐẶT.
BAYER_GAINS = (1.6, 1.4)                     # (đỏ, lam)
COLOR_BG, COLOR_PLATE = (25.0, 47.0, 87.0), (225.0, 182.0, 140.0)       # R, G, B của nền và của tấm; độ sáng xấp xỉ PLATE["levels"]


def make_bayer(gray: np.ndarray, pattern: str = "RGGB", bits: int = 8, black: float = 0.0, noise: float = 1.5, seed: int = 0,
               colored: bool = True, gains=BAYER_GAINS) -> np.ndarray:
    """Ảnh xám không nhiễu (thang 0..255) → ảnh mà cảm biến Bayer chụp được. colored: mức xám của nền / tấm mang màu COLOR_BG / COLOR_PLATE,
    mức ở giữa pha theo tỷ lệ, nên độ sáng vẫn là hàm bậc nhất của ảnh xám và mọi cạnh nằm đúng chỗ cũ."""
    lo, hi = PLATE["levels"]["bg"], PLATE["levels"]["plate"]
    a = (np.asarray(gray, np.float64) - lo) / (hi - lo)
    span, out = (1 << bits) - 1 - black, np.zeros(gray.shape)
    for i, c in enumerate(pattern):
        k = "RGB".index(c)
        full = COLOR_BG[k] + (COLOR_PLATE[k] - COLOR_BG[k]) * a if colored else np.asarray(gray, np.float64)
        out[i // 2::2, i % 2::2] = (full / {"R": gains[0], "B": gains[1]}.get(c, 1.0))[i // 2::2, i % 2::2]
    out += np.random.default_rng(seed).normal(0, noise, out.shape) if noise else 0.0
    out = np.clip(np.rint(out / 255 * span + black), 0, (1 << bits) - 1)
    return out.astype(np.uint8 if bits == 8 else np.uint16)


def bayer_pipeline(train_bayer: np.ndarray, **params):
    """Job đo lường buổi 12, thêm bước ImageConvert ở đầu. Ảnh vào là ảnh Bayer RGGB 8 bit."""
    from vision_toolkit.core.job_edit import insert_step
    from vision_toolkit.core.pipeline import ToolStep
    from vision_toolkit.tools import ImageConvertTool
    tool = ImageConvertTool(**{"pattern": "RGGB", "gain_r": BAYER_GAINS[0], "gain_b": BAYER_GAINS[1], **params})
    p = plate_gauge_pipeline(tool.run(train_bayer).image)
    p.name = "buoi26_anh_bayer"
    insert_step(p, ToolStep("doi_anh", tool), 0)
    p.train(train_bayer)
    return p
