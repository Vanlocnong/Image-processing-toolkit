"""MtfSfrTool — đo độ nét (MTF/SFR) từ một cạnh nghiêng, theo nguyên lý e-SFR của ISO 12233 (buổi 17).

MTF(f) = ống kính + cảm biến còn giữ lại bao nhiêu phần tương phản của chi tiết có tần số f (chu kỳ trên pixel, cy/px).

    ảnh trong ROI ──row_centroids──▶ vị trí cạnh ở từng hàng (trọng tâm gradient)
                  ──fit_edge───────▶ đường cạnh x = p(y), biết góc nghiêng
                  ──edge_spread────▶ ESF: mọi pixel xếp theo KHOẢNG CÁCH tới cạnh, gom vào ô 1/4 px
                  ──np.diff────────▶ LSF (đạo hàm của ESF) × cửa sổ
                  ──sfr_from_lsf───▶ |Fourier| / giá trị tại f = 0 / bù sinc² ──crossing──▶ MTF50

Vì sao cạnh phải NGHIÊNG: mỗi hàng cắt cạnh ở một phần lẻ pixel khác nhau. Gộp nhiều hàng lại thì đường cong được lấy
mẫu dày gấp 4 lần pixel, nên đo được tới và quá Nyquist (0.5 cy/px) mà không bị aliasing. Cạnh thẳng đứng thì hàng nào
cũng cắt ở cùng một chỗ: tool báo lỗi thay vì trả số sai.

Vì sao KHÔNG nội suy ảnh (khác Caliper với ROI xoay): nội suy là một phép làm mờ, nó làm MTF tụt. Ở đây ROI xoay chỉ dùng
để CHỌN pixel, giá trị pixel giữ nguyên gốc.

MTF chỉ có nghĩa khi mức xám TỈ LỆ với ánh sáng. Ảnh đã qua gamma, làm nét hay khử nhiễu thì số đo gồm cả các bước đó.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.params import Param
from ..core.roi import ROI, RectROI, RotatedRectROI
from ..core.terminals import NUMBER, Terminal
from ..core.tool import Graphic, Tool, ToolResult, draw_graphics

NYQUIST = 0.5                                # cy/px: chi tiết nhỏ nhất cảm biến ghi được (2 pixel một chu kỳ)
FREQS = np.linspace(0, 1, 201)               # bước 0.005 cy/px
TUKEY_ALPHA = 0.6                            # phần cửa sổ dùng để vuốt về 0 ở hai đầu


# --- 1. tìm cạnh ---------------------------------------------------------------------------------

def row_centroids(patch: np.ndarray, mask: np.ndarray, center: np.ndarray | None = None,
                  half: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
    """Vị trí cạnh ở từng hàng = trọng tâm của gradient ngang. patch phải có cạnh gần thẳng đứng, sáng ở bên phải.

    center, half: chỉ tính trong cửa sổ Hann ±half quanh vị trí đoán trước. Nhiễu ở xa cạnh có cánh tay đòn dài nên
    kéo trọng tâm rất mạnh, cửa sổ loại nó đi.
    Trả về (x, w): w = tổng gradient (độ chênh sáng qua cạnh); hàng không có dữ liệu thì x = nan, w = 0.
    """
    g = np.zeros_like(patch)
    ok = mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]
    g[:, 1:-1] = np.where(ok, (patch[:, 2:] - patch[:, :-2]) / 2, 0)
    x = np.arange(patch.shape[1], dtype=np.float64)
    if center is not None:
        u = np.clip((x[None, :] - center[:, None]) / half, -1, 1)
        g = g * (0.5 + 0.5 * np.cos(np.pi * u))
    w = g.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(w > 0, (g * x).sum(axis=1) / w, np.nan)
    return c, np.where(w > 0, w, 0.0)


def fit_edge(patch: np.ndarray, mask: np.ndarray, order: int = 1) -> np.polynomial.Polynomial:
    """Đường cạnh x = p(y), bậc `order` (1 = thẳng; 2 trở lên khi ống kính méo làm cạnh cong).

    Ba lượt: cả ROI → cửa sổ rộng → cửa sổ hẹp, mỗi lượt đặt cửa sổ theo kết quả lượt trước. Hàng lệch hẳn khỏi các
    hàng khác (bụi đè lên cạnh) bị bỏ theo MAD.
    """
    H, W = patch.shape
    y = np.arange(H, dtype=np.float64)
    p, center = None, None
    for half in (np.inf, W / 2, max(W / 4, 8.0)):
        x, w = row_centroids(patch, mask, center, half)
        ok = np.isfinite(x) & (w > 0.3 * np.median(w)) & (x > 0) & (x < W - 1)
        if ok.sum() < max(10, order + 2):
            raise ValueError("Không lần theo được cạnh trong ROI (tương phản thấp, hoặc cạnh không chạy suốt ROI)")
        deg = 1 if p is None else order                 # lượt đầu còn nhiễu: chỉ tin đường thẳng
        for _ in range(2):
            p = np.polynomial.Polynomial.fit(y[ok], x[ok], deg, domain=[0, H - 1])
            r = np.abs(x - p(y))
            ok = ok & (r <= max(5 * 1.4826 * np.median(r[ok]), 0.1))
        center = p(y)
    return p


# --- 2. ESF siêu phân giải -----------------------------------------------------------------------

def edge_spread(patch: np.ndarray, mask: np.ndarray, edge: np.polynomial.Polynomial,
                oversample: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """ESF: mức xám trung bình theo khoảng cách VUÔNG GÓC tới cạnh, ô rộng 1/oversample px, đối xứng quanh cạnh.

    Khoảng cách ngang (x − p(y)) nhân cos(góc nghiêng) ra khoảng cách vuông góc: thiếu bước này thì cạnh trông mờ hơn
    thật 1/cos lần. Trả về (d, esf) với d = tâm các ô (px).
    """
    yy, xx = np.nonzero(mask)
    slope = edge.deriv()(yy)
    d = (xx - edge(yy)) / np.sqrt(1 + slope ** 2)
    n = int(np.ceil(np.abs(d).max() * oversample)) + 1            # số ô mỗi phía
    k = np.floor(d * oversample).astype(int) + n
    count = np.bincount(k, minlength=2 * n)
    total = np.bincount(k, weights=patch[yy, xx], minlength=2 * n)

    # Hai đầu chỉ có vài pixel ở góc ROI: lùi vào tới chỗ ô nào cũng đủ dữ liệu. Cộng trượt trên một pixel (oversample ô)
    # để ô rỗng do cạnh không nghiêng KHÔNG bị nhầm là hết ROI.
    per_px = np.convolve(count, np.ones(oversample), "same")
    good = per_px >= 0.5 * np.median(per_px[per_px > 0])
    right = n if good[n:].all() else int(np.argmin(good[n:]))
    left = n if good[:n].all() else int(np.argmin(good[:n][::-1]))
    m = min(left, right)
    s = slice(n - m, n + m)
    if m < 4 * oversample:
        raise ValueError("Cạnh quá sát mép ROI: cần ít nhất 4 px mỗi bên, nên để 15 px trở lên")
    if (count[s] == 0).any():
        tilt = abs(math.degrees(math.atan(float(np.mean(slope)))))
        raise ValueError(f"Cạnh nghiêng {tilt:.2f}° so với hàng/cột pixel nên có chỗ không pixel nào rơi vào. "
                         "Cần nghiêng khoảng 3–10° (chuẩn là 5°) và ROI đủ dài dọc theo cạnh")
    centers = (np.arange(-m, m) + 0.5) / oversample
    esf = total[s] / count[s]
    # Pixel trong một ô thường không rải đều (nhất là góc có tan ≈ 1/4, 1/3...): trung bình của ô thuộc về khoảng cách
    # TRUNG BÌNH của các pixel đó, không phải tâm ô. Dời theo độ dốc để đưa về đúng tâm ô.
    mean_d = np.bincount(k, weights=d, minlength=2 * n)[s] / count[s]
    return centers, esf + np.gradient(esf, mean_d) * (centers - mean_d)


# --- 3. LSF → SFR --------------------------------------------------------------------------------

def window(d: np.ndarray, half: float, kind: str) -> np.ndarray:
    """Cửa sổ nhân vào LSF để nhiễu ở xa cạnh không lọt vào phổ. tukey: phẳng ở giữa, chỉ vuốt hai đầu ⇒ không bóp
    méo LSF. hamming (ISO 12233 các bản trước 2023): vuốt ngay từ giữa ⇒ LSF bị hẹp lại, MTF của ảnh mờ bị đọc cao."""
    u = np.clip(np.abs(d) / half, 0, 1)
    if kind == "hamming":
        return 0.54 + 0.46 * np.cos(np.pi * u)
    if kind == "tukey":
        return np.where(u <= 1 - TUKEY_ALPHA, 1.0, 0.5 + 0.5 * np.cos(np.pi * (u - 1 + TUKEY_ALPHA) / TUKEY_ALPHA))
    return np.ones_like(d)


def sfr_from_lsf(d: np.ndarray, lsf: np.ndarray, step: float, freqs: np.ndarray = FREQS) -> np.ndarray:
    """|Fourier của LSF|, chuẩn hóa bằng 1 tại f = 0, đã bù hai lần làm mờ do chính cách tính.

    Tính tổng Fourier trực tiếp tại đúng các tần số cần (không dùng FFT): vài trăm mẫu nên vẫn tức thời, và không bị
    ràng buộc vào lưới tần số của FFT.
    Bù sinc²(f·step): (1) gom vào ô rộng `step` = lấy trung bình trên ô, (2) hiệu hai ô kề = lấy trung bình của đạo hàm
    trên `step`. Mỗi việc nhân MTF với sinc(f·step).
    """
    spectrum = np.abs(np.exp(-2j * np.pi * np.outer(freqs, d)) @ lsf)
    area = abs(lsf.sum())
    if area == 0:
        raise ValueError("Cạnh không có tương phản")
    return spectrum / area / np.sinc(freqs * step) ** 2


def crossing(freqs: np.ndarray, sfr: np.ndarray, level: float = 0.5) -> float | None:
    """Tần số ĐẦU TIÊN mà SFR tụt xuống dưới `level` (nội suy thẳng giữa hai điểm). None nếu không tụt tới."""
    below = np.flatnonzero(sfr < level)
    if len(below) == 0 or below[0] == 0:
        return None
    i = below[0]
    return float(freqs[i - 1] + (sfr[i - 1] - level) / (sfr[i - 1] - sfr[i]) * (freqs[i] - freqs[i - 1]))


class MtfSfrTool(Tool):
    """Đo MTF từ một cạnh nghiêng. ROI chứa ĐÚNG MỘT cạnh, chạy suốt từ mép này sang mép kia, mỗi bên ≥ 15 px phẳng.

    values:
        mtf50       tần số tại đó SFR = 0.5 (cy/px); None nếu SFR không tụt tới 0.5 trước 1 cy/px
        mtf_f       SFR tại tần số `freq` (0..1, hoặc > 1 nếu ảnh bị làm nét)
        mtf_nyquist SFR tại 0.5 cy/px: càng cao càng dễ bị aliasing
        sfr_max     đỉnh SFR; > 1 rõ rệt = ảnh đã bị làm nét
        mtf50_lpmm  mtf50 đổi ra lp/mm trên cảm biến (None nếu chưa nhập pixel_um)
        tilt_deg    góc nghiêng của cạnh so với hàng/cột pixel gần nhất
        contrast    độ chênh mức xám hai bên cạnh
        freq, sfr, esf, lsf, dist   các đường cong
    """
    name = "MtfSfr"
    OUTPUTS = (Terminal("mtf50", NUMBER, unit="cy/px", tip="Tần số mà MTF còn 50 %"),
               Terminal("mtf_f", NUMBER, tip="MTF tại tần số đã chọn trong tham số"),
               Terminal("tilt_deg", NUMBER, unit="°", tip="Góc nghiêng của cạnh"))
    LPMM = Terminal("mtf50_lpmm", NUMBER, unit="lp/mm", tip="MTF50 trên cảm biến, có khi đã nhập cỡ pixel")
    ROI_TYPES = (RectROI, RotatedRectROI)
    ROI_REQUIRED = True
    PARAMS = (
        Param("freq", "float", 0.25, label="Đọc MTF tại (cy/px)", minimum=0.01, maximum=1, step=0.05, decimals=3,
              tooltip="0.25 = Nyquist/2 · 0.5 = Nyquist"),
        Param("window", "choice", "tukey", label="Cửa sổ LSF", choices=("tukey", "hamming", "none"),
              tooltip="tukey: phẳng ở giữa, ít làm sai MTF · hamming: kiểu ISO 12233 cũ, để so số với phần mềm cũ"),
        Param("edge_order", "int", 1, label="Bậc đường cạnh", minimum=1, maximum=5,
              tooltip="1 = cạnh thẳng · 2 trở lên = cạnh cong vì ống kính méo"),
        Param("oversample", "int", 4, label="Số ô mỗi pixel", minimum=2, maximum=8,
              tooltip="4 là giá trị chuẩn. Lớn hơn cần ROI dài hơn"),
        Param("min_contrast", "float", 20.0, label="Tương phản tối thiểu", minimum=1, maximum=65535, decimals=1),
        Param("pixel_um", "float", None, label="Cỡ pixel (µm)", minimum=0, maximum=100, optional=True, decimals=3,
              step=0.1, none_text="Không đổi ra lp/mm"),
    )

    def outputs(self, field=None):
        return self.OUTPUTS + ((self.LPMM,) if self.pixel_um else ())

    def _process(self, image: np.ndarray, roi: ROI | None) -> ToolResult:
        x0, y0, w, h = roi.clipped_bbox(image.shape)
        if isinstance(roi, RotatedRectROI):
            outline = roi.corners()
            lim = np.array([image.shape[1], image.shape[0]]) - 0.5
            if (outline < -0.5).any() or (outline > lim).any():
                raise ValueError("ROI ra ngoài ảnh")
            yy, xx = np.mgrid[y0:y0 + h, x0:x0 + w]
            mask = roi.contains(xx, yy)
        else:
            outline = np.array([[x0, y0], [x0 + w - 1, y0], [x0 + w - 1, y0 + h - 1], [x0, y0 + h - 1]], float)
            mask = np.ones((h, w), bool)
        if min(w, h) < 10:
            raise ValueError(f"ROI {w}×{h} quá nhỏ, cần ít nhất 10 px mỗi chiều")
        raw = image[y0:y0 + h, x0:x0 + w]
        patch = raw.astype(np.float64)

        # Đưa mọi trường hợp về "cạnh gần thẳng đứng, sáng ở bên phải": 4 hướng chỉ cần một đoạn code.
        gx = np.diff(patch, axis=1)[mask[:, 1:] & mask[:, :-1]].mean()
        gy = np.diff(patch, axis=0)[mask[1:] & mask[:-1]].mean()
        flip = abs(gy) * h > abs(gx) * w                          # so độ chênh sáng tổng, không phụ thuộc hình dạng ROI
        if flip:
            patch, mask = patch.T, mask.T
        sign = 1.0 if (gy if flip else gx) > 0 else -1.0

        edge = fit_edge(sign * patch, mask, self.edge_order)
        travel = float(np.ptp(edge(np.arange(patch.shape[0]))))
        if travel < 1:                                            # chưa đi hết một pixel thì chưa đủ mọi phần lẻ
            raise ValueError(f"Cạnh chỉ lệch {travel:.2f} px suốt chiều dài ROI, cần ít nhất 1 px. "
                             "Đặt cạnh nghiêng khoảng 3–10° (chuẩn là 5°) hoặc kéo ROI dài hơn dọc theo cạnh")
        d, esf = edge_spread(patch, mask, edge, self.oversample)
        step = 1 / self.oversample
        n_flat = max(len(esf) // 8, 1)
        contrast = abs(float(esf[-n_flat:].mean() - esf[:n_flat].mean()))
        if contrast < self.min_contrast:
            raise ValueError(f"Tương phản {contrast:.1f} thấp hơn mức tối thiểu {self.min_contrast:g}")

        half = d[-1] + step / 2
        dist = d[:-1] + step / 2                                  # hiệu hai ô kề thuộc về ranh giới giữa chúng
        lsf = sign * np.diff(esf) / step
        weighted = lsf * window(dist, half, self.window)
        sfr = sfr_from_lsf(dist, weighted, step)
        mtf_f, mtf_ny = sfr_from_lsf(dist, weighted, step, np.array([self.freq, NYQUIST]))
        mtf50 = crossing(FREQS, sfr)

        rows = np.array([0.0, (patch.shape[0] - 1) / 2, patch.shape[0] - 1.0])
        tilt = math.degrees(math.atan(float(edge.deriv()(rows[1]))))
        notes = []
        top = np.iinfo(image.dtype).max
        clipped = float(((patch <= 0) | (patch >= top))[mask].mean())
        if clipped > 0.01:
            notes.append(f"{clipped * 100:.0f} % pixel bão hòa (0 hoặc {top}): số đo không tin được")
        if mtf50 is None:
            notes.append("SFR không tụt tới 0.5: cạnh quá nét hoặc ảnh quá nhiễu")
        elif half < 1 / mtf50:
            notes.append(f"ROI hẹp so với độ mờ: nên để ít nhất {math.ceil(1 / mtf50)} px mỗi bên cạnh")

        ys = np.linspace(rows[0], rows[2], 2 if self.edge_order == 1 else 25)
        line = [(float(y + x0), float(x + y0)) if flip else (float(x + x0), float(y + y0))
                for x, y in zip(edge(ys), ys)]
        # ROI xoay: đường cạnh kéo dài hết khung bao, chỉ vẽ phần nằm trong ROI
        if isinstance(roi, RotatedRectROI):
            ys = np.linspace(rows[0], rows[2], 200)
            pts = [(y + x0, x + y0) if flip else (x + x0, y + y0) for x, y in zip(edge(ys), ys)]
            inside = [(float(a), float(b)) for a, b in pts if roi.contains(a, b)]
            line = inside if self.edge_order > 1 else inside[:1] + inside[-1:]
        label = "MTF50 —" if mtf50 is None else f"MTF50 = {mtf50:.3f}"
        label += f"\nMTF({self.freq:g}) = {mtf_f:.3f}\nnghiêng {tilt:+.2f}°"
        graphics = [Graphic("polygon", [tuple(map(float, c)) for c in outline], (242, 169, 59)),
                    Graphic("polyline", line, (90, 190, 255), label=label)]
        return ToolResult(
            self.name,
            values={"mtf50": mtf50, "mtf_f": float(mtf_f), "mtf_nyquist": float(mtf_ny), "sfr_max": float(sfr.max()),
                    "mtf50_lpmm": None if mtf50 is None or self.pixel_um is None else mtf50 * 1000 / self.pixel_um,
                    "tilt_deg": tilt, "contrast": contrast, "at_freq": self.freq,
                    "freq": FREQS.copy(), "sfr": sfr, "esf": esf, "lsf": lsf, "dist": dist},
            points=[line[len(line) // 2] if len(line) > 2 else
                    tuple((a + b) / 2 for a, b in zip(line[0], line[-1]))],
            overlay=draw_graphics(image, graphics),
            graphics=graphics,
            message=" · ".join(notes),
        )
