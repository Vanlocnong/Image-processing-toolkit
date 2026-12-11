"""CaliperTool — dò cạnh subpixel dọc một hướng quét (tương đương Cognex Caliper).

Năm bước, mỗi bước là một hàm nhỏ test riêng được:

    ảnh trong ROI ──project_profile──▶ profile 1D p[i]   (trung bình ⟂ hướng quét, giảm nhiễu)
                  ──gradient─────────▶ g[i]              (cạnh = chỗ độ sáng đổi nhanh nhất)
                  ──find_peaks───────▶ các đỉnh của |g|  (dấu của g = polarity)
                  ──subpixel_parabola▶ i + δ             (đỉnh thật nằm giữa hai pixel)
                  ──pair_edges───────▶ bề rộng           (chỉ khi mode="pair")

Quy ước tọa độ: tâm pixel là số nguyên (pixel 150 phủ từ 149.5 đến 150.5).

Hai loại ROI:
    RectROI         quét theo trục x hoặc y của ảnh, dùng thẳng pixel (không nội suy).
                    pos = tọa độ ảnh (cột nếu direction="x", hàng nếu "y").
    RotatedRectROI  quét theo trục riêng của ROI: direction="x" là trục u (width), "y" là trục v.
                    Ảnh được lấy mẫu lại trên lưới xoay bằng nội suy song tuyến.
                    pos = khoảng cách có dấu từ tâm ROI dọc hướng quét (giống Cognex).
Mọi cạnh đều có thêm "x", "y": tọa độ ảnh của điểm cạnh trên đường giữa ROI.
Nên đặt ROI sao cho cạnh cách hai đầu ROI ít nhất vài pixel (khoảng 3·filter_sigma + 3):
sát mép thì bộ lọc thiếu dữ liệu một phía và vị trí bị kéo lệch.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..core.roi import ROI, RectROI, RotatedRectROI
from ..core.tool import Tool, ToolResult

DARK_TO_LIGHT = "dark_to_light"
LIGHT_TO_DARK = "light_to_dark"
POLARITIES = (DARK_TO_LIGHT, LIGHT_TO_DARK, "any")


def project_profile(patch: np.ndarray, direction: str = "x") -> np.ndarray:
    """Ép vùng ảnh 2D thành profile 1D: trung bình theo phương vuông góc hướng quét.

    Nhiễu giữa các hàng độc lập nhau nên trung bình N hàng giảm nhiễu √N lần,
    còn cạnh (giống nhau ở mọi hàng) thì giữ nguyên.
    """
    return patch.mean(axis=0 if direction == "x" else 1, dtype=np.float64)


def gradient(profile: np.ndarray, filter_sigma: float = 0.0) -> np.ndarray:
    """Đạo hàm bằng sai phân trung tâm: g[i] = (p[i+1] − p[i−1]) / 2.

    Không dùng np.diff: p[i+1] − p[i] thuộc về vị trí i + 0.5, gây lệch nửa pixel.
    filter_sigma > 0: làm mịn Gauss trước; kernel đối xứng nên không dời cạnh.
    """
    p = np.asarray(profile, dtype=np.float64)
    if filter_sigma > 0:
        p = cv2.GaussianBlur(p.reshape(1, -1), (0, 0), filter_sigma,
                             borderType=cv2.BORDER_REPLICATE).ravel()
    g = np.zeros_like(p)
    g[1:-1] = (p[2:] - p[:-2]) / 2
    return g


def edge_contrast(g: np.ndarray, i: int) -> float:
    """Độ chênh mức xám qua cạnh tại đỉnh i.

    Cộng gradient = tích phân ngược lại thành độ chênh cường độ. Đi từ đỉnh ra hai phía,
    dừng khi gradient còn dưới 5% đỉnh (hoặc đổi dấu), tức là đã ra khỏi cạnh.
    Cũng dừng khi gradient tăng trở lại: đó là sườn của đỉnh khác. Thiếu điều kiện này thì
    một gợn nhiễu nhỏ ở chân cạnh thật sẽ "leo" sang cạnh thật và nhận nhầm tương phản của nó.
    """
    s = np.sign(g[i])
    stop = 0.05 * abs(g[i])
    lo = hi = i
    while lo > 0 and stop < s * g[lo - 1] <= s * g[lo]:
        lo -= 1
    while hi < len(g) - 1 and stop < s * g[hi + 1] <= s * g[hi]:
        hi += 1
    return float(abs(g[lo:hi + 1].sum()))


def find_peaks(g: np.ndarray, polarity: str = "any", contrast_threshold: float = 10.0) -> list[int]:
    """Chỉ số mọi đỉnh gradient đúng polarity và đủ tương phản, theo thứ tự hướng quét."""
    peaks = []
    # g[0] và g[-1] không tính được sai phân trung tâm, nên cả 3 điểm i−1, i, i+1
    # phải nằm trong [1, n−2].
    for i in range(2, len(g) - 2):
        rising = g[i] > 0
        if g[i] == 0 or (polarity == DARK_TO_LIGHT and not rising) or (polarity == LIGHT_TO_DARK and rising):
            continue
        s = 1 if rising else -1
        # Một bên ">" một bên ">=": hai mẫu bằng nhau (cạnh đúng giữa hai pixel) chỉ tính một đỉnh.
        if s * g[i] > s * g[i - 1] and s * g[i] >= s * g[i + 1]:
            if edge_contrast(g, i) >= contrast_threshold:
                peaks.append(i)
    return peaks


def subpixel_parabola(g_minus: float, g0: float, g_plus: float) -> float:
    """Độ lệch δ của đỉnh parabol đi qua 3 điểm (−1, g₋), (0, g₀), (+1, g₊).

    Dùng được cho cả đỉnh dương lẫn đỉnh âm. Nếu g₀ là cực trị thì |δ| ≤ 0.5.
    """
    denom = g_minus - 2 * g0 + g_plus
    return 0.0 if denom == 0 else float((g_minus - g_plus) / (2 * denom))


def pair_edges(edges: list[dict], polarity: str = "any",
               expected_width: float | None = None) -> tuple[dict, dict] | None:
    """Chọn một cặp (A, B) gồm hai cạnh kế nhau, ngược polarity. None nếu không có.

    polarity là của cạnh A: dark_to_light = thanh sáng, light_to_dark = thanh/khe tối, any = cả hai.
    Có expected_width: lấy cặp có bề rộng gần nhất. Không có: lấy cặp tương phản cao nhất
    (tính theo cạnh yếu hơn trong cặp).
    """
    pairs = [(a, b) for a, b in zip(edges, edges[1:])
             if a["polarity"] != b["polarity"] and polarity in ("any", a["polarity"])]
    if not pairs:
        return None
    if expected_width is not None:
        return min(pairs, key=lambda ab: abs(ab[1]["pos"] - ab[0]["pos"] - expected_width))
    return max(pairs, key=lambda ab: min(ab[0]["contrast"], ab[1]["contrast"]))


class CaliperTool(Tool):
    """Dò cạnh (mode="edges") hoặc đo bề rộng giữa một cặp cạnh (mode="pair").

    direction           RectROI: "x" quét trái→phải (tìm cạnh dọc), "y" quét trên→dưới (cạnh ngang).
                        RotatedRectROI: "x" quét theo trục u (width) của ROI, "y" theo trục v.
    polarity            loại cạnh cần tìm; ở mode="pair" là polarity của cạnh thứ nhất.
    filter_sigma        độ mịn Gauss trên profile (px), 0 = tắt.
    contrast_threshold  độ chênh mức xám tối thiểu qua cạnh.
    max_edges           mode="edges": chỉ giữ N cạnh tương phản cao nhất. mode="pair" không dùng.
    expected_width      mode="pair": ưu tiên cặp có bề rộng gần giá trị này (px).

    Kết quả: values["edges"] = [{pos, polarity, contrast, x, y}] theo hướng quét (mode="pair": đúng 2 cạnh
    của cặp được chọn), values["width"] (None nếu không có cặp), values["profile"], values["gradient"],
    values["origin"] (pos của profile[0]). Không thấy cạnh thì success vẫn True, edges = [].
    """
    name = "Caliper"

    def __init__(self, direction: str = "x", polarity: str = "any", filter_sigma: float = 1.0,
                 contrast_threshold: float = 10.0, max_edges: int | None = None,
                 mode: str = "edges", expected_width: float | None = None):
        if direction not in ("x", "y"):
            raise ValueError('direction phải là "x" hoặc "y"')
        if polarity not in POLARITIES:
            raise ValueError(f"polarity phải là một trong {POLARITIES}")
        if mode not in ("edges", "pair"):
            raise ValueError('mode phải là "edges" hoặc "pair"')
        if filter_sigma < 0 or contrast_threshold < 0:
            raise ValueError("filter_sigma và contrast_threshold phải >= 0")
        if max_edges is not None and max_edges < 1:
            raise ValueError("max_edges phải >= 1")
        self.direction = direction
        self.polarity = polarity
        self.filter_sigma = filter_sigma
        self.contrast_threshold = contrast_threshold
        self.max_edges = max_edges
        self.mode = mode
        self.expected_width = expected_width

    def _process(self, image: np.ndarray, roi: ROI | None) -> ToolResult:
        if roi is None:
            roi = RectROI(0, 0, image.shape[1], image.shape[0])
        patch, origin, to_xy, across, outline = self._sample(image, roi)
        scan_x = self.direction == "x"
        length = patch.shape[1] if scan_x else patch.shape[0]
        if length < 5:
            raise ValueError(f"ROI quá ngắn theo hướng quét ({length} px), cần ít nhất 5 px")

        profile = project_profile(patch, self.direction)
        g = gradient(profile, self.filter_sigma)
        # Chế độ cặp cần thấy cả hai polarity thì mới ghép được.
        wanted = "any" if self.mode == "pair" else self.polarity
        edges = [{
            "pos": origin + i + subpixel_parabola(g[i - 1], g[i], g[i + 1]),
            "polarity": DARK_TO_LIGHT if g[i] > 0 else LIGHT_TO_DARK,
            "contrast": edge_contrast(g, i),
        } for i in find_peaks(g, wanted, self.contrast_threshold)]

        width = None
        message = ""
        if self.mode == "pair":
            pair = pair_edges(edges, self.polarity, self.expected_width)
            edges = list(pair) if pair else []
            if pair:
                width = pair[1]["pos"] - pair[0]["pos"]
            else:
                message = "Không tìm thấy cặp cạnh"
        else:
            if self.max_edges is not None:
                edges = sorted(edges, key=lambda e: -e["contrast"])[:self.max_edges]
                edges.sort(key=lambda e: e["pos"])
            if not edges:
                message = "Không tìm thấy cạnh"

        # Điểm đại diện của cạnh: trên đường giữa ROI theo phương chiếu.
        mid = (across[0] + across[1]) / 2
        for e in edges:
            e["x"], e["y"] = to_xy(e["pos"], mid)
        points = [(e["x"], e["y"]) for e in edges]
        return ToolResult(
            self.name,
            values={"edges": edges, "width": width, "profile": profile, "gradient": g, "origin": origin},
            points=points,
            overlay=self._draw(image, outline, to_xy, across, edges, width),
            message=message,
        )

    def _sample(self, image: np.ndarray, roi: ROI):
        """Đưa mọi loại ROI về cùng một dạng.

        Trả về:
            patch    ảnh con 2D, cột = trục u (direction "x"), hàng = trục v
            origin   tọa độ quét của profile[0], để pos = origin + chỉ số
            to_xy    hàm (pos, across) → (x, y) trong ảnh
            across   (min, max) theo phương chiếu, để vẽ đường cạnh hết bề ngang ROI
            outline  4 góc ROI (x, y) để vẽ
        """
        scan_x = self.direction == "x"
        if isinstance(roi, RectROI):
            x, y, w, h = roi.clipped_bbox(image.shape)
            origin = x if scan_x else y
            across = (y, y + h - 1) if scan_x else (x, x + w - 1)
            outline = np.array([[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]], float)

            def to_xy(pos, a):
                return (float(pos), float(a)) if scan_x else (float(a), float(pos))
            return roi.crop(image), origin, to_xy, across, outline

        if isinstance(roi, RotatedRectROI):
            us, vs, _, _ = roi.sample_grid()
            patch = roi.sample(image)  # lỗi nếu ROI ra ngoài ảnh: không đo trên dữ liệu bịa
            scan, other = (us, vs) if scan_x else (vs, us)

            def to_xy(pos, a):
                u, v = (pos, a) if scan_x else (a, pos)
                x, y = roi.to_image(u, v)
                return float(x), float(y)
            return patch, float(scan[0]), to_xy, (float(other[0]), float(other[-1])), roi.corners()

        raise TypeError(f"Caliper cần RectROI hoặc RotatedRectROI, nhận được {type(roi).__name__}")

    def _draw(self, image, outline, to_xy, across, edges, width) -> np.ndarray:
        """Ảnh BGR: ROI màu cam, cạnh tối→sáng xanh lá, sáng→tối đỏ, bề rộng vàng."""
        gray = image if image.dtype == np.uint8 else cv2.normalize(
            image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        shift = 4  # OpenCV nhận tọa độ nguyên; nhân 2^4 để vẽ được vị trí lẻ 1/16 px

        def fix(pt):
            return tuple(int(round(c * (1 << shift))) for c in pt)

        def line(p, q, color):
            cv2.line(out, fix(p), fix(q), color, 1, cv2.LINE_AA, shift)

        cv2.polylines(out, [np.array([fix(c) for c in outline], np.int32)], True, (59, 169, 242), 1,
                      cv2.LINE_AA, shift)
        for e in edges:
            color = (80, 200, 60) if e["polarity"] == DARK_TO_LIGHT else (60, 60, 230)
            line(to_xy(e["pos"], across[0]), to_xy(e["pos"], across[1]), color)
        if width is not None:
            mid = (across[0] + across[1]) / 2
            line(to_xy(edges[0]["pos"], mid), to_xy(edges[1]["pos"], mid), (0, 220, 255))
        return out
