"""Chọn chỗ đặt nhãn trên ảnh sao cho không nhãn nào đè lên nhãn nào (không phụ thuộc Qt).

Bài toán "đặt nhãn bản đồ" (label placement): tìm lời giải tối ưu tuyệt đối thì chậm (NP-khó), nên dùng cách tham lam:

    1. Xếp nhãn theo độ quan trọng (bước đang chọn, KHÔNG ĐẠT, tên bước...), đặt lần lượt.
    2. Mỗi nhãn thử ~100 vị trí quanh hình của nó: 12 hướng × nhiều khoảng cách, từ gần ra xa.
    3. Bỏ vị trí tràn khỏi khung nhìn hoặc đè nhãn đã đặt (LUẬT CỨNG).
    4. Trong số còn lại lấy chỗ rẻ nhất: gần hình, che ít nét vẽ, đường dẫn không cắt nhãn khác (ƯU TIÊN MỀM).
    5. Hết chỗ thì không vẽ, và báo số nhãn bị ẩn: thà thiếu có báo còn hơn chồng lên nhau.

"Che ít nét vẽ" đếm bằng lưới ô 6 px + ảnh tích phân (như NCC buổi 7) nên hỏi mỗi hình chữ nhật chỉ tốn 4 phép đọc.
Mọi tọa độ ở đây là px màn hình của khung nhìn.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CELL = 6                                   # cạnh ô lưới đếm nét vẽ
PAD = 3                                    # khoảng hở tối thiểu giữa hai nhãn
GAPS = (8, 20, 36, 56, 80, 110, 150, 200, 260)
LEADER_MIN = 12                            # nhãn cách hình xa hơn mức này thì kẻ đường dẫn
COST_COVER = 6.0                           # phạt mỗi ô có nét vẽ bị che
COST_CROSS = 150.0                         # phạt đường dẫn cắt qua nhãn / nhãn đè đường dẫn
COST_INSIDE = 60.0                         # phạt đặt nhãn bên trong hình (chỉ dùng khi quanh hình hết chỗ)
MAX_LABELS = 80                            # nhiều hơn thì người xem cũng không đọc nổi, và vẽ bị giật khi kéo ảnh
KEEP_BONUS = 40.0                          # thưởng giữ vị trí cũ: kéo ảnh không làm nhãn nhảy


@dataclass
class Item:
    key: int
    size: tuple[float, float]              # (rộng, cao)
    points: np.ndarray                     # điểm của hình mà nhãn chú thích
    rank: int = 0                          # nhỏ = đặt trước

    def visible_points(self, view) -> np.ndarray:
        p = self.points
        return p[(p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] <= view[0]) & (p[:, 1] <= view[1])]

    def visible(self, view) -> bool:
        return len(self.visible_points(view)) > 0


@dataclass
class Placed:
    rect: tuple[float, float, float, float]                       # x, y, rộng, cao
    slot: int                                                     # số thứ tự vị trí đã chọn
    leader: tuple[tuple[float, float], tuple[float, float]] | None = None


def densify(points: np.ndarray, step: float = CELL, bounds=None) -> np.ndarray:
    """Chèn điểm dọc đường gấp khúc để hai điểm liền nhau cách ≤ step. Đoạn dài quá thì chỉ chia phần trong `bounds`."""
    if len(points) < 2:
        return points
    a, d = points[:-1], np.diff(points, axis=0)
    t0, t1 = np.zeros(len(a)), np.ones(len(a))
    if bounds is not None:
        t0, t1 = _clip(a, d, bounds)
        keep = t0 <= t1
        if not keep.any():
            return points
        a, d, t0, t1 = a[keep], d[keep], t0[keep], t1[keep]
    n = np.maximum(np.ceil(np.hypot(d[:, 0], d[:, 1]) * (t1 - t0) / step), 1).astype(int)
    seg = np.repeat(np.arange(len(a)), n + 1)                      # điểm nào thuộc đoạn nào
    k = np.arange(len(seg)) - np.repeat(np.cumsum(n + 1) - (n + 1), n + 1)      # 0..n trong từng đoạn
    t = t0[seg] + (t1 - t0)[seg] * k / n[seg]
    return a[seg] + d[seg] * t[:, None]


def _clip(a, d, bounds) -> tuple[np.ndarray, np.ndarray]:
    """Mỗi đoạn a + t·d nằm trong khung (0, 0, w, h) với t từ đâu tới đâu (Liang–Barsky). Ngoài khung thì t0 > t1."""
    t0, t1 = np.zeros(len(a)), np.ones(len(a))
    for i in (0, 1):
        flat = np.abs(d[:, i]) < 1e-12
        safe = np.where(flat, 1.0, d[:, i])
        u, v = -a[:, i] / safe, (bounds[i] - a[:, i]) / safe
        outside = flat & ((a[:, i] < 0) | (a[:, i] > bounds[i]))
        t0 = np.where(flat, t0, np.maximum(t0, np.minimum(u, v)))
        t1 = np.where(flat, np.where(outside, -1.0, t1), np.minimum(t1, np.maximum(u, v)))
    return t0, t1


def _candidates(box, size) -> tuple[np.ndarray, np.ndarray]:
    """Góc trên trái của mọi vị trí thử quanh `box` = (x0, y0, x1, y1), kèm chi phí khoảng cách."""
    x0, y0, x1, y1 = box
    w, h = size
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    pos, cost = [], []
    for g in GAPS:
        L, R, T, B = x0 - g - w, x1 + g, y0 - g - h, y1 + g
        for k, p in enumerate(((R, T), (R, cy - h / 2), (cx - w / 2, T), (cx - w / 2, B), (L, cy - h / 2), (L, T),
                               (R, B), (L, B), (x0, T), (x1 - w, T), (x0, B), (x1 - w, B))):
            pos.append(p)
            cost.append(g + 0.5 * k)
    for p in ((x0 + 6, y0 + 6), (x1 - w - 6, y0 + 6), (x0 + 6, y1 - h - 6), (x1 - w - 6, y1 - h - 6),
              (cx - w / 2, y0 + 6), (cx - w / 2, y1 - h - 6)):
        pos.append(p)
        cost.append(COST_INSIDE)
    return np.array(pos, float), np.array(cost, float)


def _overlaps(pos, size, rects, pad=PAD) -> np.ndarray:
    """(số vị trí, số nhãn đã đặt): True nếu hai hình chữ nhật chồng nhau (kể cả khoảng hở)."""
    r = np.asarray(rects, float).reshape(-1, 4)
    x, y = pos[:, :1], pos[:, 1:]
    return ((x < r[:, 0] + r[:, 2] + pad) & (r[:, 0] < x + size[0] + pad)
            & (y < r[:, 1] + r[:, 3] + pad) & (r[:, 1] < y + size[1] + pad))


def _segment_hits(p, q, rects) -> np.ndarray:
    """Đoạn p→q có đi qua từng hình chữ nhật không (lấy mẫu mỗi ~4 px, đủ cho việc xếp chữ)."""
    r = np.asarray(rects, float).reshape(-1, 4)
    n = int(np.hypot(q[0] - p[0], q[1] - p[1]) / 4) + 2
    s = np.linspace(p, q, n)
    x, y = s[:, :1], s[:, 1:]
    return ((x > r[:, 0]) & (x < r[:, 0] + r[:, 2]) & (y > r[:, 1]) & (y < r[:, 1] + r[:, 3])).any(axis=0)


def _leader(rect, points):
    """Đoạn ngắn nhất từ mép nhãn tới hình."""
    x, y, w, h = rect
    near = np.column_stack([np.clip(points[:, 0], x, x + w), np.clip(points[:, 1], y, y + h)])
    d = np.hypot(*(near - points).T)
    i = int(d.argmin())
    return tuple(near[i]), tuple(points[i]), float(d[i])


def place(items: list[Item], view: tuple[int, int], obstacles: list[np.ndarray],
          memory: dict | None = None, taken: list[tuple] = ()) -> dict[int, Placed]:
    """Trả về {key: Placed}. Nhãn không có hình trong khung nhìn hoặc hết chỗ thì không có mặt trong kết quả.

    memory  {key: số thứ tự vị trí} của lần trước; taken = các hình chữ nhật (x, y, rộng, cao) không được đè lên."""
    W, H = view
    nx, ny = W // CELL + 2, H // CELL + 2
    grid = np.zeros((ny, nx))
    if obstacles:
        p = np.vstack([o for o in obstacles if len(o)] or [np.empty((0, 2))])
        p = p[(p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < W) & (p[:, 1] < H)]
        np.add.at(grid, ((p[:, 1] // CELL).astype(int), (p[:, 0] // CELL).astype(int)), 1)
    integral = np.pad(np.minimum(grid, 3).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    memory = memory or {}
    out: dict[int, Placed] = {}
    rects: list[tuple] = list(taken)
    leaders: list[tuple] = []
    for it in sorted(items, key=lambda i: (i.rank, i.key)):
        if len(out) >= MAX_LABELS:
            break
        seen = it.visible_points(view)
        if not len(seen):
            continue
        w, h = it.size
        pos, cost = _candidates((*seen.min(0), *seen.max(0)), it.size)
        ok = (pos[:, 0] >= 2) & (pos[:, 1] >= 2) & (pos[:, 0] + w <= W - 2) & (pos[:, 1] + h <= H - 2)
        if rects:
            ok &= ~_overlaps(pos, it.size, rects).any(axis=1)
        if not ok.any():
            continue
        idx = np.flatnonzero(ok)
        c = pos[idx]
        i0, j0 = (c[:, 0] // CELL).astype(int), (c[:, 1] // CELL).astype(int)
        i1, j1 = ((c[:, 0] + w) // CELL).astype(int) + 1, ((c[:, 1] + h) // CELL).astype(int) + 1
        cover = integral[j1, i1] - integral[j0, i1] - integral[j1, i0] + integral[j0, i0]
        total = cost[idx] + COST_COVER * cover
        total[idx == memory.get(it.key, -1)] -= KEEP_BONUS
        if leaders:
            boxes = np.column_stack([c, np.broadcast_to(it.size, c.shape)])
            total += COST_CROSS * sum(_segment_hits(a, b, boxes) for a, b in leaders)
        # Đường dẫn chỉ biết khi đã có vị trí: xét từ chỗ rẻ nhất, dừng khi không chỗ nào còn rẻ hơn được nữa.
        best, best_cost = None, np.inf
        for n in np.argsort(total, kind="stable"):
            if total[n] >= best_cost:
                break
            rect = (*map(float, c[n]), float(w), float(h))
            a, b, d = _leader(rect, seen)
            extra = COST_CROSS * int(_segment_hits(a, b, rects).sum()) if rects and d > LEADER_MIN else 0.0
            if total[n] + extra < best_cost:
                best_cost = total[n] + extra
                best = Placed(rect, int(idx[n]), (a, b) if d > LEADER_MIN else None)
        out[it.key] = best
        rects.append(best.rect)
        if best.leader:
            leaders.append(best.leader)
    return out
