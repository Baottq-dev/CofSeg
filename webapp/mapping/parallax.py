"""Bù thị sai do chiều cao tán.

Phép đặt ảnh khớp các ảnh theo một mặt phẳng (phần lớn là mặt đất). Đỉnh tán cao hơn mặt phẳng đó một đoạn h nên
trong ảnh chụp thẳng đứng từ độ cao H, tán hiện xa tâm ảnh hơn chỗ thật theo tỉ lệ H / (H - h). Cùng một tán thấy ở
hai ảnh vì thế lệch nhau, và lệch càng nhiều khi tán càng xa tâm ảnh (đo trên 7 lần bay của bộ dữ liệu: trung vị
0,3–0,8 m, p90 0,9–1,35 m). Kéo mọi điểm của tán về tâm ảnh theo hệ số k = 1 - h/H trước khi đặt lên mặt bằng thì
các lượt của cùng một tán chụm lại.

k ước lượng riêng cho mỗi lần bay (không cần biết H hay h): thử k từ 0,70 tới 1,00, với mỗi k ghép các tán nguyên
của mọi cặp ảnh chồng nhau bằng láng giềng gần nhất hai chiều, chọn k có khoảng cách tâm trung vị nhỏ nhất.
Giả định ảnh chụp thẳng xuống (gimbal -90°), nên điểm thẳng đứng dưới máy bay là tâm ảnh.
"""

from __future__ import annotations

import cv2
import numpy as np

from .placement import apply

K_GRID = np.round(np.arange(0.70, 1.0001, 0.01), 2)
GATE_M = 1.5          # hai tâm xa hơn thế không coi là cùng một tán
MIN_PAIRS = 40        # ít cặp tán hơn thế thì giữ k = 1
OVERLAP = 0.15        # hai ảnh chồng nhau ít nhất 15% khung mới dùng


def shrink(k: float, W: int, H: int) -> np.ndarray:
    """Phép 2 x 3 kéo điểm ảnh về tâm ảnh theo hệ số k."""
    return np.array([[k, 0.0, (1 - k) * W / 2], [0.0, k, (1 - k) * H / 2]])


def compose(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A sau B (cả hai là phép 2 x 3)."""
    return np.hstack([A[:, :2] @ B[:, :2], (A[:, :2] @ B[:, 2] + A[:, 2])[:, None]])


def to_plan(M: np.ndarray, pts, k: float, W: int, H: int) -> np.ndarray:
    """Điểm của tán ở toạ độ ảnh -> mặt bằng, đã bù thị sai."""
    return apply(compose(M, shrink(k, W, H)), np.asarray(pts, float))


def overlapping_pairs(names, M, W, H, piece_of=None):
    corners = [[0, 0], [W, 0], [W, H], [0, H]]
    quads = {n: apply(M[n], corners).astype(np.float32) for n in names}
    area = float(cv2.contourArea(quads[names[0]])) if names else 1.0
    lo = {n: quads[n].min(0) for n in names}
    hi = {n: quads[n].max(0) for n in names}
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if piece_of is not None and piece_of[a] != piece_of[b]:
                continue
            if (lo[a] > hi[b]).any() or (lo[b] > hi[a]).any():
                continue
            inter, _ = cv2.intersectConvexConvex(quads[a].reshape(-1, 1, 2), quads[b].reshape(-1, 1, 2))
            if inter / area >= OVERLAP:
                out.append((a, b))
    return out


def _distances(pairs, M, cents, k, W, H):
    d = []
    for a, b in pairs:
        A = to_plan(M[a], cents[a], k, W, H)
        B = to_plan(M[b], cents[b], k, W, H)
        D = np.linalg.norm(A[:, None] - B[None], axis=2)
        ia, ib = D.argmin(1), D.argmin(0)
        d += [D[p, q] for p, q in enumerate(ia) if ib[q] == p and D[p, q] < GATE_M]
    return np.asarray(d)


def fit(names, M, cents: dict, W: int, H: int, piece_of=None) -> dict:
    """cents: {ảnh: tâm các tán không chạm mép ảnh (N x 2, toạ độ ảnh)}. Trả k và khoảng cách trước/sau."""
    names = [n for n in names if len(cents.get(n, ())) > 0]
    pairs = overlapping_pairs(names, M, W, H, piece_of)
    base = _distances(pairs, M, cents, 1.0, W, H)
    res = dict(k=1.0, image_pairs=len(pairs), crown_pairs=int(len(base)),
               median_before=round(float(np.median(base)), 3) if len(base) else None, median_after=None)
    if len(base) < MIN_PAIRS:
        res["median_after"] = res["median_before"]
        return res
    best = (float(np.median(base)), 1.0, base)
    for k in K_GRID:
        d = _distances(pairs, M, cents, float(k), W, H)
        if len(d) >= MIN_PAIRS and float(np.median(d)) < best[0]:
            best = (float(np.median(d)), float(k), d)
    res.update(k=best[1], median_after=round(best[0], 3), p90_before=round(float(np.percentile(base, 90)), 3),
               p90_after=round(float(np.percentile(best[2], 90)), 3))
    return res
