"""Từ lời giải đặt ảnh và các lượt tán đến các lớp bản đồ: ảnh ghép độ phân giải giảm (ghép theo tán),
vết phủ, độ tin cậy, bảng ruộng, sai số đặt ảnh. Toạ độ ra là mét trên mặt bằng, trục y hướng xuống.
Lớp đa giác từng tán ở crowns.py.

Các mảng (thành phần liên thông) đặt cạnh nhau, cách nhau ít nhất GAP_M, gốc mỗi mảng là bội của 15 m.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .placement import GSD, apply

DS = 8                 # ảnh ghép co 1/8: ~4,7 cm/px
GAP_M = 15.0
ALIGN_M = 15.0
BORDER_PX = 6          # tán chạm mép ảnh trong khoảng này là tán bị cắt
PAIR_GATE_M = 1.5
MARGIN_M = 0.05        # viền dán quanh tán đại diện và quanh mặt nạ tán khi chọn nền: phủ sai lệch mép mặt nạ (1–8 điểm ảnh gốc)
LOAD_WORKERS = 4       # luồng đọc ảnh gốc cho ảnh ghép 1/8 (imread nhả GIL)
LEVELS = [(0.02, 0, "no flowers"), (0.10, 1, "few flowers"), (0.30, 2, "many flowers"), (9.0, 3, "very many flowers")]


def level(cov: float) -> int:
    for hi, k, _ in LEVELS:
        if cov < hi:
            return k
    return 3


def layout(comps, G, W, H):
    """Gốc (mét) của từng mảng trên mặt bằng chung: xếp theo hàng, mảng to trước."""
    boxes = []
    for comp in comps:
        q = np.vstack([apply(G[n], [[0, 0], [W, 0], [W, H], [0, H]]) for n in comp]) * GSD
        boxes.append((q.min(0), q.max(0)))
    width_cap = max(150.0, (boxes[0][1] - boxes[0][0])[0] + 1) if boxes else 150.0
    x, y, row_h = 0.0, 0.0, 0.0
    offs = []
    for lo, hi in boxes:
        w, h = hi - lo
        if x > 0 and x + w > width_cap:
            x, y = 0.0, y + row_h + GAP_M
            y = math.ceil(y / ALIGN_M) * ALIGN_M
            row_h = 0.0
        offs.append(np.array([x, y]) - lo)  # điểm mặt bằng (m) + off = toạ độ bản đồ
        x = math.ceil((x + w + GAP_M) / ALIGN_M) * ALIGN_M
        row_h = max(row_h, h)
    total = np.array([max(1.0, max((hi - lo + o + lo)[0] for (lo, hi), o in zip(boxes, offs))),
                      max(1.0, max((hi - lo + o + lo)[1] for (lo, hi), o in zip(boxes, offs)))]) if boxes else np.ones(2)
    return offs, total


def to_map(G_img, off):
    """Phép đồng dạng pixel ảnh -> mét bản đồ."""
    M = G_img.copy() * GSD
    M[:, 2] += off
    return M


def paste_crowns(pri, tid, reps, A, rad, kern, valid_of):
    """Tô vùng dán của các tán đại diện của một ảnh lên lưới ưu tiên `pri` (nhỏ thắng): lõi tán (đa giác của mô hình)
    có ưu tiên d = khoảng cách tâm tán tới tâm ảnh, viền rộng `rad` điểm quanh tán có ưu tiên 10 + d, nên viền của tán
    này không bao giờ đè lên lõi của tán khác. A: toạ độ ảnh gốc -> lưới. valid_of(x0, y0, h, w): điểm nào của khung
    lưới có ảnh. tid nhận số cây ở lõi."""
    hh, ww = pri.shape
    for t, p, d in sorted(reps, key=lambda r: -r[2]):   # trong một ảnh: tán gần tâm vẽ sau, thắng
        q = apply(A, p)
        x0, y0 = np.floor(q.min(0)).astype(int) - rad - 1
        x1, y1 = np.ceil(q.max(0)).astype(int) + rad + 2
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, ww), min(y1, hh)
        if x1 <= x0 or y1 <= y0:
            continue
        mi = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mi, [np.round((q - [x0, y0]) * 4).astype(np.int32)], 1, shift=2)
        ok = valid_of(x0, y0, y1 - y0, x1 - x0)
        md = cv2.dilate(mi, kern).astype(bool) & ok
        inn = mi.astype(bool) & ok
        sl, ts = pri[y0:y1, x0:x1], tid[y0:y1, x0:x1]
        mar = md & (sl > 10 + d)
        sl[mar] = 10 + d
        sl[inn] = d
        ts[inn] = t


def inside_fn(A, W, H):
    """valid_of cho paste_crowns: điểm (x, y) của lưới nằm trong khung ảnh gốc qua phép ngược của A."""
    Ai = cv2.invertAffineTransform(np.asarray(A, np.float64))

    def f(x0, y0, h, w):
        yy, xx = np.mgrid[y0:y0 + h, x0:x0 + w].astype(np.float64)
        u = Ai[0, 0] * xx + Ai[0, 1] * yy + Ai[0, 2]
        v = Ai[1, 0] * xx + Ai[1, 1] * yy + Ai[1, 2]
        return (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return f


def ellipse(rad: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))


def mosaic_and_cover(names, M, paths, W, H, size_m, obs=None, reps=None, k: float = 1.0):
    """Ảnh ghép (co 1/DS) và số ảnh phủ mỗi điểm.

    Không có obs: mỗi điểm lấy từ ảnh có tâm gần nhất.
    Có obs và reps (ghép theo tán):
      1. nền lấy từ phần đất của ảnh có tâm gần nhất; điểm nằm trong một tán của ảnh (mặt nạ của mô hình nới
         MARGIN_M) chỉ được dùng khi không ảnh nào thấy đất ở đó, nên đường nối giữa hai ảnh đi qua khe đất;
      2. mỗi tán đại diện (reps[t]: chỉ số trong obs của cây t) dán trọn từ ảnh của nó, kèm viền MARGIN_M, ở vị trí đã
         bù thị sai (hệ số k, parallax.py), nên tán không bị đường nối cắt. Chỗ hai tán chồng nhau thì tán nhìn gần
         tâm ảnh hơn thắng; lõi tán luôn thắng viền của tán khác.
    Trả thêm `owner`: mỗi điểm thuộc lõi tán của cây nào (-1 nếu không).

    Từ 23/11 (docs/10_web_trien_khai/tang_toc_ghep_ban_do_2026-11-22/thu_nghiem/ket_qua.md, mục 9): ảnh vẫn biến đổi
    trên cả khung ảnh ghép như trước (dời gốc khung làm warpAffine làm tròn khác), nhưng phép ghép của mỗi ảnh chỉ chạy
    trong khung chữ nhật ảnh đó phủ tới: ngoài khung, trọng số đã biến đổi bằng đúng 0 và lưới ưu tiên tán vẫn là vô cực.
    Ảnh gốc đọc song song (LOAD_WORKERS luồng, đọc trước), thứ tự ghép giữ nguyên. Kết quả giống hệt từng phần tử bản cũ
    (webapp/tests/_layers_cu_2026_11_23.py).
    """
    from .crowns import view_offset
    from .parallax import compose, shrink

    px = GSD * DS
    size = (int(math.ceil(size_m[0] / px)) + 1, int(math.ceil(size_m[1] / px)) + 1)
    canvas = np.full((size[1], size[0], 3), (228, 233, 231), np.uint8)  # màu nền của trang (#e7e9e4), không phải đen
    best = np.zeros((size[1], size[0]), np.float32)
    cnt = np.zeros((size[1], size[0]), np.uint16)
    w, h = W // DS, H // DS
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wmap = 1.0 - np.maximum(np.abs(xx - w / 2) / (w / 2), np.abs(yy - h / 2) / (h / 2)) + 1e-3
    crowns_of, reps_of = defaultdict(list), defaultdict(list)
    for o in obs or []:
        crowns_of[o["img"]].append(o["poly_img"])
    for t, i in enumerate(reps or []):
        reps_of[obs[i]["img"]].append((t, obs[i]["poly_img"], view_offset(obs[i]["poly_img"], W, H)))
    rad = max(1, round(MARGIN_M / px))
    kern = ellipse(rad)
    S = shrink(k, W, H)
    owner = np.full((size[1], size[0]), -1, np.int32)
    crown_px = np.zeros_like(canvas) if reps else None
    crown_pri = np.full((size[1], size[0]), np.inf, np.float32) if reps else None
    pri = np.full((size[1], size[0]), np.inf, np.float32) if reps else None   # trả về vô cực sau mỗi ảnh
    tid = np.full((size[1], size[0]), -1, np.int32) if reps else None

    def load(n):
        return cv2.resize(cv2.imread(str(paths[n])), (w, h), interpolation=cv2.INTER_AREA)

    with ThreadPoolExecutor(LOAD_WORKERS) as ex:
        ahead = deque(ex.submit(load, n) for n in names[:2 * LOAD_WORKERS])
        for j, n in enumerate(names):
            im = ahead.popleft().result()
            if j + 2 * LOAD_WORKERS < len(names):
                ahead.append(ex.submit(load, names[j + 2 * LOAD_WORKERS]))
            A = M[n] / px          # pixel ảnh gốc -> pixel ảnh ghép
            A2 = A.copy()
            A2[:, :2] *= DS        # pixel ảnh thu nhỏ -> pixel ảnh ghép
            wt = wmap
            if crowns_of.get(n):
                cm = np.zeros((h, w), np.uint8)
                cv2.fillPoly(cm, [np.round(np.asarray(p) / DS).astype(np.int32) for p in crowns_of[n]], 1)
                wt = wmap + (1.0 - cv2.dilate(cm, kern)).astype(np.float32)   # đất 1..2, tán 0..1
            warped = cv2.warpAffine(im, A2, size, flags=cv2.INTER_LINEAR, borderValue=0)
            ww = cv2.warpAffine(wt, A2, size, flags=cv2.INTER_LINEAR, borderValue=0)
            # điểm có trọng số khác 0 lấy mẫu trong (-1, w) x (-1, h) của ảnh thu nhỏ (nội suy song tuyến)
            r = _box(apply(A2, [[-1, -1], [w, -1], [w, h], [-1, h]]), 2, size)
            if r is not None:
                wr, br = ww[r], best[r]
                upd = wr > br
                canvas[r][upd] = warped[r][upd]
                np.maximum(br, wr, out=br)
                cnt[r] += wr > 0
            if reps_of.get(n):
                Ak = compose(M[n], S) / px
                A2k = Ak.copy()
                A2k[:, :2] *= DS
                paste_crowns(pri, tid, reps_of[n], Ak, rad, kern, inside_fn(Ak, W, H))
                # paste_crowns chỉ tô trong khung quanh từng tán (cùng công thức ở đây)
                q = np.vstack([apply(Ak, p) for _, p, _ in reps_of[n]])
                r = _box(q, rad + 2, size)
                if r is None:
                    continue
                pr, cr = pri[r], crown_pri[r]
                sel = pr < cr
                if sel.any():
                    warped_k = cv2.warpAffine(im, A2k, size, flags=cv2.INTER_LINEAR, borderValue=0)
                    crown_px[r][sel] = warped_k[r][sel]
                    cr[sel] = pr[sel]
                    owner[r][sel] = np.where(pr[sel] < 10, tid[r][sel], -1)
                pr[...] = np.inf
                tid[r] = -1
    if reps:
        on = crown_pri < np.inf
        canvas[on] = crown_px[on]
    return canvas, cnt, px, owner


def _box(q, pad: int, size):
    """Lát cắt (hàng, cột) của khung chữ nhật chứa các điểm q, nới pad điểm, cắt theo khung ảnh ghép; None nếu rỗng."""
    x0, y0 = np.floor(q.min(0)).astype(int) - pad
    x1, y1 = np.ceil(q.max(0)).astype(int) + pad + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, size[0]), min(y1, size[1])
    if x1 <= x0 or y1 <= y0:
        return None
    return slice(y0, y1), slice(x0, x1)


def placement_error(names, M, obs, edges_set, W, H):
    """Sai số đặt ảnh: với mọi cặp ảnh chồng nhau >= 15% khung, ghép tán nguyên bằng láng giềng gần nhất
    hai chiều và đo khoảng cách tâm trên mặt bằng (m), như bước s4 của nghiên cứu."""
    by = defaultdict(list)
    for o in obs:
        if not o["cut"]:
            by[o["img"]].append(o["c"])
    by = {k: np.array(v) for k, v in by.items()}
    quads = {n: apply(M[n], [[0, 0], [W, 0], [W, H], [0, H]]).astype(np.float32) for n in names}
    area = (W * GSD) * (H * GSD)
    d_all, d_dir, d_ind = [], [], []
    nn = [n for n in names if n in by]
    for i, a in enumerate(nn):
        for b in nn[i + 1:]:
            inter, _ = cv2.intersectConvexConvex(quads[a].reshape(-1, 1, 2), quads[b].reshape(-1, 1, 2))
            if inter / area < 0.15:
                continue
            A, B = by[a], by[b]
            D = np.linalg.norm(A[:, None] - B[None], axis=2)
            ia, ib = D.argmin(1), D.argmin(0)
            direct = (a, b) in edges_set or (b, a) in edges_set
            for p, q in enumerate(ia):
                if ib[q] == p and D[p, q] < PAIR_GATE_M:
                    d_all.append(D[p, q])
                    (d_dir if direct else d_ind).append(D[p, q])

    def st(v):
        return dict(n=len(v), median_m=round(float(np.median(v)), 3) if v else None,
                    p90_m=round(float(np.percentile(v, 90)), 3) if v else None)
    return dict(all=st(d_all), direct=st(d_dir), indirect=st(d_ind))


def summary(trees, comps, n_total, cnt, px, err, model_name):
    covs = np.array([t["coverage"] for t in trees]) if trees else np.zeros(0)
    lv = [level(c) for c in covs]
    imaged = cnt > 0
    cs, _ = cv2.findContours(imaged.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_area = sum(cv2.contourArea(cv2.convexHull(c)) for c in cs) if cs else 0
    pct_imaged = 100 * float(imaged.sum()) / hull_area if hull_area else 0.0
    return dict(
        n_trees=len(trees),
        coverage_mean=round(float(covs.mean()), 4) if len(covs) else None,
        coverage_median=round(float(np.median(covs)), 4) if len(covs) else None,
        level_pct=[round(100 * lv.count(k) / len(lv), 1) if lv else 0.0 for k in range(4)],
        cv=round(float(covs.std() / covs.mean()), 3) if len(covs) and covs.mean() > 0 else None,
        quality=dict(images=n_total, largest_piece=len(comps[0]) if comps else 0, pieces=len(comps),
                     pieces_ge2=sum(len(c) >= 2 for c in comps), pct_imaged_of_hull=round(min(pct_imaged, 100.0), 1),
                     placement_error=err),
        model=model_name,
    )
