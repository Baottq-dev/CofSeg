"""Bản ảnh ghép 1/8 (layers.mosaic_and_cover) trước 23/11, giữ nguyên để test so từng byte với bản nhanh."""

from __future__ import annotations

import math
from collections import defaultdict

import cv2
import numpy as np

from webapp.mapping.layers import DS, MARGIN_M, ellipse, inside_fn, paste_crowns
from webapp.mapping.placement import GSD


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
    """
    from webapp.mapping.crowns import view_offset
    from webapp.mapping.parallax import compose, shrink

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
    for n in names:
        im = cv2.imread(str(paths[n]))
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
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
        upd = ww > best
        canvas[upd] = warped[upd]
        best[upd] = ww[upd]
        cnt += (ww > 0).astype(np.uint16)
        if reps_of.get(n):
            Ak = compose(M[n], S) / px
            A2k = Ak.copy()
            A2k[:, :2] *= DS
            pri = np.full((size[1], size[0]), np.inf, np.float32)
            tid = np.full((size[1], size[0]), -1, np.int32)
            paste_crowns(pri, tid, reps_of[n], Ak, rad, kern, inside_fn(Ak, W, H))
            sel = pri < crown_pri
            if sel.any():
                warped_k = cv2.warpAffine(im, A2k, size, flags=cv2.INTER_LINEAR, borderValue=0)
                crown_px[sel] = warped_k[sel]
                crown_pri[sel] = pri[sel]
                owner[sel] = np.where(pri[sel] < 10, tid[sel], -1)
    if reps:
        on = crown_pri < np.inf
        canvas[on] = crown_px[on]
    return canvas, cnt, px, owner
