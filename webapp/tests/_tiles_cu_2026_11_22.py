"""Bản build_tiles của web trước 23/11 (chép nguyên), chỉ để test so ô tầng cao nhất của bản mới với bản cũ."""
from __future__ import annotations

import json
import math
import shutil
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from webapp.mapping.placement import GSD, apply

TILE = 256
Z_MAX = 7
BLOCK = 8                      # ô mỗi cạnh khối
CACHE_IMAGES = 12
BG = (228, 233, 231)           # màu nền của trang (#e7e9e4), như ảnh ghép thu nhỏ
JPEG_Q = 82


def _weight(W: int, H: int) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return 1.0 - np.maximum(np.abs(xx - W / 2) / (W / 2), np.abs(yy - H / 2) / (H / 2)) + 1e-3


def build_tiles(out: Path, names, M, paths, W, H, size_m, obs, reps, k: float = 1.0,
                progress: Callable[[float], None] | None = None) -> dict:
    from webapp.mapping.crowns import view_offset
    from webapp.mapping.layers import MARGIN_M, ellipse, inside_fn, paste_crowns
    from webapp.mapping.parallax import compose, shrink

    tdir = out / "tiles"
    shutil.rmtree(tdir, ignore_errors=True)
    ppu = 2 ** Z_MAX
    Wp, Hp = int(math.ceil(size_m[0] * ppu)), int(math.ceil(size_m[1] * ppu))
    ntx, nty = int(math.ceil(Wp / TILE)), int(math.ceil(Hp / TILE))
    corners = [[0, 0], [W, 0], [W, H], [0, H]]
    box = {n: (lambda q: (q.min(0), q.max(0)))(apply(M[n], corners) * ppu) for n in names}
    crowns_of, reps_of = defaultdict(list), defaultdict(list)
    for o in obs:
        crowns_of[o["img"]].append(np.asarray(o["poly_img"], float))
    for t, i in enumerate(reps):
        reps_of[obs[i]["img"]].append((t, np.asarray(obs[i]["poly_img"], float), view_offset(obs[i]["poly_img"], W, H)))
    base_w = _weight(W, H)
    S = shrink(k, W, H)
    rad = max(1, round(MARGIN_M * ppu))
    kern = ellipse(rad)                                  # viền dán, điểm của ô
    kern_img = ellipse(max(1, round(MARGIN_M / GSD)))    # viền mặt nạ khi chọn nền, điểm ảnh gốc
    cache: OrderedDict = OrderedDict()

    def load(n):
        if n in cache:
            cache.move_to_end(n)
            return cache[n]
        im = cv2.imread(str(paths[n]))
        if im.shape[1] != W or im.shape[0] != H:
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        wt = base_w
        if crowns_of.get(n):
            cm = np.zeros((H, W), np.uint8)
            cv2.fillPoly(cm, [np.round(p).astype(np.int32) for p in crowns_of[n]], 1)
            wt = base_w + (1.0 - cv2.dilate(cm, kern_img)).astype(np.float32)   # đất 1..2, tán 0..1
        cache[n] = (im, wt)
        if len(cache) > CACHE_IMAGES:
            cache.popitem(last=False)
        return cache[n]

    written = defaultdict(set)
    bsz = BLOCK * TILE
    nbx, nby = int(math.ceil(ntx / BLOCK)), int(math.ceil(nty / BLOCK))
    zdir = tdir / str(Z_MAX)
    for by in range(nby):
        for bx in range(nbx):
            x0, y0 = bx * bsz, by * bsz
            hit = [n for n in names if box[n][0][0] < x0 + bsz and box[n][1][0] > x0 and box[n][0][1] < y0 + bsz and box[n][1][1] > y0]
            if not hit:
                continue
            canvas = np.full((bsz, bsz, 3), BG, np.uint8)
            best = np.zeros((bsz, bsz), np.float32)
            crown_px = np.zeros_like(canvas)
            crown_pri = np.full((bsz, bsz), np.inf, np.float32)
            on = np.zeros((bsz, bsz), bool)
            for n in hit:
                im, wt = load(n)
                A = M[n] * ppu
                A[:, 2] -= (x0, y0)
                warped = cv2.warpAffine(im, A, (bsz, bsz), flags=cv2.INTER_LINEAR, borderValue=0)
                ww = cv2.warpAffine(wt, A, (bsz, bsz), flags=cv2.INTER_LINEAR, borderValue=0)
                upd = ww > best
                canvas[upd] = warped[upd]
                best[upd] = ww[upd]
                if reps_of.get(n):
                    Ak = compose(M[n], S) * ppu
                    Ak[:, 2] -= (x0, y0)
                    pri = np.full((bsz, bsz), np.inf, np.float32)
                    tid = np.full((bsz, bsz), -1, np.int32)
                    paste_crowns(pri, tid, reps_of[n], Ak, rad, kern, inside_fn(Ak, W, H))
                    sel = pri < crown_pri
                    if sel.any():
                        warped_k = cv2.warpAffine(im, Ak, (bsz, bsz), flags=cv2.INTER_LINEAR, borderValue=0)
                        crown_px[sel] = warped_k[sel]
                        crown_pri[sel] = pri[sel]
                        on |= sel
            canvas[on] = crown_px[on]
            imaged = best > 0
            for ty in range(BLOCK):
                for tx in range(BLOCK):
                    gx, gy = bx * BLOCK + tx, by * BLOCK + ty
                    if gx >= ntx or gy >= nty:
                        continue
                    sl = (slice(ty * TILE, (ty + 1) * TILE), slice(tx * TILE, (tx + 1) * TILE))
                    if not imaged[sl].any():
                        continue
                    (zdir / str(gx)).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(zdir / str(gx) / f"{gy}.jpg"), canvas[sl], [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
                    written[Z_MAX].add((gx, gy))
            if progress:
                progress((by * nbx + bx + 1) / (nbx * nby) * 0.85)
    # các tầng thấp hơn: gộp 4 ô con, thu nhỏ một nửa
    for z in range(Z_MAX - 1, -1, -1):
        parents = {(x // 2, y // 2) for x, y in written[z + 1]}
        for px_, py_ in parents:
            big = np.full((2 * TILE, 2 * TILE, 3), BG, np.uint8)
            for dx in (0, 1):
                for dy in (0, 1):
                    c = (2 * px_ + dx, 2 * py_ + dy)
                    if c in written[z + 1]:
                        big[dy * TILE:(dy + 1) * TILE, dx * TILE:(dx + 1) * TILE] = cv2.imread(str(tdir / str(z + 1) / str(c[0]) / f"{c[1]}.jpg"))
            (tdir / str(z) / str(px_)).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(tdir / str(z) / str(px_) / f"{py_}.jpg"), cv2.resize(big, (TILE, TILE), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
            written[z].add((px_, py_))
        if progress:
            progress(0.85 + 0.15 * (Z_MAX - z) / Z_MAX)
    meta = dict(z_max=Z_MAX, z_min=0, tile=TILE, n_tiles=sum(len(v) for v in written.values()))
    (tdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta
