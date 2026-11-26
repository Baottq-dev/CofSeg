"""Ảnh ghép nhiều tầng độ phân giải (ô 256 px như bản đồ trực tuyến), dựng từ ảnh gốc.

Tầng z có 2^z điểm ảnh cho một đơn vị mặt bằng, trùng cách Leaflet (L.CRS.Simple) đánh số ô, nên ô (x, y) của tầng z
phủ đoạn [x·256/2^z, (x+1)·256/2^z) của mặt bằng. Tầng cao nhất Z_MAX = 7 (128 điểm/đơn vị, gần độ phân giải ảnh gốc
khoảng 171 điểm/đơn vị) được ghép thẳng từ ảnh gốc, theo đúng luật ghép theo tán của layers.mosaic_and_cover:
nền lấy từ phần đất của ảnh có tâm gần nhất, mỗi tán đại diện dán trọn từ ảnh của nó, chỗ hai tán chồng nhau thì tán
nhìn gần tâm ảnh hơn thắng. Các tầng thấp hơn là ảnh thu nhỏ một nửa của tầng trên.

Dựng theo khối 8 x 8 ô để mỗi ảnh gốc chỉ phải biến đổi một lần cho mỗi khối; ảnh gốc đã đọc giữ trong một bộ nhớ đệm
nhỏ (CACHE_IMAGES ảnh). Ô không có điểm nào được chụp thì không ghi.

Từ 23/11 (docs/10_web_trien_khai/tang_toc_ghep_ban_do_2026-11-22/thu_nghiem/ket_qua.md, mục 5):
- ghép bằng hàm OpenCV (nhả GIL) thay cho chỉ số mảng NumPy, và WORKERS khối chạy song song;
- tầng Z_MAX-1 .. Z_MAX-3 thu nhỏ thẳng từ khối trong RAM (khối 8 ô thẳng hàng với lưới ô của các tầng này), thay vì
  đọc lại JPEG tầng trên rồi nén lại; các tầng còn lại vẫn gộp 4 ô con như trước.
Tầng Z_MAX giống hệt từng byte cách cũ; tầng thấp gần ảnh thật hơn (bớt một đến bốn lần nén JPEG chồng nhau); nhanh hơn
6,3–6,6 lần trên laptop giả lập 6 lõi (ruộng 4 và 5).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .placement import GSD, apply

TILE = 256
Z_MAX = 7
BLOCK = 8                      # ô mỗi cạnh khối
CACHE_IMAGES = 16
WORKERS = 4                    # khối dựng song song (mỗi khối khoảng 100 MB RAM lúc dựng)
BG = (228, 233, 231)           # màu nền của trang (#e7e9e4), như ảnh ghép thu nhỏ
JPEG_Q = 82


def _weight(W: int, H: int) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return 1.0 - np.maximum(np.abs(xx - W / 2) / (W / 2), np.abs(yy - H / 2) / (H / 2)) + 1e-3


def build_tiles(out: Path, names, M, paths, W, H, size_m, obs, reps, k: float = 1.0,
                progress: Callable[[float], None] | None = None) -> dict:
    from .crowns import view_offset
    from .layers import MARGIN_M, ellipse, inside_fn, paste_crowns
    from .parallax import compose, shrink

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
    lock = threading.Lock()
    loading: dict = {}

    def load(n):
        """Ảnh gốc và trọng số chọn nền của ảnh n; mỗi ảnh chỉ một luồng đọc, các luồng khác chờ."""
        with lock:
            if n in cache:
                cache.move_to_end(n)
                return cache[n]
            ev = loading.get(n)
            mine = ev is None
            if mine:
                loading[n] = ev = threading.Event()
        if not mine:
            ev.wait()
            return load(n)
        try:
            im = cv2.imread(str(paths[n]))
            if im.shape[1] != W or im.shape[0] != H:
                im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
            wt = base_w
            if crowns_of.get(n):
                cm = np.zeros((H, W), np.uint8)
                cv2.fillPoly(cm, [np.round(p).astype(np.int32) for p in crowns_of[n]], 1)
                wt = base_w + (1.0 - cv2.dilate(cm, kern_img)).astype(np.float32)   # đất 1..2, tán 0..1
            with lock:
                cache[n] = (im, wt)
                while len(cache) > CACHE_IMAGES:
                    cache.popitem(last=False)
            return im, wt
        finally:
            with lock:
                loading.pop(n, None)
            ev.set()

    bsz = BLOCK * TILE
    nbx, nby = int(math.ceil(ntx / BLOCK)), int(math.ceil(nty / BLOCK))

    def put(z, gx, gy, img):
        (tdir / str(z) / str(gx)).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tdir / str(z) / str(gx) / f"{gy}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])

    def do_block(bx, by):
        x0, y0 = bx * bsz, by * bsz
        hit = [n for n in names if box[n][0][0] < x0 + bsz and box[n][1][0] > x0 and box[n][0][1] < y0 + bsz and box[n][1][1] > y0]
        if not hit:
            return []
        canvas = np.full((bsz, bsz, 3), BG, np.uint8)
        best = np.zeros((bsz, bsz), np.float32)
        crown_px = np.zeros_like(canvas)
        crown_pri = np.full((bsz, bsz), np.inf, np.float32)
        on = np.zeros((bsz, bsz), np.uint8)
        for n in hit:
            im, wt = load(n)
            A = M[n] * ppu
            A[:, 2] -= (x0, y0)
            warped = cv2.warpAffine(im, A, (bsz, bsz), flags=cv2.INTER_LINEAR, borderValue=0)
            ww = cv2.warpAffine(wt, A, (bsz, bsz), flags=cv2.INTER_LINEAR, borderValue=0)
            upd = cv2.compare(ww, best, cv2.CMP_GT)
            cv2.copyTo(warped, upd, canvas)
            cv2.max(ww, best, dst=best)
            if reps_of.get(n):
                Ak = compose(M[n], S) * ppu
                Ak[:, 2] -= (x0, y0)
                pri = np.full((bsz, bsz), np.inf, np.float32)
                tid = np.full((bsz, bsz), -1, np.int32)
                paste_crowns(pri, tid, reps_of[n], Ak, rad, kern, inside_fn(Ak, W, H))
                sel = cv2.compare(pri, crown_pri, cv2.CMP_LT)
                if cv2.countNonZero(sel):
                    warped_k = cv2.warpAffine(im, Ak, (bsz, bsz), flags=cv2.INTER_LINEAR, borderValue=0)
                    cv2.copyTo(warped_k, sel, crown_px)
                    cv2.min(pri, crown_pri, dst=crown_pri)
                    cv2.bitwise_or(on, sel, dst=on)
        cv2.copyTo(crown_px, on, canvas)
        imaged = (best > 0).astype(np.uint8)
        wrote = []
        for ty in range(BLOCK):
            for tx in range(BLOCK):
                gx, gy = bx * BLOCK + tx, by * BLOCK + ty
                sl = (slice(ty * TILE, (ty + 1) * TILE), slice(tx * TILE, (tx + 1) * TILE))
                if gx >= ntx or gy >= nty or not cv2.countNonZero(imaged[sl]):
                    canvas[sl] = BG            # ô không ghi: tầng dưới coi như nền, như khi gộp từ ô đã ghi
                    continue
                put(Z_MAX, gx, gy, canvas[sl])
                wrote.append((Z_MAX, gx, gy))
        cur, have = canvas, {(gx, gy) for _, gx, gy in wrote}
        for dz in (1, 2, 3):                   # tầng thấp hơn từ khối trong RAM
            z = Z_MAX - dz
            cur = cv2.resize(cur, (cur.shape[1] // 2, cur.shape[0] // 2), interpolation=cv2.INTER_AREA)
            nb = BLOCK >> dz
            nxt = set()
            for ty in range(nb):
                for tx in range(nb):
                    gx, gy = (bx * BLOCK >> dz) + tx, (by * BLOCK >> dz) + ty
                    if not any((2 * gx + dx, 2 * gy + dy) in have for dx in (0, 1) for dy in (0, 1)):
                        continue
                    put(z, gx, gy, cur[ty * TILE:(ty + 1) * TILE, tx * TILE:(tx + 1) * TILE])
                    wrote.append((z, gx, gy))
                    nxt.add((gx, gy))
            have = nxt
        return wrote

    written = defaultdict(set)
    blocks = [(bx, by) for by in range(nby) for bx in range(nbx)]
    prev = cv2.getNumThreads()
    cv2.setNumThreads(1)        # song song theo khối; trả lại sau để các bước khác dùng đủ lõi
    try:
        with ThreadPoolExecutor(max(1, min(WORKERS, os.cpu_count() or 1))) as ex:
            for bi, w in enumerate(ex.map(lambda b: do_block(*b), blocks)):
                for z, gx, gy in w:
                    written[z].add((gx, gy))
                if progress:
                    progress((bi + 1) / max(1, len(blocks)) * 0.9)
    finally:
        cv2.setNumThreads(prev)
    # các tầng còn lại: gộp 4 ô con đã ghi, thu nhỏ một nửa
    for z in range(Z_MAX - 4, -1, -1):
        parents = {(x // 2, y // 2) for x, y in written[z + 1]}
        for px_, py_ in parents:
            big = np.full((2 * TILE, 2 * TILE, 3), BG, np.uint8)
            for dx in (0, 1):
                for dy in (0, 1):
                    c = (2 * px_ + dx, 2 * py_ + dy)
                    if c in written[z + 1]:
                        big[dy * TILE:(dy + 1) * TILE, dx * TILE:(dx + 1) * TILE] = cv2.imread(str(tdir / str(z + 1) / str(c[0]) / f"{c[1]}.jpg"))
            put(z, px_, py_, cv2.resize(big, (TILE, TILE), interpolation=cv2.INTER_AREA))
            written[z].add((px_, py_))
        if progress:
            progress(0.9 + 0.1 * (Z_MAX - 3 - z) / (Z_MAX - 3))
    meta = dict(z_max=Z_MAX, z_min=0, tile=TILE, n_tiles=sum(len(v) for v in written.values()))
    (tdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta
