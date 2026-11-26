"""Dựng bản đồ của một lần bay: cặp ảnh -> đặt ảnh (place) -> bù thị sai, gộp cây, các lớp (finish).

Đầu vào:
  names  : tên ảnh theo thứ tự giờ chụp
  paths  : {tên: đường dẫn ảnh}
  feats  : đặc trưng SIFT theo đúng thứ tự `names`
  obs_img: {tên: [lượt]} mỗi lượt có poly (N x 2, toạ độ ảnh), crown_px, flower_px, score
Đầu ra (thư mục out): mosaic.jpg (ghép theo tán), cover.png, trees.json, crowns.json (đa giác từng tán),
observations.json, placement.json, summary.json, tiles/.

`say(step, frac)` báo tiến độ theo các bước match, place, merge, layers; `live(kind, **data)` báo trạng thái để trang
Tải lên vẽ lại từng bước (cặp ảnh đang kiểm, vị trí ảnh, cây, ảnh ghép).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import crowns as CR
from . import layers as L
from . import parallax as PX
from . import tiles as TL
from . import pairs as P
from .placement import apply, solve_flight
from .trees import absorb_cut_views, absorb_fragments, merge, merge_direct


def _obs_record(n, k, o, M, piece, W, H, kp):
    pts = np.asarray(o["poly"], float)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    cut = bool(x0 < L.BORDER_PX or y0 < L.BORDER_PX or x1 > W - L.BORDER_PX or y1 > H - L.BORDER_PX)
    m = cv2.moments(pts.astype(np.float32))
    if m["m00"] <= 0:
        return None
    ci = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
    crown = float(o["crown_px"])
    cov = float(o["flower_px"]) / crown if crown > 0 else 0.0
    return dict(img=n, k=k, c=PX.to_plan(M, [ci], kp, W, H)[0], poly_img=pts, poly_m=PX.to_plan(M, pts, kp, W, H),
                cut=cut, piece=piece, crown_px=crown, flower_px=float(o["flower_px"]), coverage=cov,
                score=float(o.get("score", 1.0)))


def place(names, feats, W, H, say=None, live=None, edges=None) -> dict:
    """Kiểm cặp ảnh (ba lượt) và đặt mọi ảnh lên mặt bằng."""
    say = say or (lambda s, f: None)
    live = live or (lambda kind, **kw: None)
    tm = {}
    pair_results = {}   # (A, B) -> S hoặc None: mọi cặp đã kiểm theo chiều A -> B, bước gộp dùng lại (23/11)
    t = time.time()
    if edges is None:
        found = [0]

        def on_pair(stage):
            def f(i, j, r, info):
                pair_results[(names[i], names[j])] = None if r is None else r["S"]
                if r is not None:
                    found[0] += 1
                live("pair", stage=stage, a=names[i], b=names[j], ok=r is not None, info=info, joined=found[0])
            return f

        say("match", 0.0)
        cand = P.candidates(feats)
        edges = P.match_pairs(names, feats, cand, on_pair=on_pair(1),
                              progress=lambda d, n: (say("match", 0.8 * d / n), live("pairs", stage=1, done=d, total=n)))
        # thêm cặp: trong mỗi mảng đã giải, các cặp có vết phủ chồng nhau mà chưa thử (vòng khép giữa các làn)
        sol0 = solve_flight(names, edges)
        extra = P.spatial_candidates(names, sol0["G"], sol0["comps"], set(cand), W, H)
        edges = edges + P.match_pairs(names, feats, extra, on_pair=on_pair(2),
                                      progress=lambda d, n: (say("match", 0.8 + 0.1 * d / n), live("pairs", stage=2, done=d, total=n)))
        # nối mảng: ảnh ở mảng nhỏ thử thêm các ảnh xếp hạng bỏ phiếu cao thuộc mảng khác
        sol1 = solve_flight(names, edges)
        tried = set(cand) | set(extra)
        bridge = P.bridge_candidates(names, feats, sol1["comps"], tried)
        edges = edges + P.match_pairs(names, feats, bridge, on_pair=on_pair(3),
                                      progress=lambda d, n: (say("match", 0.9 + 0.1 * d / n), live("pairs", stage=3, done=d, total=n)))
        tm["pairs_tried"] = len(cand) + len(extra) + len(bridge)
    tm["match_s"] = round(time.time() - t, 1)
    say("match", 1.0)

    t = time.time()
    say("place", 0.0)
    sol = solve_flight(names, edges)
    out = lay_out(names, sol, W, H)
    tm["place_s"] = round(time.time() - t, 1)
    say("place", 1.0)
    return dict(**out, sol=sol, tm=tm, tried=pair_results)


def lay_out(names, sol, W, H) -> dict:
    """Từ lời giải solve_flight: xếp các mảng cạnh nhau trên mặt bằng và đổi phép đặt ảnh sang mét."""
    G = dict(sol["G"])
    for comp in sol["comps"]:
        for n in comp:
            G.setdefault(n, np.array([[1.0, 0, 0], [0, 1.0, 0]]))
    comps = sol["comps"]
    offs, size_m = L.layout(comps, G, W, H)
    piece_of = {n: pi for pi, comp in enumerate(comps) for n in comp}
    M = {n: L.to_map(G[n], offs[piece_of[n]]) for n in names}
    return dict(M=M, comps=comps, piece_of=piece_of, size_m=size_m)


def direct_pairs(names, paths, M, piece_of, W, H, say=None, workers: int | None = None, known: dict | None = None,
                 tried: dict | None = None) -> dict:
    """Mọi cặp ảnh cùng mảng có vết phủ chồng ít nhất PX.OVERLAP: ghép lại riêng từng cặp (pairs.verify, luật của web)
    từ đặc trưng SIFT trong bộ nhớ đệm. Trả {(A, B): S} cho các cặp ghép được, S đưa toạ độ ảnh A sang ảnh B.
    known: {(A, B): S} các cặp đã ghép sẵn (cạnh của bước đặt ảnh, hoặc pair_S đã lưu trong placement.json); các cặp này
    không ghép lại.
    tried: {(A, B): S hoặc None} kết quả bước match theo đúng chiều A -> B, kể cả cặp đã loại; dùng lại thay vì kiểm lại
    (23/11: cây và tán giống hệt từng byte, ruộng 4 bớt 57/121 lần kiểm)."""
    from concurrent.futures import ThreadPoolExecutor

    from ..pipeline import CACHE
    from . import features as F
    from . import pairs as P

    cand = PX.overlapping_pairs(list(names), M, W, H, piece_of)
    known = {tuple(k): np.asarray(v, float) for k, v in (known or {}).items()}
    out = {}
    for a, b in list(cand):
        if (a, b) in known:
            out[(a, b)] = known[(a, b)]
        elif (b, a) in known:
            out[(a, b)] = np.linalg.inv(np.vstack([known[(b, a)], [0, 0, 1]]))[:2]
    cand = [ab for ab in cand if ab not in out]
    if tried:
        rest = []
        for ab in cand:
            if ab in tried:
                if tried[ab] is not None:
                    out[ab] = np.asarray(tried[ab], float)
            else:
                rest.append(ab)
        cand = rest
    feats = {}

    def fe(n):
        if n not in feats:
            feats[n] = F.cached(Path(paths[n]), CACHE)
        return feats[n]

    for n in {x for ab in cand for x in ab}:
        fe(n)
    done = [0]

    def one(ab):
        r = P.verify(fe(ab[0]), fe(ab[1]))
        done[0] += 1
        if say:
            say("merge", 0.05 + 0.85 * done[0] / max(1, len(cand)))
        return ab, r

    with ThreadPoolExecutor(workers or min(6, __import__("os").cpu_count() or 4)) as ex:
        for ab, r in ex.map(one, cand):
            if r is not None:
                out[ab] = r["S"]
    return out


def finish(out: Path, names, paths, M, comps, piece_of, size_m, raw, W, H, model_name="", edges=None,
           say=None, live=None, extra=None, assoc: str | None = None, known_S: dict | None = None,
           tried: dict | None = None) -> dict:
    """Từ phép đặt ảnh và các lượt tán đến mọi file kết quả.

    raw: [(ảnh, k, lượt)] theo thứ tự ghi observations.json (k: số thứ tự tán trong ảnh, lượt như obs_img).
    edges: {(a, b)} các cặp nối trực tiếp (để chia sai số đặt ảnh), extra: khoá giữ nguyên trong summary.json.
    assoc: cách gộp lượt thành cây. "position" (mặc định): theo vị trí trên mặt bằng chung (trees.merge, rồi nhập mảnh).
    "direct": qua phép đặt trực tiếp của từng cặp ảnh (trees.merge_direct), có luật vị trí dự phòng. None: config.ASSOC.
    known_S: {(A, B): S} phép ghép đã có của các cặp ảnh (không phải ghép lại).
    tried: {(A, B): S hoặc None} mọi cặp bước match đã kiểm (xem direct_pairs).
    """
    from .. import config as C

    assoc = assoc or C.ASSOC
    out.mkdir(parents=True, exist_ok=True)
    say = say or (lambda s, f: None)
    live = live or (lambda kind, **kw: None)
    edges = edges or set()
    tm = {}

    t = time.time()
    say("merge", 0.0)
    cents = {}
    for n, k, o in raw:
        pts = np.asarray(o["poly"], float)
        if pts[:, 0].min() >= L.BORDER_PX and pts[:, 1].min() >= L.BORDER_PX and \
                pts[:, 0].max() <= W - L.BORDER_PX and pts[:, 1].max() <= H - L.BORDER_PX:
            m = cv2.moments(pts.astype(np.float32))
            if m["m00"] > 0:
                cents.setdefault(n, []).append([m["m10"] / m["m00"], m["m01"] / m["m00"]])
    par = PX.fit(names, M, {n: np.asarray(v) for n, v in cents.items()}, W, H, piece_of)
    kp = par["k"]
    obs = []
    for n, k, o in raw:
        r = _obs_record(n, k, o, M[n], piece_of[n], W, H, kp)
        if r is not None:
            obs.append(r)
    pair_S = {}
    if assoc == "direct":
        pair_S = direct_pairs(names, paths, M, piece_of, W, H, say=say, known=known_S, tried=tried)
        # k = 1: phép ghép cặp đã bám theo mặt tán (phần lớn điểm SIFT nằm trên tán), bù thị sai thêm làm lệch (đo 22/11)
        trees, partner = merge_direct(obs, pair_S, W, H, k=1.0, return_partner=True)
        crowns = CR.crown_layer(trees, obs, M, W, H, k=kp)
        trees, n_in, n_out = absorb_fragments(trees, obs, crowns, partner=partner)
        trees, n_cut = absorb_cut_views(trees, obs, partner=partner)
        if n_in or n_out or n_cut:
            crowns = CR.crown_layer(trees, obs, M, W, H, k=kp)
        par.update(direct_pairs=len(pair_S), fragments_merged=n_in, fragments_dropped=n_out, cut_views_merged=n_cut)
    else:
        trees = merge(obs)
        crowns = CR.crown_layer(trees, obs, M, W, H, k=kp)
        trees, n_in, n_out = absorb_fragments(trees, obs, crowns)
        trees, n_cut = absorb_cut_views(trees, obs)
        if n_in or n_out or n_cut:
            crowns = CR.crown_layer(trees, obs, M, W, H, k=kp)
        par.update(fragments_merged=n_in, fragments_dropped=n_out, cut_views_merged=n_cut)
    for c in crowns:
        c.pop("under", None)
    tm["merge_s"] = round(time.time() - t, 1)
    say("merge", 1.0)
    live("trees", trees=[dict(c=tr["c"], n_images=tr["n_images"], coverage=tr["coverage"]) for tr in trees],
         obs=len(obs), k=kp)

    t = time.time()
    say("layers", 0.0)
    reps = [c["obs"] for c in crowns]
    canvas, cnt, px, _ = L.mosaic_and_cover(names, M, paths, W, H, size_m, obs=obs, reps=reps, k=kp)
    err = L.placement_error(names, M, obs, edges, W, H)
    summ = L.summary(trees, comps, len(names), cnt, px, err, model_name)
    summ.update(extra or {})
    summ["parallax"] = par
    summ["association"] = assoc
    live("map", mosaic=canvas, px=px, crowns=crowns)

    cv2.imwrite(str(out / "mosaic.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cover = np.zeros((*cnt.shape, 4), np.uint8)
    imaged = (cnt > 0).astype(np.uint8)
    for pi in range(len(comps)):
        pm = np.zeros_like(imaged)
        q = np.vstack([apply(M[n], [[0, 0], [W, 0], [W, H], [0, H]]) for n in comps[pi]]) / px
        cv2.fillConvexPoly(pm, cv2.convexHull(np.round(q).astype(np.int32)), 1)
        gap = (pm == 1) & (imaged == 0)
        cover[gap] = (120, 120, 120, 170)
    once = cnt == 1
    cover[once] = (60, 160, 230, 70)   # BGRA: thấy một lần
    cv2.imwrite(str(out / "cover.png"), cover)
    labels = summ.get("display_names", {})
    tree_rows = []
    for ti, tr in enumerate(trees):
        imgs = sorted({obs[i]["img"] for i in tr["idx"]})
        tree_rows.append(dict(id=ti, x=round(float(tr["c"][0]), 2), y=round(float(tr["c"][1]), 2),
                              coverage=round(tr["coverage"], 4), level=L.level(tr["coverage"]),
                              n_images=tr["n_images"], n_full=tr["n_full"], piece=tr["piece"],
                              crown_px=round(tr["crown_px"]), flower_px=round(tr["flower_px"]),
                              obs=tr["idx"], images=imgs, image_labels=[labels.get(n, n) for n in imgs]))
    js = lambda p, d: (out / p).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")  # noqa: E731
    js("trees.json", tree_rows)
    js("crowns.json", crowns)
    js("observations.json", [dict(img=o["img"], k=o["k"], poly=np.round(o["poly_img"], 1).tolist(), cut=o["cut"],
                                  coverage=round(o["coverage"], 4), score=round(o["score"], 3)) for o in obs])
    js("placement.json", dict(size_m=[round(float(size_m[0]), 2), round(float(size_m[1]), 2)], px_m=px,
                              mosaic_px=[canvas.shape[1], canvas.shape[0]], image_wh=[W, H],
                              M={n: M[n].tolist() for n in names}, piece_of=piece_of, parallax_k=kp,
                              edges=sorted([list(e) for e in edges]),
                              pair_S=[[a, b, np.round(np.asarray(S, float), 6).tolist()] for (a, b), S in pair_S.items()]))
    for f in ("cells_3.json", "cells_5.json", "zones_3.json", "zones_5.json"):
        (out / f).unlink(missing_ok=True)
    tm["layers_s"] = round(time.time() - t, 1)
    t = time.time()
    tiles = TL.build_tiles(out, names, M, paths, W, H, size_m, obs, reps, k=kp,
                           progress=lambda f: (say("layers", 0.1 + 0.9 * f), live("tiles", frac=f)))
    tm["tiles_s"] = round(time.time() - t, 1)
    summ.setdefault("timings", {}).update(tm)
    js("summary.json", summ)
    say("layers", 1.0)
    from . import gpu_match as GM

    GM.release()
    return dict(summary=summ, trees=trees, obs=obs, crowns=crowns, parallax=par, tiles=tiles,
                mosaic_px=[canvas.shape[1], canvas.shape[0]])


def build(names, paths, feats, obs_img, out: Path, W=2560, H=1440, model_name="",
          progress: Callable[[str, float], None] | None = None, edges=None, live=None, placer=None) -> dict:
    """placer(say, live): cách đặt ảnh khác place(), ví dụ IncrementalMapper.place của bước dựng dần (feats = None)."""
    say = progress or (lambda s, f: None)
    live = live or (lambda kind, **kw: None)
    pl = placer(say, live) if placer is not None else place(names, feats, W, H, say, live, edges)
    sol = pl["sol"]
    live("placed", M=pl["M"], comps=pl["comps"], W=W, H=H, size_m=pl["size_m"], edges=len(sol["edges"]))
    raw = [(n, k, o) for n in names for k, o in enumerate(obs_img.get(n, []))]
    extra = dict(pieces=[dict(id=i, n_images=len(c), info=sol["comp_info"].get(i)) for i, c in enumerate(pl["comps"])],
                 edges=len(sol["edges"]), edges_dropped=len(sol["dropped"]), timings=dict(pl["tm"]),
                 placement_mode=pl.get("mode", "global"))
    r = finish(out, names, paths, pl["M"], pl["comps"], pl["piece_of"], pl["size_m"], raw, W, H, model_name,
               edges={(e["a"], e["b"]) for e in sol["edges"]}, say=say, live=live, extra=extra,
               known_S={(e["a"], e["b"]): e["S"] for e in sol["edges"] if "S" in e}, tried=pl.get("tried"))
    return dict(summary=r["summary"], trees=r["trees"], obs=r["obs"], M=pl["M"], comps=pl["comps"], edges=sol["edges"])
