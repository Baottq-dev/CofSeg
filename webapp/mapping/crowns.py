"""Bản đồ theo tán.

Mỗi cây hiện bằng đa giác tán của một lượt nhìn đại diện: lượt không chạm mép ảnh và có tâm gần tâm ảnh
nhất. Lượt này ít thị sai nhất, và cũng là lượt mà ảnh ghép dán trọn tán (layers.mosaic_and_cover, tiles.py).
Đa giác là chính đa giác của mô hình (toạ độ ảnh gốc), chiếu lên mặt bằng sau khi bù thị sai (parallax.py), nên giữ
đủ chi tiết của mô hình. Chỗ hai tán đại diện chồng nhau thì tán nhìn gần tâm ảnh hơn giữ phần chồng, giống luật dán
ảnh; phần bị lấn cắt ra trên lưới RES.

`rebuild` dựng lại các lớp của một lần bay đã có từ các file kết quả (placement.json, observations.json) và ảnh
gốc: ước lượng lại thị sai, gộp lại cây, dựng lại đa giác, ảnh ghép, ô nhiều tầng; không chạy lại phân đoạn hay ghép cặp.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .parallax import to_plan

RES = 0.005   # lưới cắt phần chồng giữa hai tán (đơn vị mặt bằng, ~0,9 điểm ảnh gốc)


def _centroid(poly) -> np.ndarray:
    p = np.asarray(poly, np.float32)
    m = cv2.moments(p)
    if m["m00"] <= 0:
        return p.mean(0)
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def view_offset(poly, W: int, H: int) -> float:
    """Tâm tán cách tâm ảnh bao xa: khoảng cách Chebyshev chuẩn hoá theo nửa khung (0 ở tâm, 1 ở mép), cùng thước
    với trọng số của ảnh ghép. Thị sai do chiều cao cây tăng theo khoảng cách này."""
    half = np.array([W / 2, H / 2])
    return float((np.abs(_centroid(poly) - half) / half).max())


def representative(idx: list[int], obs: list[dict], W: int, H: int) -> int:
    """Lượt đại diện của một cây: ưu tiên lượt không chạm mép ảnh, rồi lượt có tâm gần tâm ảnh nhất."""
    return min(idx, key=lambda i: (bool(obs[i]["cut"]), view_offset(obs[i]["poly_img"], W, H)))


def crown_layer(trees: list[dict], obs: list[dict], M: dict, W: int, H: int, k: float = 1.0) -> list[dict]:
    """Một đa giác (mặt bằng) cho mỗi cây; id trùng id trong trees.json.

    `kept`: phần đa giác của lượt đại diện còn lại sau khi trừ phần các tán đại diện ưu tiên hơn (nhìn gần tâm ảnh
    hơn) đè lên. kept nhỏ nghĩa là tán gần như nằm dưới một tán khác, thường là một cây bị đếm hai lần.
    `under`: cây (trong số các tán ưu tiên hơn) che phần lớn nhất của tán này, None nếu không tán nào che (chỉ dùng
    trong bộ nhớ, không ghi ra crowns.json).
    """
    from .layers import level

    reps = [representative(t["idx"], obs, W, H) for t in trees]
    P = [to_plan(M[obs[r]["img"]], obs[r]["poly_img"], k, W, H) for r in reps]
    key = [(view_offset(obs[r]["poly_img"], W, H), i) for i, r in enumerate(reps)]
    lo = [p.min(0) for p in P]
    hi = [p.max(0) for p in P]
    cell = 2.0
    grid = defaultdict(list)
    for i in range(len(P)):
        for gx in range(math.floor(lo[i][0] / cell), math.floor(hi[i][0] / cell) + 1):
            for gy in range(math.floor(lo[i][1] / cell), math.floor(hi[i][1] / cell) + 1):
                grid[(gx, gy)].append(i)
    out = []
    for i, (t, r) in enumerate(zip(trees, reps)):
        near = {j for gx in range(math.floor(lo[i][0] / cell), math.floor(hi[i][0] / cell) + 1)
                for gy in range(math.floor(lo[i][1] / cell), math.floor(hi[i][1] / cell) + 1) for j in grid[(gx, gy)]}
        win = [j for j in near if key[j] < key[i] and not ((lo[j] > hi[i]).any() or (lo[i] > hi[j]).any())]
        poly, kept, under = P[i], 1.0, None
        if win:
            o = lo[i] - 2 * RES
            sz = np.ceil((hi[i] - lo[i]) / RES).astype(int) + 5
            m = np.zeros((sz[1], sz[0]), np.uint8)
            q = lambda pp: np.round((pp - o) / RES * 4).astype(np.int32)  # noqa: E731  (shift 2: 1/4 điểm lưới)
            cv2.fillPoly(m, [q(P[i])], 1, shift=2)
            full = int(m.sum())
            best = 0
            for j in win:
                mj = np.zeros_like(m)
                cv2.fillPoly(mj, [q(P[j])], 1, shift=2)
                ov = int((m & mj).sum())
                if ov > best:
                    best, under = ov, j
                m[mj > 0] = 0
            if full:
                kept = float(m.sum()) / full
            if kept < 0.999:
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 0.8, True).reshape(-1, 2) if cs else np.zeros((0, 2))
                if len(c) >= 3:
                    poly = c * RES + o
                else:
                    kept = 0.0
        out.append(dict(id=i, obs=int(r), img=obs[r]["img"], poly=np.round(poly, 3).tolist(), kept=round(kept, 3),
                        coverage=round(float(t["coverage"]), 4), level=level(t["coverage"]), n_images=int(t["n_images"]),
                        under=under))
    return out


def load_result(d: Path):
    """Các lượt, cây và phép đặt ảnh của một lần bay đã dựng, theo cấu trúc mà build() dùng."""
    pl = json.loads((d / "placement.json").read_text(encoding="utf-8"))
    obs_rows = json.loads((d / "observations.json").read_text(encoding="utf-8"))
    tree_rows = json.loads((d / "trees.json").read_text(encoding="utf-8"))
    M = {n: np.asarray(m, float) for n, m in pl["M"].items()}
    obs = [dict(img=o["img"], k=o["k"], poly_img=np.asarray(o["poly"], float), cut=bool(o["cut"]),
                coverage=float(o["coverage"])) for o in obs_rows]
    trees = [dict(idx=list(t["obs"]), coverage=float(t["coverage"]), n_images=int(t["n_images"])) for t in tree_rows]
    return pl, M, obs, trees


def rebuild(d: Path, paths: dict[str, Path], rematch: bool = False, assoc: str | None = None) -> dict:
    """Dựng lại một lần bay đã có từ placement.json + observations.json + ảnh gốc (xem build.finish).
    rematch: kiểm lại mọi cặp ảnh và đặt lại ảnh theo luật ghép hiện tại (đặc trưng SIFT lấy từ bộ nhớ đệm), thay vì
    dùng phép đặt ảnh đã lưu. Không chạy lại phân đoạn.
    assoc: cách gộp lượt thành cây (build.finish); None thì theo config.ASSOC."""
    from .build import finish

    pl = json.loads((d / "placement.json").read_text(encoding="utf-8"))
    rows = json.loads((d / "observations.json").read_text(encoding="utf-8"))
    summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    W, H = pl["image_wh"]
    names = list(pl["M"])
    M = {n: np.asarray(m, float) for n, m in pl["M"].items()}
    piece_of = pl["piece_of"]
    comps = [[] for _ in range(max(piece_of.values()) + 1)]
    for n in names:
        comps[piece_of[n]].append(n)
    raw = []
    for o in rows:
        poly = np.asarray(o["poly"], float)
        area = float(abs(cv2.contourArea(poly.astype(np.float32))))
        raw.append((o["img"], o["k"], dict(poly=poly, crown_px=area, flower_px=float(o["coverage"]) * area,
                                           score=float(o.get("score", 1.0)))))
    edges = {tuple(e) for e in pl.get("edges", [])}
    keep = {k: summ[k] for k in ("pieces", "edges", "edges_dropped", "timings", "estimator", "display_names",
                                 "per_image_ms") if k in summ}
    size_m = pl["size_m"]
    far = None
    if rematch:
        from ..pipeline import CACHE
        from . import features as F
        from .build import place

        feats = F.extract_many([paths[n] for n in names], CACHE)
        p2 = place(names, feats, W, H)
        M, comps, piece_of, size_m, sol = p2["M"], p2["comps"], p2["piece_of"], p2["size_m"], p2["sol"]
        edges = {(e["a"], e["b"]) for e in sol["edges"]}
        far = sum(bool(e.get("far_scale")) for e in sol["edges"])
        keep.update(pieces=[dict(id=i, n_images=len(c), info=sol["comp_info"].get(i)) for i, c in enumerate(comps)],
                    edges=len(sol["edges"]), edges_dropped=len(sol["dropped"]))
        keep.setdefault("timings", {}).update(p2["tm"])
    r = finish(d, names, paths, M, comps, piece_of, size_m, raw, W, H, summ.get("model", ""), edges=edges,
               extra=keep, assoc=assoc,
               known_S=None if rematch else {(a, b): np.asarray(S, float) for a, b, S in pl.get("pair_S", [])})
    return dict(trees=r["summary"]["n_trees"], k=r["parallax"]["k"], crowns=len(r["crowns"]),
                mosaic_px=r["mosaic_px"], tiles=r["tiles"]["n_tiles"], pieces=len(comps),
                largest=len(comps[0]) if comps else 0, images=len(names), far_edges=far)
