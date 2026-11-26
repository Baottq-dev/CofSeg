"""Đặt mọi ảnh lên một mặt bằng chung (Chương V): bình phương tối thiểu có trọng số bền trên mọi cặp
cùng lúc, bỏ cặp còn lệch rồi giải lại. Chuyển từ `ban_do_mat_do/scripts/common.py` (solve_global) và
`s2_quy_dao_va_do_thi.py` (solve_field) của nghiên cứu bản đồ.

Quy ước: mỗi ảnh k có phép đồng dạng G_k (2 x 3): pixel ảnh -> pixel mặt bằng (theo ảnh neo).
Đổi ra mét bằng GSD = 10 m / 1707 px. Trục y hướng xuống như ảnh.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

GSD = 10.0 / 1707.0  # m/px ở ảnh 2560x1440: độ cao 10 m, tiêu cự giả định 1707 px (~0,59 cm/px)
EDGE_BAD_M = 0.5      # cặp còn lệch trung vị quá ngần này sau khi giải thì bỏ
SCALE_OK = (0.7, 1.4)  # ngoài khoảng này thì kéo tỉ lệ về 1 (như ruộng 3 của nghiên cứu)


def components(nodes, edges):
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in edges:
        ra, rb = find(e["a"]), find(e["b"])
        if ra != rb:
            parent[ra] = rb
    comp = defaultdict(list)
    for n in nodes:
        comp[find(n)].append(n)
    return sorted(comp.values(), key=len, reverse=True)


def apply(G, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    return pts @ G[:, :2].T + G[:, 2]


def _average(nodes, edges, anchor, vals, delta, iters=6, prior=0.0):
    idx = {n: k for k, n in enumerate(nodes)}
    m = len(edges)
    r = np.repeat(np.arange(m), 2)
    c = np.array([[idx[e["a"]], idx[e["b"]]] for e in edges]).ravel()
    v = np.tile([1.0, -1.0], m)
    B = sp.csr_matrix((v, (r, c)), shape=(m, len(nodes)))
    Anc = sp.csr_matrix(([1.0], ([0], [idx[anchor]])), shape=(1, len(nodes)))
    w0 = np.sqrt([e["n"] for e in edges])
    w = w0.copy()
    for _ in range(iters):
        N = (B.T @ sp.diags(w) @ B + 1e6 * (Anc.T @ Anc) + prior * sp.identity(len(nodes))).tocsc()
        x = spla.spsolve(N, B.T @ (w * vals))
        res = np.abs(B @ x - vals)
        w = w0 * np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-12))
    return {n: x[k] for n, k in idx.items()}


def solve_global(nodes, edges, anchor, delta_px=20.0, iters=6, prior=0.0):
    """1. log tỉ lệ, 2. góc xoay, 3. tịnh tiến từ mọi cặp điểm; Huber (IRLS). S của cạnh đưa ảnh a sang b."""
    idx = {n: k for k, n in enumerate(nodes)}
    ls = np.array([np.log(np.hypot(e["S"][0, 0], e["S"][1, 0])) for e in edges])
    th = np.array([np.arctan2(e["S"][1, 0], e["S"][0, 0]) for e in edges])
    logs = _average(nodes, edges, anchor, ls, delta=0.03, prior=prior)
    rot = _average(nodes, edges, anchor, th, delta=np.radians(2.0))
    A = {n: np.exp(logs[n]) * np.array([[np.cos(rot[n]), -np.sin(rot[n])], [np.sin(rot[n]), np.cos(rot[n])]])
         for n in nodes}
    P, Q, I, J, EID = [], [], [], [], []
    for k, e in enumerate(edges):
        c = e["corr"].astype(float)
        P.append(c[:, :2] @ A[e["a"]].T)
        Q.append(c[:, 2:] @ A[e["b"]].T)
        I.append(np.full(len(c), idx[e["a"]]))
        J.append(np.full(len(c), idx[e["b"]]))
        EID.append(np.full(len(c), k))
    P, Q, I, J, EID = map(np.concatenate, (P, Q, I, J, EID))
    m = len(P)
    nv = 2 * len(nodes)
    rhs = Q - P
    rows = np.repeat(np.arange(m), 2)
    Bx = sp.csr_matrix((np.tile([1.0, -1.0], m), (rows, np.stack([2 * I, 2 * J], 1).ravel())), shape=(m, nv))
    By = sp.csr_matrix((np.tile([1.0, -1.0], m), (rows, np.stack([2 * I + 1, 2 * J + 1], 1).ravel())), shape=(m, nv))
    Bm = sp.vstack([Bx, By]).tocsr()
    b = np.concatenate([rhs[:, 0], rhs[:, 1]])
    ai = idx[anchor]
    Anc = sp.csr_matrix((np.ones(2), (np.arange(2), [2 * ai, 2 * ai + 1])), shape=(2, nv))
    w = np.ones(2 * m)
    for _ in range(iters):
        N = (Bm.T @ sp.diags(w) @ Bm + 1e6 * (Anc.T @ Anc)).tocsc()
        x = spla.spsolve(N, Bm.T @ (w * b))
        r = (Bm @ x - b).reshape(2, m).T
        rn = np.linalg.norm(r, axis=1)
        wk = np.where(rn <= delta_px, 1.0, delta_px / np.maximum(rn, 1e-9))
        w = np.concatenate([wk, wk])
    G = {n: np.hstack([A[n], x[2 * k: 2 * k + 2, None]]) for n, k in idx.items()}
    per_edge = []
    for k, e in enumerate(edges):
        sel = EID == k
        per_edge.append(dict(a=e["a"], b=e["b"], med_px=float(np.median(rn[sel])), p90_px=float(np.percentile(rn[sel], 90))))
    scales = {n: float(np.exp(logs[n])) for n in nodes}
    return G, per_edge, scales


def solve_flight(names, edges):
    """Giải từng mảng (thành phần liên thông); bỏ cạnh lệch > EDGE_BAD_M rồi giải lại một lần.
    Tỉ lệ từng ảnh lấy trung bình từ các cặp; mảng nào có tỉ lệ ra ngoài SCALE_OK thì giải lại với
    hàng kéo tỉ lệ về 1 (trọng số 10), trừ mảng có cặp đổi độ cao đã kiểm chặt (far_scale, pairs.verify): ở đó tỉ
    lệ các ảnh khác nhau là thật."""
    dropped = []
    info = {}
    for rnd in range(2):
        comps = components(names, edges)
        G, per_edge, info = {}, [], {}
        for ci, comp in enumerate(comps):
            if len(comp) < 2:
                continue
            cs = set(comp)
            ce = [e for e in edges if e["a"] in cs]
            deg = defaultdict(int)
            for e in ce:
                deg[e["a"]] += 1
                deg[e["b"]] += 1
            anchor = max(comp, key=lambda n: deg[n])
            g, pe, sc = solve_global(comp, ce, anchor)
            mode = "avg"
            far = any(e.get("far_scale") for e in ce)
            if not far and (min(sc.values()) < SCALE_OK[0] or max(sc.values()) > SCALE_OK[1]):
                g, pe, sc = solve_global(comp, ce, anchor, prior=10.0)
                mode = "prior10"
            G.update(g)
            per_edge += pe
            mode = "free (altitude changes)" if far else mode
            info[ci] = dict(anchor=anchor, scale_mode=mode, n=len(comp),
                            scale_min=round(min(sc.values()), 3), scale_max=round(max(sc.values()), 3))
        bad = {(p["a"], p["b"]) for p in per_edge if p["med_px"] * GSD > EDGE_BAD_M}
        if not bad or rnd == 1:
            break
        dropped += [e for e in edges if (e["a"], e["b"]) in bad]
        edges = [e for e in edges if (e["a"], e["b"]) not in bad]
    comps = components(names, edges)
    return dict(comps=comps, G=G, edges=edges, dropped=dropped, per_edge=per_edge, comp_info=info)
