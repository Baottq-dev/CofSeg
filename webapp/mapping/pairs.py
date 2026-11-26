"""Chọn cặp ảnh và ước phép đồng dạng giữa hai ảnh (Chương V, Data Flow and Processing).

- Ứng viên dọc làn bay: mỗi ảnh với WINDOW ảnh liền sau theo giờ chụp.
- Ứng viên làn bên: những ảnh chung nhiều đặc trưng nhất với ảnh đó, đếm bằng bỏ phiếu descriptor
  trên một chỉ mục FLANN của cả lần bay (cách của bước s3c trong nghiên cứu bản đồ).
- Kiểm một cặp: RootSIFT, 2 láng giềng gần nhất (chính xác trên GPU khi có, không thì FLANN), ratio test 0,8, rồi phép đồng dạng (dịch, xoay, phóng đều) RANSAC 40 px
  (>= 15 inlier, tỉ lệ 0,8-1,25), như bước s1 của nghiên cứu. Bỏ bước ma trận cơ bản: trên ruộng 4 nó
  loại thêm cặp thật mà không bớt cặp sai nào (log/b2_chan_doan_ghep.log).
- Tỉ lệ ngoài 0,8-1,25 (máy bay đổi độ cao giữa hai ảnh, hay gặp ở video quay tay) chỉ nhận khi bằng chứng mạnh:
  tỉ lệ trong SCALE_FAR, ít nhất STRONG_INL điểm khớp và ít nhất STRONG_SHARE số cặp qua ratio test là điểm khớp
  (22/11: video ruộng 4 tự quay có 108 cặp từ 100 điểm khớp trở lên bị loại chỉ vì tỉ lệ 0,26-2,93).
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from typing import Callable

import cv2
import numpy as np

WINDOW = 4
K_VOTE = 8
INDEX_DESC = 20000  # mỗi ảnh góp ngần này descriptor (chọn ngẫu nhiên, RootSIFT) vào chỉ mục bỏ phiếu
QUERY_DESC = 6000  # log/b2_chan_doan_ung_vien.log: tìm 70/155 cặp khác làn của COLMAP, so với 34/155 lúc 4000 điểm mạnh nhất
MIN_INL = 15
MIN_VOTES = 6
CORR_KEEP = 200
SCALE_NEAR = (0.8, 1.25)   # cùng độ cao: luật của nghiên cứu
SCALE_FAR = (0.25, 4.0)    # đổi độ cao: chỉ nhận khi bằng chứng mạnh
STRONG_INL = 100
STRONG_SHARE = 0.3


def rootsift(D: np.ndarray) -> np.ndarray:
    x = D.astype(np.float32)
    x /= x.sum(1, keepdims=True) + 1e-7
    return np.sqrt(x)


def _subset(f: dict, n: int, seed: int) -> np.ndarray:
    if len(f["D"]) <= n:
        return np.arange(len(f["D"]))
    return np.random.default_rng(seed).choice(len(f["D"]), n, replace=False)


_RANKS: dict[int, dict[int, list[tuple[int, int]]]] = {}


def vote_ranks(feats: list[dict]) -> dict[int, list[tuple[int, int]]]:
    """Xếp hạng bỏ phiếu đầy đủ của mỗi ảnh (dùng lại ở bước nối mảng)."""
    key = id(feats)
    if key not in _RANKS:
        vote_candidates(feats)
    return _RANKS.get(key, {})


KK = 5               # láng giềng giữ cho mỗi descriptor truy vấn khi bỏ phiếu
VOTE_WORKERS = min(6, __import__("os").cpu_count() or 4)  # luồng truy vấn chỉ mục bỏ phiếu (kd-tree đọc chung, 22/11)
INDEX_MB_PER_IMAGE = 25.0  # chỉ mục FLANN bỏ phiếu: khoảng 25 MB mỗi ảnh (đo 19/11 trên ruộng 4 và 3)


def _votes(qi: int, own: np.ndarray, dist: np.ndarray, n: int, kk: int = KK) -> np.ndarray:
    """Số phiếu ảnh qi dành cho từng ảnh, từ kk+1 láng giềng gần nhất (chủ ảnh `own`, khoảng cách bình phương `dist`)
    của mỗi descriptor truy vấn: bỏ láng giềng của chính ảnh qi, ratio test 0,8 so với láng giềng thứ kk."""
    keep = own != qi
    order = np.argsort(~keep, axis=1, kind="stable")[:, :kk]
    own = np.take_along_axis(own, order, 1)
    dist = np.take_along_axis(dist, order, 1)
    good = dist[:, :-1] < (0.8 ** 2) * dist[:, -1:]
    v = np.zeros(n, np.int64)
    for j in range(kk - 1):
        s = good[:, j]
        dup = np.zeros(len(own), bool)
        for jj in range(j):
            dup |= own[:, jj] == own[:, j]
        np.add.at(v, own[s & ~dup, j], 1)
    v[qi] = -1
    return v


def _from_votes(qi: int, v: np.ndarray, k: int, ranks: dict, out: set) -> None:
    order = np.argsort(-v)
    ranks[qi] = [(int(i), int(v[i])) for i in order[:40] if v[i] > 0]
    for i in order[:k]:
        if v[i] >= MIN_VOTES:
            out.add((min(qi, int(i)), max(qi, int(i))))


def vote_candidates(feats: list[dict], k: int = K_VOTE) -> set[tuple[int, int]]:
    """Ảnh chung nhiều đặc trưng nhất với mỗi ảnh (bỏ phiếu descriptor trên chỉ mục FLANN của cả lần bay)."""
    if len(feats) < 3:
        return set()
    ranks: dict[int, list[tuple[int, int]]] = {}
    _RANKS.clear()
    _RANKS[id(feats)] = ranks
    sel = [_subset(f, INDEX_DESC, i) for i, f in enumerate(feats)]
    D = np.vstack([rootsift(f["D"][s]) for f, s in zip(feats, sel)])
    owner = np.concatenate([np.full(len(s), i) for i, s in enumerate(sel)])
    idx = cv2.flann_Index(D, dict(algorithm=1, trees=4))
    out = set()

    def query(qi):
        f = feats[qi]
        Q = rootsift(f["D"][_subset(f, QUERY_DESC, 10_000 + qi)])
        if len(Q) == 0:
            return qi, None
        nn, dist = idx.knnSearch(Q, KK + 1, params=dict(checks=32))
        return qi, _votes(qi, owner[nn], dist, len(feats))

    with ThreadPoolExecutor(VOTE_WORKERS) as ex:   # OpenCV nhả GIL trong knnSearch; kết quả gộp theo thứ tự ảnh
        for qi, v in ex.map(query, range(len(feats))):
            if v is not None:
                _from_votes(qi, v, k, ranks, out)
    return out


def vote_blocked(feats, block: int, k: int = K_VOTE, progress: Callable[[int, int], None] | None = None
                 ) -> tuple[set[tuple[int, int]], dict[int, list[tuple[int, int]]]]:
    """Như vote_candidates, nhưng chỉ mục FLANN dựng cho từng khối `block` ảnh một, nên RAM của chỉ mục chỉ cỡ một khối
    (khoảng INDEX_MB_PER_IMAGE x block) thay vì tăng theo số ảnh của lần bay. Mỗi ảnh truy vấn lần lượt mọi khối; kk+1
    láng giềng gần nhất của mỗi descriptor được gộp qua các khối, nên phiếu đếm như với chỉ mục chung (sai khác chỉ do
    tìm gần đúng của FLANN). Đọc đặc trưng qua feats[i], dùng được với features.FeatureStore.
    Trả (cặp ứng viên, xếp hạng phiếu cho bước nối mảng)."""
    n = len(feats)
    out: set[tuple[int, int]] = set()
    ranks: dict[int, list[tuple[int, int]]] = {}
    if n < 3:
        return out, ranks
    block = max(2, int(block))
    best: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    starts = list(range(0, n, block))
    for bi, b0 in enumerate(starts):
        members = range(b0, min(n, b0 + block))
        sel = {i: _subset(feats[i], INDEX_DESC, i) for i in members}
        D = np.vstack([rootsift(feats[i]["D"][sel[i]]) for i in members])
        owner = np.concatenate([np.full(len(sel[i]), i, np.int32) for i in members])
        idx = cv2.flann_Index(D, dict(algorithm=1, trees=4))

        def query(qi):   # mỗi ảnh chỉ đụng best[qi] của nó, nên các luồng không giẫm lên nhau
            f = feats[qi]
            Q = rootsift(f["D"][_subset(f, QUERY_DESC, 10_000 + qi)])
            if len(Q) == 0:
                return
            nn, dist = idx.knnSearch(Q, KK + 1, params=dict(checks=32))
            o = owner[nn]
            if qi in best:
                O, Dd = np.hstack([best[qi][0], o]), np.hstack([best[qi][1], dist])
                kk = np.argsort(Dd, axis=1, kind="stable")[:, :KK + 1]
                o, dist = np.take_along_axis(O, kk, 1), np.take_along_axis(Dd, kk, 1)
            best[qi] = (o, dist)

        with ThreadPoolExecutor(VOTE_WORKERS) as ex:
            list(ex.map(query, range(n)))
        del idx, D, owner
        if progress:
            progress(bi + 1, len(starts))
    for qi, (o, dist) in best.items():
        _from_votes(qi, _votes(qi, o, dist, n), k, ranks, out)
    return out, ranks


def bridge_candidates(names: list[str], feats: list[dict], comps: list[list[str]], tried: set[tuple[int, int]],
                      k: int = 40, min_votes: int = 2, ranks: dict[int, list[tuple[int, int]]] | None = None
                      ) -> list[tuple[int, int]]:
    """Nối mảng: ảnh ở các mảng ngoài mảng lớn nhất thử thêm tối đa k ảnh xếp hạng bỏ phiếu cao nhất thuộc mảng khác.
    `ranks`: xếp hạng đã có (vote_blocked trả về); không có thì lấy của vote_candidates."""
    if len(comps) < 2:
        return []
    idx = {n: i for i, n in enumerate(names)}
    piece = {idx[n]: pi for pi, c in enumerate(comps) for n in c}
    ranks = ranks if ranks is not None else vote_ranks(feats)
    out = set()
    for comp in comps[1:]:
        for n in comp:
            qi = idx[n]
            got = 0
            for i, v in ranks.get(qi, []):
                if v < min_votes or got >= k:
                    break
                if piece.get(i) == piece[qi]:
                    continue
                key = (min(qi, i), max(qi, i))
                got += 1
                if key not in tried:
                    out.add(key)
    return sorted(out)


def candidates(feats: list[dict], window: int = WINDOW) -> list[tuple[int, int]]:
    """feats theo thứ tự giờ chụp."""
    c = {(i, j) for i in range(len(feats)) for j in range(i + 1, min(len(feats), i + 1 + window))}
    c |= vote_candidates(feats)
    return sorted(c)


def matcher_for(fa: dict):
    """Bộ tìm láng giềng cho ảnh a: khớp chính xác trên GPU khi có (mapping/gpu_match.py, từ 23/11), không thì FLANN."""
    from . import gpu_match as GM

    if GM.available():
        return GM.GpuIndex(rootsift(fa["D"]))
    m = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    m.add([rootsift(fa["D"])])
    m.train()
    return m


def _ratio_matches(m, fb: dict) -> np.ndarray:
    """Cặp (chỉ số điểm ảnh a, chỉ số điểm ảnh b) qua ratio test 0,8, theo thứ tự điểm của ảnh b."""
    from . import gpu_match as GM

    Q = rootsift(fb["D"])
    if isinstance(m, GM.GpuIndex):
        i1, d1, d2 = m.nn2(Q)
        qi = np.flatnonzero(d1 < 0.8 * d2)
        return np.stack([i1[qi].astype(np.int64), qi.astype(np.int64)], 1).reshape(-1, 2)
    ms = m.knnMatch(Q, k=2)  # query = b, train = a
    return np.array([(x[0].trainIdx, x[0].queryIdx) for x in ms
                     if len(x) == 2 and x[0].distance < 0.8 * x[1].distance], np.int64).reshape(-1, 2)


def scale_ok(sc: float, n_inl: int, n_match: int) -> bool:
    if SCALE_NEAR[0] <= sc <= SCALE_NEAR[1]:
        return True
    return SCALE_FAR[0] <= sc <= SCALE_FAR[1] and n_inl >= STRONG_INL and n_inl >= STRONG_SHARE * n_match


def verify(fa: dict, fb: dict, rng: np.random.Generator | None = None, matcher=None, info: dict | None = None) -> dict | None:
    """Phép đồng dạng S (2 x 3) đưa toạ độ ảnh a sang ảnh b, hoặc None nếu cặp không nối được.
    info (nếu có) nhận chẩn đoán cho khung Processing: mọi cặp điểm qua ratio test (pts, N x 4), điểm nào qua RANSAC
    (inl), tỉ lệ, lý do bị loại."""
    info = info if info is not None else {}
    info.update(raw=0, inliers=0, scale=None, reason="")
    if len(fa["D"]) < 8 or len(fb["D"]) < 8:
        info["reason"] = "few features"
        return None
    idx = _ratio_matches(matcher or matcher_for(fa), fb)
    if len(idx) < MIN_INL:
        info.update(raw=len(idx), reason="few matches")
        return None
    _, u = np.unique(idx[:, 0], return_index=True)
    idx = idx[u]
    info["raw"] = len(idx)
    if len(idx) < MIN_INL:
        info["reason"] = "few matches"
        return None
    q1, q2 = fa["K"][idx[:, 0]], fb["K"][idx[:, 1]]
    S, m2 = cv2.estimateAffinePartial2D(q1, q2, method=cv2.RANSAC, ransacReprojThreshold=40.0,
                                        maxIters=4000, confidence=0.999, refineIters=20)
    if S is None:
        info["reason"] = "no transform"
        return None
    m2 = m2.ravel().astype(bool)
    sc = float(np.hypot(S[0, 0], S[1, 0]))
    info.update(inliers=int(m2.sum()), scale=sc, pts=np.hstack([q1, q2]).astype(np.float32), inl=m2)
    if m2.sum() < MIN_INL:
        info["reason"] = "few matching points"
        return None
    if not scale_ok(sc, int(m2.sum()), len(idx)):
        info["reason"] = "scale"
        return None
    ii = np.flatnonzero(m2)
    if len(ii) > CORR_KEEP:
        ii = (rng or np.random.default_rng(0)).choice(ii, CORR_KEEP, replace=False)
    corr = np.hstack([q1[ii], q2[ii]]).astype(np.float32)
    return dict(S=S, n=int(m2.sum()), raw=int(len(idx)), corr=corr,
                far_scale=not (SCALE_NEAR[0] <= sc <= SCALE_NEAR[1]))


def match_pairs(names: list[str], feats: list[dict], cand: list[tuple[int, int]], workers: int | None = None,
                progress: Callable[[int, int], None] | None = None, on_pair=None) -> list[dict]:
    """Kiểm một danh sách cặp. Mỗi luồng nhận mọi cặp có cùng ảnh a, nên chỉ mục FLANN của ảnh a dựng một lần.
    Mặc định dùng nửa số luồng của máy (8 luồng chỉ dùng khoảng 40% CPU của laptop 20 luồng)."""
    workers = workers or max(4, (__import__("os").cpu_count() or 8) // 2)
    by_a: dict[int, list[int]] = {}
    for i, j in cand:
        by_a.setdefault(i, []).append(j)
    edges: list[dict] = []
    done = [0]
    lock = __import__("threading").Lock()

    def job(i):
        m = matcher_for(feats[i])
        out = []
        for j in by_a[i]:
            info = {} if on_pair else None
            r = verify(feats[i], feats[j], np.random.default_rng(i * 100003 + j), matcher=m, info=info)
            if r is not None:
                out.append(dict(a=names[i], b=names[j], ia=i, ib=j, seq_gap=j - i, **r))
            with lock:
                done[0] += 1
                if on_pair:
                    on_pair(i, j, r, info)
                if progress and (done[0] % 25 == 0 or done[0] == len(cand)):
                    progress(done[0], len(cand))
        return out

    with _cv_one_thread():   # mỗi luồng một cặp
        with ThreadPoolExecutor(workers) as ex:
            for res in ex.map(job, sorted(by_a)):
                edges += res
    edges.sort(key=lambda e: (e["ia"], e["ib"]))
    return edges


_CV = dict(lock=threading.Lock(), users=0, prev=1)


@contextmanager
def _cv_one_thread():
    """OpenCV một luồng trong lúc kiểm cặp, trả lại số luồng cũ khi lượt kiểm cuối cùng đang chạy xong; nếu không trả
    lại, các bước sau (ảnh ghép, ô) chỉ còn 1 lõi (22/11). Đếm số lượt đang chạy vì nhánh stream kiểm cặp ở luồng nền
    cùng lúc với luồng chính (23/11): trả lại theo từng lượt thì lượt xong sau có thể đặt lại 1 luồng mãi mãi."""
    with _CV["lock"]:
        if _CV["users"] == 0:
            _CV["prev"] = cv2.getNumThreads()
            cv2.setNumThreads(1)
        _CV["users"] += 1
    try:
        yield
    finally:
        with _CV["lock"]:
            _CV["users"] -= 1
            if _CV["users"] == 0:
                cv2.setNumThreads(_CV["prev"])


def match_all(names: list[str], feats: list[dict], workers: int | None = None,
              progress: Callable[[int, int], None] | None = None) -> list[dict]:
    return match_pairs(names, feats, candidates(feats), workers, progress)


def spatial_candidates(names: list[str], G: dict, comps: list[list[str]], tried: set[tuple[int, int]],
                       W: int, H: int, min_frac: float = 0.2) -> list[tuple[int, int]]:
    """Trong mỗi mảng đã giải: các cặp ảnh có vết phủ chồng nhau >= min_frac khung mà chưa thử."""
    idx = {n: i for i, n in enumerate(names)}
    out = []
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    for comp in comps:
        if len(comp) < 2:
            continue
        q = {n: (corners @ G[n][:, :2].T + G[n][:, 2]).astype(np.float32) for n in comp}
        c = {n: q[n].mean(0) for n in comp}
        diag = float(np.hypot(W, H))
        for ii, a in enumerate(comp):
            for b in comp[ii + 1:]:
                key = (min(idx[a], idx[b]), max(idx[a], idx[b]))
                if key in tried or np.linalg.norm(c[a] - c[b]) > diag:
                    continue
                inter, _ = cv2.intersectConvexConvex(q[a].reshape(-1, 1, 2), q[b].reshape(-1, 1, 2))
                if inter / (W * H) >= min_frac:
                    out.append(key)
    return sorted(out)
