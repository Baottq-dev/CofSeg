"""Dựng bản đồ trong lúc phát luồng: nhánh stream (docs/10_web_trien_khai/stream_thoi_gian_thuc_2026-11-23/).

Cùng các bước tìm cặp và giải như Upload (build.place), nhưng làm dần cho từng khung khoá ngay khi tới, để sau khung
khoá cuối chỉ còn lượt cuối ngắn:
- kiểm với pairs.WINDOW khung khoá liền trước; video có thêm phép đặt từ điểm bám làm dự phòng khi SIFT không nối được;
- bỏ phiếu dần: khung khoá mới tra chỉ mục của các khối khung khoá trước (mỗi khối SEAL khung khoá, như
  pairs.vote_blocked); khối đủ thì đóng lại, các khung trong khối tra lẫn nhau. Mỗi khung tra mọi khối trước nó và khối
  của chính nó, khung sau tra lại nó, nên mỗi cặp được đếm phiếu một lần. Cặp nhiều phiếu (pairs.K_VOTE khung nhiều phiếu
  nhất, từ pairs.MIN_VOTES phiếu) kiểm ngay;
- nối đoạn: khung khoá chưa nằm trong mảnh lớn nhất thử thêm BRIDGE_K khung nhiều phiếu nhất thuộc mảnh khác;
- cứ RESOLVE khung khoá thì giải lại vị trí và kiểm các cặp có vết phủ chồng nhau chưa thử.
Đóng khối chạy ở luồng nền (từ 23/11, cách A trong ket_qua.md của nhánh stream): luồng chính xử lý tiếp khung mới, kết quả
được gộp vào đúng SEAL_DELAY khung khoá sau khung làm đầy khối (chưa xong thì luồng chính đợi). Luồng nền không đổi trạng
thái chung; các khung tới trong lúc chờ tra khối mới lúc gộp. Lần quét lại chạy trước khi đóng khối bắt đầu, nên với
SEAL 20, RESOLVE 10, SEAL_DELAY 5 việc nặng của luồng chính rơi ở khung 20, 25, 30, 40, 45, 50, ... (đếm từ 1).
Lượt cuối (finish): đóng khối cuối, đếm bù phiếu của khối đã bỏ khỏi RAM, gộp phiếu hai chiều, kiểm cặp nhiều phiếu chưa
thử, cặp theo vết phủ, nối mảng, giải toàn cục. Kết quả cùng dạng với build.place(), nên các bước sau (bù thị sai, gộp
cây, lớp, ô) là code của Upload.

Mọi quyết định tính theo số khung khoá, không theo giờ, nên bản đồ chốt không phụ thuộc tốc độ phát.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import pairs as P
from .incremental import RESERVE_MB, IncrementalMapper, _avail_mb
from .placement import components, solve_flight

SEAL = 20          # khung khoá mỗi khối chỉ mục bỏ phiếu
RESOLVE = 10       # giải lại vị trí sau ngần này khung khoá
BRIDGE_K = 40      # như build.place / pairs.bridge_candidates
BRIDGE_MIN_VOTES = 2
RANK_KEEP = 40     # như pairs._from_votes
SEAL_DELAY = 5     # gộp kết quả đóng khối (chạy nền) ở khung khoá thứ ngần này sau khung làm đầy khối; 0 = đóng ngay
SEAL_WORKERS = max(1, P.VOTE_WORKERS // 2)   # luồng tra chỉ mục khi đóng khối nền: chừa lõi cho luồng chính


def index_budget_mb(reserve_mb: float = 3 * 1024) -> float:
    """Trần RAM cho chỉ mục bỏ phiếu: RAM còn trống lúc gọi trừ phần giữ lại cho phân đoạn, SIFT và phần còn lại."""
    avail = _avail_mb()
    if avail is None:
        return 4096.0
    return max(P.INDEX_MB_PER_IMAGE * SEAL, avail - max(reserve_mb, RESERVE_MB))


class StreamMapper(IncrementalMapper):
    def __init__(self, W: int, H: int, cache_dir: Path, workers: int | None = None, sift_workers: int | None = 1,
                 keep: int | None = None, seal: int = SEAL, resolve: int = RESOLVE, budget_mb: float | None = None,
                 delay: int = SEAL_DELAY):
        delay = max(0, min(delay, seal))   # mỗi lúc chỉ một khối chờ gộp
        # bộ đệm đặc trưng trong RAM: đủ cho một khối, các khung liền trước và các khung tới trong lúc đóng khối nền;
        # khung cũ hơn đọc lại từ đĩa khi cần
        super().__init__(W, H, cache_dir, workers=workers, sift_workers=sift_workers,
                         keep=keep or seal + P.WINDOW + 4 + delay)
        self.seal, self.resolve, self.delay = seal, resolve, delay
        self.pending: dict | None = None   # khối đang đóng ở luồng nền
        self._index_thread: ThreadPoolExecutor | None = None
        self.budget_mb = index_budget_mb() if budget_mb is None else budget_mb
        self.blocks: list[dict] = []       # members, idx (None khi đã bỏ khỏi RAM), D, owner, mb
        self.block_of: dict[int, int] = {}
        self.open: list[int] = []
        self.best: dict[int, tuple[np.ndarray, np.ndarray]] = {}   # láng giềng gộp qua các khối đã tra
        self.queried: dict[int, set[int]] = {}
        self.votes: dict[int, dict[int, int]] = {}                 # phiếu một chiều, chốt khi khối của khung đóng
        self.R: dict[int, dict[int, int]] = {}                     # phiếu hai chiều (xếp hạng cho bỏ phiếu, nối mảng)
        self.track: dict[int, dict] = {}                           # phép đặt từ điểm bám: khung trước -> khung này
        self.pair_S: dict[tuple[str, str], np.ndarray | None] = {}  # mọi cặp đã kiểm theo chiều A -> B (build.finish)
        self.n_done = 0
        self.sol: dict | None = None
        self.sol_n = 0
        self.dropped_blocks = 0
        self.phase = "live"
        self.tried_end = dict(votes=0, spatial=0, bridge=0)
        self.tried_by.update(track=0)
        self.tm.update(query_s=0.0, seal_s=0.0, verify_s=0.0, makeup_s=0.0, seal_wait_s=0.0)

    # ------------------------------------------------------------------ thêm khung khoá
    def add_keyframe(self, path: Path, name: str | None = None, track: dict | None = None) -> int:
        i = self.add(path, name)
        if track is not None:
            self.track[i] = track
        return i

    def _verify(self, cand, stage: int, source: str, progress=None) -> int:
        cand = sorted({c for c in cand if c not in self.tried})
        if not cand:
            return 0
        t = time.time()
        self.tried.update(cand)
        self._count(source, len(cand))
        names = self.names

        def rec(i, j, r, info):
            self.pair_S[(names[i], names[j])] = None if r is None else r["S"]
            if self.on_pair is not None:
                self.on_pair(stage, i, j, r, info)

        self.edges += P.match_pairs(names, self.store, cand, workers=self.workers, on_pair=rec, progress=progress)
        self.tm["verify_s"] += time.time() - t
        return len(cand)

    def _count(self, source: str, n: int) -> None:
        if self.phase == "end" and source in self.tried_end:
            self.tried_end[source] += n
        else:
            self.tried_by[source] += n

    # ------------------------------------------------------------------ bỏ phiếu dần
    def _qdesc(self, q: int) -> np.ndarray:
        f = self.store[q]
        return P.rootsift(f["D"][P._subset(f, P.QUERY_DESC, 10_000 + q)])

    @staticmethod
    def _knn(Q: np.ndarray, blk: dict, prev):
        """Láng giềng của các descriptor truy vấn Q trong khối blk, gộp với láng giềng đã có (prev, hoặc None). Không đổi
        trạng thái, nên luồng nền gọi được."""
        nn, dist = blk["idx"].knnSearch(Q, P.KK + 1, params=dict(checks=32))
        o = blk["owner"][nn]
        if prev is not None:
            O, Dd = np.hstack([prev[0], o]), np.hstack([prev[1], dist])
            kk = np.argsort(Dd, axis=1, kind="stable")[:, :P.KK + 1]
            o, dist = np.take_along_axis(O, kk, 1), np.take_along_axis(Dd, kk, 1)
        return o, dist

    def _query(self, q: int, block_ids) -> None:
        todo = [b for b in block_ids if b not in self.queried.setdefault(q, set()) and self.blocks[b]["idx"] is not None]
        if not todo:
            return
        Q = self._qdesc(q)
        if len(Q) == 0:
            self.queried[q].update(todo)
            return
        for b in todo:   # theo thứ tự khối, như pairs.vote_blocked
            self.best[q] = self._knn(Q, self.blocks[b], self.best.get(q))
            self.queried[q].add(b)

    @staticmethod
    def _votes_of(q: int, best, n: int) -> dict[int, int]:
        if best is None:
            return {}
        v = P._votes(q, best[0], best[1], n)
        nz = np.flatnonzero(v > 0)
        return {int(i): int(v[i]) for i in nz}

    def _vote_dict(self, q: int) -> dict[int, int]:
        return self._votes_of(q, self.best.get(q), len(self.names))

    @staticmethod
    def _top(votes: dict[int, int], k: int, min_votes: int) -> list[int]:
        order = sorted(votes.items(), key=lambda x: (-x[1], x[0]))
        return [i for i, v in order[:k] if v >= min_votes]

    def _vote_pairs(self, q: int, votes: dict[int, int]) -> set[tuple[int, int]]:
        return {(min(q, i), max(q, i)) for i in self._top(votes, P.K_VOTE, P.MIN_VOTES)}

    def _add_votes(self, i: int, votes: dict[int, int]) -> None:
        """Chốt phiếu của khung i. Phiếu hai chiều: khung j chưa tra khung i (j ở khối trước) nhận phiếu của i dành cho j;
        phiếu của chính j (nếu có) luôn được giữ."""
        self.votes[i] = votes
        own = self.R.setdefault(i, {})
        own.update(votes)
        for j, v in votes.items():
            if i not in self.votes.get(j, {}):
                rj = self.R.setdefault(j, {})
                rj[i] = max(rj.get(i, 0), v)

    def _ranks(self, upto: int) -> dict[int, list[tuple[int, int]]]:
        return {x: sorted(((j, v) for j, v in r.items() if j < upto), key=lambda kv: (-kv[1], kv[0]))[:RANK_KEEP]
                for x, r in self.R.items() if x < upto}

    def _sweep(self, n: int) -> dict:
        """Trên n khung khoá đầu: kiểm cặp nhiều phiếu hai chiều chưa thử, giải lại và kiểm cặp theo vết phủ, rồi nối mảng
        (như build.place). Trong lúc bay chạy mỗi RESOLVE khung khoá; ở lượt cuối chạy trên mọi khung khoá."""
        cand = set()
        for x, r in self.R.items():
            if x < n:
                cand |= {c for c in self._vote_pairs(x, {j: v for j, v in r.items() if j < n})}
        self._verify(cand, 1, "votes")
        sol = self._spatial(n)
        comps, _ = self._comp_of(n)
        self._verify(P.bridge_candidates(self.names[:n], None, comps, self.tried, k=BRIDGE_K,
                                         min_votes=BRIDGE_MIN_VOTES, ranks=self._ranks(n)), 3, "bridge")
        return sol

    def _build_index(self, members: list[int]) -> tuple:
        sel = {i: P._subset(self.store[i], P.INDEX_DESC, i) for i in members}
        D = np.vstack([P.rootsift(self.store[i]["D"][sel[i]]) for i in members])
        owner = np.concatenate([np.full(len(sel[i]), i, np.int32) for i in members])
        return cv2.flann_Index(D, dict(algorithm=1, trees=4)), D, owner

    # ------------------------------------------------------------------ đóng khối: chuẩn bị, tính (nền), gộp
    def _seal_start(self) -> dict | None:
        """Luồng chính: lấy các khung đang mở làm khối mới, giữ trần RAM, chụp lại tập cặp đã thử."""
        members, self.open = self.open, []
        if not members:
            return None
        mb = P.INDEX_MB_PER_IMAGE * len(members)
        dropped_before = {k for k, blk in enumerate(self.blocks) if blk["idx"] is None}
        # trần RAM: bỏ khối cũ nhất khỏi RAM trước khi dựng chỉ mục mới (khối mới luôn giữ); khung tới sau sẽ được đếm
        # bù phiếu ở lượt cuối
        kept = [k for k, blk in enumerate(self.blocks) if blk["idx"] is not None]
        total = sum(self.blocks[k]["mb"] for k in kept) + mb
        while kept and total > self.budget_mb:
            k = kept.pop(0)
            total -= self.blocks[k]["mb"]
            self.blocks[k].update(idx=None, D=None, owner=None)
            self.dropped_blocks += 1
        return dict(members=members, mb=mb, b=len(self.blocks), dropped_before=dropped_before,
                    best={i: self.best.get(i) for i in members}, tried=set(self.tried), n=len(self.names))

    def _seal_compute(self, job: dict, workers: int) -> dict:
        """Dựng chỉ mục của khối, các khung trong khối tra lẫn nhau, chốt phiếu và kiểm cặp nhiều phiếu chưa thử lúc
        chuẩn bị. Chỉ đọc job và đặc trưng (FeatureStore có khoá), không đổi trạng thái chung, nên chạy ở luồng nền."""
        t = time.time()
        members = job["members"]
        idx, D, owner = self._build_index(members)
        blk = dict(members=members, idx=idx, D=D, owner=owner, mb=job["mb"])

        def one(i):
            Q = self._qdesc(i)
            return i, (job["best"][i] if len(Q) == 0 else self._knn(Q, blk, job["best"][i]))

        with ThreadPoolExecutor(min(workers, len(members))) as ex:
            best = dict(ex.map(one, members))
        votes = {i: self._votes_of(i, best[i], job["n"]) for i in members}
        cand = set()
        for i in members:
            cand |= self._vote_pairs(i, votes[i])
        seal_s = time.time() - t
        t = time.time()
        cand = sorted(c for c in cand if c not in job["tried"])
        rec: list = []
        edges = P.match_pairs(self.names, self.store, cand, workers=self.workers,
                              on_pair=lambda i, j, r, info: rec.append((i, j, r, info))) if cand else []
        return dict(blk=blk, best=best, votes=votes, edges=edges, rec=rec, seal_s=seal_s, verify_s=time.time() - t)

    def _seal_apply(self, job: dict, res: dict, upto: int) -> None:
        """Luồng chính: khối vào danh sách, chốt phiếu của các khung trong khối, ghi các cặp luồng nền đã kiểm (bỏ cặp luồng
        chính đã kiểm trong lúc chờ), rồi cho các khung tới trong lúc chờ (sau khung cuối của khối, trước upto) tra khối
        mới và kiểm cặp nhiều phiếu mới của chúng."""
        b = len(self.blocks)
        assert b == job["b"], (b, job["b"])
        self.blocks.append(res["blk"])
        for i in job["members"]:
            self.queried.setdefault(i, set()).add(b)
            if res["best"][i] is not None:
                self.best[i] = res["best"][i]
            self._add_votes(i, res["votes"][i])
            if not (job["dropped_before"] - self.queried[i]):
                self.best.pop(i, None)       # không cần đếm bù: bỏ láng giềng, chỉ giữ phiếu
        new = [x for x in sorted(res["rec"], key=lambda x: (x[0], x[1])) if (x[0], x[1]) not in self.tried]
        keep = {(i, j) for i, j, _, _ in new}
        self.tried.update(keep)
        self._count("votes", len(keep))
        for i, j, r, info in new:
            self.pair_S[(self.names[i], self.names[j])] = None if r is None else r["S"]
            if self.on_pair is not None:
                self.on_pair(1, i, j, r, info)
        self.edges += [e for e in res["edges"] if (e["ia"], e["ib"]) in keep]
        self.tm["seal_s"] += res["seal_s"]
        self.tm["verify_s"] += res["verify_s"]
        cand = set()
        for p in range(job["members"][-1] + 1, upto):
            self._query(p, [b])
            cand |= self._vote_pairs(p, self._vote_dict(p))
        self._verify(cand, 1, "votes")

    def _on_index_thread(self, fn, *args):
        """Mọi lần dựng chỉ mục bỏ phiếu (đóng khối nền, đóng khối cuối, đếm bù) chạy trên cùng một luồng riêng, theo đúng
        thứ tự. Chỉ mục FLANN dựng cây ngẫu nhiên bằng rand() của C; trên Windows mỗi luồng có dãy riêng bắt đầu từ đầu,
        nên mở luồng mới cho mỗi lần đóng khối thì từ khối 2 cây khác cách cũ (dựng nối tiếp trên luồng chính), và tập
        cặp bỏ phiếu đổi theo (23/11: ds_f1_0103 mất hai cặp nối 33 ảnh). Một luồng cố định giữ dãy nối tiếp như cũ."""
        if self._index_thread is None:
            self._index_thread = ThreadPoolExecutor(1, thread_name_prefix="stream-index")
        return self._index_thread.submit(fn, *args)

    def _seal_now(self) -> None:
        job = self._seal_start()
        if job is not None:
            res = self._on_index_thread(self._seal_compute, job, P.VOTE_WORKERS).result()
            self._seal_apply(job, res, job["members"][-1] + 1)

    def _seal_launch(self, apply_at: int) -> None:
        job = self._seal_start()
        if job is not None:
            self.pending = dict(job=job, fut=self._on_index_thread(self._seal_compute, job, SEAL_WORKERS),
                                apply_at=apply_at)

    def _apply_pending(self, upto: int) -> dict:
        """Đợi khối đang đóng ở luồng nền (nếu chưa xong) rồi gộp. Trả thời gian đợi và thời gian gộp."""
        pend, self.pending = self.pending, None
        t = time.time()
        res = pend["fut"].result()        # lỗi ở luồng nền được ném lại ở đây
        wait = time.time() - t
        self._seal_apply(pend["job"], res, upto)
        self.tm["seal_wait_s"] += wait
        return dict(applied=True, seal_wait_s=wait, apply_s=time.time() - t)

    def index_mb(self) -> float:
        """Chỉ mục bỏ phiếu đang giữ trong RAM (ước theo số khung), kể cả khối đã dựng xong ở luồng nền chưa gộp."""
        mb = sum(blk["mb"] for blk in self.blocks if blk["idx"] is not None)
        if self.pending is not None and self.pending["fut"].done():
            mb += self.pending["job"]["mb"]
        return mb

    # ------------------------------------------------------------------ một khung khoá
    def _comp_of(self, n: int) -> tuple[list[list[str]], dict[str, int]]:
        comps = components(self.names[:n], [e for e in self.edges if e["ib"] < n and e["ia"] < n])
        return comps, {x: ci for ci, c in enumerate(comps) for x in c}

    def _bridge(self, q: int, votes: dict[int, int]) -> None:
        n = q + 1
        comps, piece = self._comp_of(n)
        if piece[self.names[q]] == 0:
            return
        order = sorted(votes.items(), key=lambda x: (-x[1], x[0]))[:RANK_KEEP]
        cand, got = set(), 0
        for i, v in order:
            if v < BRIDGE_MIN_VOTES or got >= BRIDGE_K:
                break
            if i >= n or piece[self.names[i]] == piece[self.names[q]]:
                continue
            got += 1
            cand.add((min(q, i), max(q, i)))
        self._verify(cand, 3, "bridge")

    def process(self, q: int) -> dict:
        """Xử lý khung khoá q (theo đúng thứ tự). Trả thời gian từng phần và việc đã làm."""
        assert q == self.n_done, (q, self.n_done)
        info = {}
        t = time.time()
        self.extract(q + 1)
        info["sift_s"] = time.time() - t
        t = time.time()
        self._verify({(j, q) for j in range(max(0, q - P.WINDOW), q)}, 1, "time")
        self.n_cand = q + 1
        tr = self.track.get(q)
        if tr is not None and q > 0 and self.pair_S.get((self.names[q - 1], self.names[q])) is None:
            self.edges.append(dict(a=self.names[q - 1], b=self.names[q], ia=q - 1, ib=q, seq_gap=1, **tr))
            self.tried_by["track"] += 1
            info["track_edge"] = True
        info["near_s"] = time.time() - t
        if self.pending is not None and q >= self.pending["apply_at"]:
            info.update(self._apply_pending(q))     # trước khi khung q tra chỉ mục, nên khung q tra luôn khối mới
        t = time.time()
        self._query(q, range(len(self.blocks)))
        prov = self._vote_dict(q)
        self.tm["query_s"] += time.time() - t
        self._verify(self._vote_pairs(q, prov), 1, "votes")
        self.open.append(q)
        self.block_of[q] = len(self.blocks) + (self.pending is not None)
        full = len(self.open) >= self.seal
        if full:
            info["sealed"] = True
            if self.delay == 0:
                self._seal_now()
        self._bridge(q, self.votes.get(q, prov))
        info["vote_bridge_s"] = time.time() - t
        self.n_done = q + 1
        if self.n_done % self.resolve == 0:
            t = time.time()
            self._resolve()
            info["resolve_s"] = time.time() - t
        if full and self.delay > 0:
            self._seal_launch(q + self.delay)      # sau lần quét lại, nên hai việc không chạy cùng lúc
        return info

    def _resolve(self) -> None:
        sol = self._sweep(self.n_done)
        self.sol, self.sol_n = sol, self.n_done

    # ------------------------------------------------------------------ vị trí tạm cho trang trực tiếp
    def live_layout(self) -> dict:
        """Vị trí tạm (mét) của các khung khoá đã xử lý: lời giải gần nhất, khung mới hơn nối tiếp bằng cạnh tới khung đã có
        vị trí; khung chưa nối được xếp thành mảnh riêng. Trả dict(M={tên: 2x3}, piece={tên: số mảnh})."""
        from .build import lay_out

        n = self.n_done
        if n == 0:
            return dict(M={}, piece={})
        names = self.names[:n]
        if self.sol is not None:
            out = lay_out(self.names[:self.sol_n], self.sol, self.W, self.H)
            M = {k: np.asarray(v, float) for k, v in out["M"].items()}
            piece = dict(out["piece_of"])
            n_pieces = len(out["comps"])
        else:
            M, piece, n_pieces = {}, {}, 0
        from . import layers as L

        for k in range(self.sol_n, n):
            nm = names[k]
            best = None
            for e in self.edges:
                if e["ib"] == k and e["a"] in M and (best is None or e["n"] > best[0]):
                    best = (e["n"], e["a"], e["S"], False)
                elif e["ia"] == k and e["b"] in M and (best is None or e["n"] > best[0]):
                    best = (e["n"], e["b"], e["S"], True)
            if best is not None:
                _, other, S, inv = best
                S3 = np.vstack([np.asarray(S, float), [0, 0, 1]])
                Mo = np.vstack([M[other], [0, 0, 1]])
                M[nm] = (Mo @ (S3 if inv else np.linalg.inv(S3)))[:2]
                piece[nm] = piece[other]
            else:
                x_right = max([float(m[0, 2]) for m in M.values()], default=0.0) + self.W * L.GSD + 15.0
                M[nm] = L.to_map(np.array([[1.0, 0, 0], [0, 1.0, 0]]), np.array([x_right, 0.0]))
                piece[nm] = n_pieces
                n_pieces += 1
        return dict(M=M, piece=piece)

    def n_pieces(self) -> tuple[int, int]:
        comps, _ = self._comp_of(self.n_done)
        return len(comps), (len(comps[0]) if comps else 0)

    # ------------------------------------------------------------------ lượt cuối
    def finish(self, say=None, live=None) -> dict:
        """Sau khung khoá cuối: như build.place() cho mọi khung khoá, dùng lại mọi cặp đã kiểm."""
        from .build import lay_out

        say = say or (lambda s, f: None)
        live = live or (lambda kind, **kw: None)
        n = len(self.names)
        while self.n_done < n:          # khung còn đợi (người gọi thường đã xử lý hết)
            self.process(self.n_done)
        t0 = time.time()
        say("match", 0.0)
        if self.pending is not None:    # khối đang đóng ở luồng nền: việc của lúc bay, gộp nốt (thời gian tính vào lượt cuối)
            self._apply_pending(n)
        self.phase = "end"
        self._seal_now()
        # đếm bù phiếu: khung tới sau khi một khối bị bỏ khỏi RAM chưa tra khối đó
        t = time.time()
        for b, blk in enumerate(self.blocks):
            if blk["idx"] is not None:
                continue
            qs = [q for q in range(n) if b not in self.queried.get(q, set()) and b <= self.block_of[q]]
            if not qs:
                continue
            idx, D, owner = self._on_index_thread(self._build_index, blk["members"]).result()
            blk.update(idx=idx, D=D, owner=owner)
            with ThreadPoolExecutor(P.VOTE_WORKERS) as ex:
                list(ex.map(lambda q: self._query(q, [b]), qs))
            blk.update(idx=None, D=None, owner=None)
        for q in list(self.best):
            self._add_votes(q, self._vote_dict(q))
            self.best.pop(q, None)
        self.tm["makeup_s"] += time.time() - t
        if self._index_thread is not None:
            self._index_thread.shutdown(wait=False)
            self._index_thread = None
        say("match", 0.3)
        self._sweep(n)
        say("match", 1.0)
        match_s = time.time() - t0
        t = time.time()
        say("place", 0.0)
        sol = solve_flight(self.names, self.edges)
        out = lay_out(self.names, sol, self.W, self.H)
        say("place", 1.0)
        tm = dict(match_s=round(match_s, 1), place_s=round(time.time() - t, 1), pairs_tried=len(self.tried),
                  pairs_live=dict(self.tried_by), pairs_end=dict(self.tried_end), vote_blocks=len(self.blocks),
                  vote_blocks_dropped=self.dropped_blocks, seal=self.seal, seal_delay=self.delay,
                  **{k: round(v, 1) for k, v in self.tm.items()})
        return dict(**out, sol=sol, tm=tm, mode="stream", tried=dict(self.pair_S))
