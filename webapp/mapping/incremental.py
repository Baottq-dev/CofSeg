"""Dựng bản đồ với RAM không tăng theo số ảnh, và dựng dần theo vị trí trong lúc phát luồng thời gian thực
(docs/10_web_trien_khai/dung_dan_theo_vi_tri_2026-11-22/).

Cùng các bước tìm cặp và giải như build.place(), đổi hai chỗ tốn RAM:
- đặc trưng SIFT đọc từ đĩa khi cần (features.FeatureStore) thay vì giữ mọi ảnh trong RAM (khoảng 2,8 MB mỗi ảnh);
- chỉ mục bỏ phiếu tìm ảnh khác làn dựng theo khối (pairs.vote_blocked) thay vì một chỉ mục cho cả lần bay (khoảng
  25 MB mỗi ảnh, nên 850 ảnh cần khoảng 21 GB). Khối lớn nhất vừa RAM còn trống; lần bay nhỏ chỉ có một khối, tức
  đúng như cách hiện tại.
Kiểm trước 22/11 cho thấy hai cách nhẹ hơn (túi từ thị giác, chỉ mục chỉ giữ 1 000–2 000 điểm mỗi ảnh) tìm lại kém hơn
rõ rệt các cặp khác làn mà chỉ mục đủ tìm được, nên không dùng.

Thời gian thực (`step`, gọi lặp trong luồng nền khi có khung mới): mỗi khung được trích SIFT đầy đủ và kiểm với
pairs.WINDOW khung trước nó; cứ RESOLVE_EVERY khung thì giải lại vị trí và kiểm các cặp có vết phủ chồng nhau chưa thử,
kể cả khung ở làn bên (dựng dần theo vị trí). Hết luồng, `place` chạy nốt bỏ phiếu, thêm cặp theo vết phủ, nối mảng và
giải, như với một lần bay tải lên. Kết quả cùng dạng với build.place().
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from . import features as F
from . import pairs as P
from .placement import solve_flight

RESOLVE_EVERY = 20                         # thời gian thực: giải lại và thêm cặp theo vết phủ sau ngần này khung mới
GLOBAL_MB_PER_IMAGE = P.INDEX_MB_PER_IMAGE + 2.8   # cách hiện tại: chỉ mục bỏ phiếu + đặc trưng giữ trong RAM
RESERVE_MB = 1536.0
MIN_BLOCK = 8


def _avail_mb() -> float | None:
    try:
        import psutil

        return psutil.virtual_memory().available / 2 ** 20
    except Exception:  # noqa: BLE001
        return None


def map_mode(n_images: int, setting: str = "auto") -> str:
    """'global' (cách hiện tại) hay 'incremental'. Tự chọn: incremental khi chỉ mục bỏ phiếu và đặc trưng của cả lần
    bay không vừa RAM còn trống lúc gọi (giữ lại RESERVE_MB)."""
    if setting in ("global", "incremental"):
        return setting
    avail = _avail_mb()
    if avail is None:
        return "global"
    return "incremental" if n_images * GLOBAL_MB_PER_IMAGE > avail - RESERVE_MB else "global"


def vote_block(n_images: int) -> int:
    """Số ảnh mỗi khối chỉ mục bỏ phiếu: lớn nhất vừa RAM còn trống, không quá số ảnh."""
    avail = _avail_mb()
    if avail is None:
        return min(n_images, 64)
    return int(max(MIN_BLOCK, min(n_images, (avail - RESERVE_MB) // P.INDEX_MB_PER_IMAGE)))


class IncrementalMapper:
    def __init__(self, W: int, H: int, cache_dir: Path, workers: int | None = None, sift_workers: int | None = None,
                 keep: int = 48, block: int | None = None):
        self.W, self.H = W, H
        self.store = F.FeatureStore([], cache_dir, keep=keep)
        self.names: list[str] = []
        self.edges: list[dict] = []
        self.tried: set[tuple[int, int]] = set()
        self.n_feat = 0      # ảnh đã có đặc trưng trên đĩa
        self.n_cand = 0      # ảnh đã kiểm với các ảnh liền trước
        self.n_spatial = 0   # số ảnh lúc thêm cặp theo vết phủ lần trước
        self.workers = workers
        self.sift_workers = sift_workers
        self.block = block
        self.on_pair = None  # on_pair(stage, i, j, r, info)
        self.on_feat = None  # on_feat(i, f) với f["K"]
        self.tm = dict(sift_s=0.0, solve_s=0.0, vote_s=0.0)
        self.tried_by = dict(time=0, votes=0, spatial=0, bridge=0)
        self.vote_blocks = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.names)

    def add(self, path: Path, name: str | None = None) -> int:
        with self._lock:
            self.names.append(name or Path(path).name)
            return self.store.append(Path(path))

    def extract(self, upto: int | None = None, progress=None) -> None:
        upto = len(self.names) if upto is None else upto
        new = list(range(self.n_feat, upto))
        if new:
            t = time.time()
            self.store.extract(new, workers=self.sift_workers, progress=progress, on_feat=self.on_feat)
            self.n_feat = upto
            self.tm["sift_s"] += time.time() - t

    def _verify(self, cand, stage: int, source: str, progress=None) -> int:
        cand = sorted({c for c in cand if c not in self.tried})
        if not cand:
            return 0
        self.tried.update(cand)
        self.tried_by[source] += len(cand)
        cb = None
        if self.on_pair is not None:
            cb = lambda i, j, r, info: self.on_pair(stage, i, j, r, info)  # noqa: E731
        self.edges += P.match_pairs(self.names, self.store, cand, workers=self.workers, on_pair=cb, progress=progress)
        return len(cand)

    def _near(self, hi: int, progress=None) -> None:
        """Mỗi ảnh n_cand..hi-1 với pairs.WINDOW ảnh trước nó."""
        cand = {(j, i) for i in range(self.n_cand, hi) for j in range(max(0, i - P.WINDOW), i)}
        self.n_cand = hi
        self._verify(cand, 1, "time", progress)

    def _solve(self, hi: int) -> dict:
        t = time.time()
        sol = solve_flight(self.names[:hi], [e for e in self.edges if e["ib"] < hi])
        self.tm["solve_s"] += time.time() - t
        return sol

    def _spatial(self, hi: int, progress=None) -> dict:
        """Giải lại vị trí của ảnh 0..hi-1 rồi kiểm các cặp có vết phủ chồng nhau chưa thử."""
        sol = self._solve(hi)
        self._verify(P.spatial_candidates(self.names[:hi], sol["G"], sol["comps"], self.tried, self.W, self.H),
                     2, "spatial", progress)
        self.n_spatial = hi
        return sol

    def step(self) -> None:
        """Thời gian thực: trích đặc trưng và kiểm các khung mới với khung liền trước; cứ RESOLVE_EVERY khung thì giải
        lại và thêm cặp theo vết phủ (dựng dần theo vị trí)."""
        with self._lock:
            hi = len(self.names)
        self.extract(hi)
        self._near(hi)
        if hi - self.n_spatial >= RESOLVE_EVERY:
            self._spatial(hi)

    def place(self, say=None, live=None) -> dict:
        """Mọi ảnh đã add(): như build.place() (liền trước + bỏ phiếu, thêm cặp theo vết phủ, nối mảng, giải) với RAM
        không tăng theo số ảnh. Cùng dạng kết quả với build.place()."""
        from .build import lay_out

        say = say or (lambda s, f: None)
        live = live or (lambda kind, **kw: None)
        n = len(self.names)
        found = [0]

        def on_pair(stage, i, j, r, info):
            if r is not None:
                found[0] += 1
            live("pair", stage=stage, a=self.names[i], b=self.names[j], ok=r is not None, info=info, joined=found[0])

        def prog(stage, lo, hi):
            return lambda d, m: (say("match", lo + (hi - lo) * d / max(1, m)), live("pairs", stage=stage, done=d, total=m))

        self.on_pair = on_pair
        t0 = time.time()
        self.extract(n)
        say("match", 0.0)
        self._near(n, prog(1, 0.0, 0.2))
        t = time.time()
        block = self.block or vote_block(n)
        cand, ranks = P.vote_blocked(self.store, block, progress=lambda d, m: say("match", 0.2 + 0.2 * d / m))
        self.vote_blocks = -(-n // block)
        self.tm["vote_s"] += time.time() - t
        self._verify(cand, 1, "votes", prog(1, 0.4, 0.75))
        sol1 = self._spatial(n, prog(2, 0.75, 0.9))
        sol1 = self._solve(n)
        self._verify(P.bridge_candidates(self.names, None, sol1["comps"], self.tried, ranks=ranks), 3, "bridge",
                     prog(3, 0.9, 1.0))
        say("match", 1.0)
        match_s = time.time() - t0

        t = time.time()
        say("place", 0.0)
        sol = solve_flight(self.names, self.edges)
        out = lay_out(self.names, sol, self.W, self.H)
        say("place", 1.0)
        tm = dict(match_s=round(match_s, 1), place_s=round(time.time() - t, 1), pairs_tried=len(self.tried),
                  pairs_by_source=dict(self.tried_by), vote_block=block, vote_blocks=self.vote_blocks,
                  vote_s=round(self.tm["vote_s"], 1), solve_s=round(self.tm["solve_s"], 1))
        return dict(**out, sol=sol, tm=tm, mode="incremental")
