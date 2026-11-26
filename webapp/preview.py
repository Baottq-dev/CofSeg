"""Hình trực quan từng bước xử lý cho khung "Processing" của trang Tải lên và xử lý.

Mỗi bước giữ hình mới nhất của nó, nên khi qua bước sau, hình của các bước trước vẫn xem lại được và người xem thấy cả
quá trình: ảnh vào -> khung video -> tán và hoa trên từng ảnh -> điểm đặc trưng -> cặp ảnh khớp nhau -> ảnh đặt lên mặt
bằng -> cây đã gộp -> bản đồ. Quy trình chỉ ghi dữ liệu (rẻ); hình chỉ vẽ khi có người xem và khi dữ liệu đã đổi.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .flower import level

LEVEL_BGR = [(140, 140, 140), (120, 210, 250), (60, 160, 245), (40, 60, 215)]   # cùng thang màu với bản đồ
REL_BGR = {1: (57, 123, 224), 2: (106, 196, 233), 3: (143, 157, 42)}            # thấy ở 1 / 2 / 3+ ảnh, như lớp tin cậy
BRAND = (63, 107, 47)
OTHER = (57, 123, 224)
BG = (228, 233, 231)          # màu nền của trang (#e7e9e4)
OUT_W, OUT_H = 1280, 720
THUMB = 240                   # cạnh dài ảnh thu nhỏ giữ cho các hình sau
STEPS = ["check", "frames", "segment", "features", "match", "place", "merge", "layers"]


def thumb(img: np.ndarray, side: int = THUMB) -> np.ndarray:
    s = side / max(img.shape[:2])
    return cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)


def _canvas() -> np.ndarray:
    return np.full((OUT_H, OUT_W, 3), BG, np.uint8)


def _fit(img: np.ndarray, w: int = OUT_W, h: int = OUT_H) -> np.ndarray:
    s = min(w / img.shape[1], h / img.shape[0])
    return cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def _center(img: np.ndarray) -> np.ndarray:
    c = _canvas()
    img = _fit(img)
    y, x = (OUT_H - img.shape[0]) // 2, (OUT_W - img.shape[1]) // 2
    c[y:y + img.shape[0], x:x + img.shape[1]] = img
    return c


def sheet(thumbs: list[np.ndarray], gap: int = 6) -> np.ndarray:
    """Lưới ảnh thu nhỏ theo thứ tự; ảnh cuối (mới nhất) có viền màu chính."""
    c = _canvas()
    n = len(thumbs)
    if not n:
        return c
    ar = thumbs[-1].shape[1] / thumbs[-1].shape[0]
    best = (0, 1, 1)
    for cols in range(1, n + 1):
        rows = math.ceil(n / cols)
        tw = min((OUT_W - gap * (cols + 1)) / cols, ((OUT_H - gap * (rows + 1)) / rows) * ar)
        if tw > best[0]:
            best = (tw, cols, rows)
    tw, cols, rows = best
    th = tw / ar
    x0 = (OUT_W - (cols * tw + (cols - 1) * gap)) / 2
    y0 = (OUT_H - (rows * th + (rows - 1) * gap)) / 2
    for i, t in enumerate(thumbs):
        r, q = divmod(i, cols)
        x, y = round(x0 + q * (tw + gap)), round(y0 + r * (th + gap))
        im = cv2.resize(t, (max(1, round(tw)), max(1, round(th))), interpolation=cv2.INTER_AREA)
        c[y:y + im.shape[0], x:x + im.shape[1]] = im
        if i == n - 1:
            cv2.rectangle(c, (x - 3, y - 3), (x + im.shape[1] + 2, y + im.shape[0] + 2), BRAND, 3)
    return c


def crowns_on(img: np.ndarray, rows: list[dict], scale: float, line: int = 2) -> np.ndarray:
    """Tán tô theo mức phủ hoa của chính tán đó, viền trắng."""
    if not rows:
        return img
    over = img.copy()
    polys = []
    for r in rows:
        p = np.round(np.asarray(r["poly"], np.float32) * scale).astype(np.int32)
        cov = r["flower_px"] / r["crown_px"] if r["crown_px"] else 0.0
        cv2.fillPoly(over, [p], LEVEL_BGR[level(cov)])
        polys.append(p)
    out = cv2.addWeighted(over, 0.45, img, 0.55, 0)
    cv2.polylines(out, polys, True, (255, 255, 255), line, cv2.LINE_AA)
    return out


def _read(path, side: int):
    """Ảnh thu nhỏ cạnh dài `side` và tỉ lệ so với ảnh gốc (đọc ở nửa độ phân giải cho nhanh)."""
    im = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    if im is None:
        return None, 1.0
    t = thumb(im, side)
    return t, t.shape[1] / (im.shape[1] * 2)


def _read_box(path, bw: int, bh: int):
    """Ảnh thu nhỏ vừa khung bw x bh và tỉ lệ so với ảnh gốc."""
    im = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    if im is None:
        return None, 1.0
    s = min(bw / im.shape[1], bh / im.shape[0])
    t = cv2.resize(im, (max(1, round(im.shape[1] * s)), max(1, round(im.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return t, t.shape[1] / (im.shape[1] * 2)


def _why(info: dict) -> str:
    """Lý do một cặp không nối, theo luật của mapping/pairs.verify."""
    from .mapping.pairs import MIN_INL, SCALE_FAR, SCALE_NEAR, STRONG_INL, STRONG_SHARE

    r = info.get("reason", "")
    if r == "scale":
        return (f"scale {info['scale']:.2f}; accepted {SCALE_NEAR[0]:.2f}–{SCALE_NEAR[1]:.2f}, or {SCALE_FAR[0]:.2f}–"
                f"{SCALE_FAR[1]:.0f} with at least {STRONG_INL} matching points and {STRONG_SHARE:.0%} of the candidates")
    if r == "few matching points":
        return f"{info.get('inliers', 0)} matching points, needs {MIN_INL}"
    return r or "no match"


def _jpeg(img: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()


class LiveFlight:
    """Trạng thái trực quan của một lần bay. event(kind, **data) do quy trình gọi; state() và jpeg(step) do máy chủ gọi."""

    def __init__(self, W: int | None = None, H: int | None = None):
        self.lock = threading.Lock()
        self.v = {s: 0 for s in STEPS}           # phiên bản hình của từng bước (0: chưa có hình)
        self.kpis: dict[str, list] = {s: [] for s in STEPS}
        self.cap: dict[str, str] = {s: "" for s in STEPS}
        self.d: dict[str, dict] = {s: {} for s in STEPS}
        self.cache: dict[str, tuple[int, bytes]] = {}
        self.thumbs: dict[str, np.ndarray] = {}
        self.order: list[str] = []
        self.paths: dict[str, Path] = {}
        self.seg_t0 = None
        self.crowns_total = 0
        self.pairs = dict(tested=0, joined=0)

    # ---------- ghi dữ liệu
    def _bump(self, step, kpis=None, cap=None):
        self.v[step] += 1
        if kpis is not None:
            self.kpis[step] = kpis
        if cap is not None:
            self.cap[step] = cap

    def _add_thumb(self, name, img):
        if name not in self.thumbs:
            self.order.append(name)
        self.thumbs[name] = thumb(img)

    def event(self, kind: str, **k) -> None:
        with self.lock:
            getattr(self, "_on_" + kind)(**k)

    def _on_input(self, i, n, name, img, path=None):
        self._add_thumb(name, img)
        if path is not None:
            self.paths[name] = Path(path)
        self._bump("check", [["images read", [i, n]]], name)

    def _on_video(self, img, width, height, fps, seconds, name):
        self.d["check"] = dict(img=thumb(img, 960))
        self._bump("check", [["resolution", f"{width} × {height}"], ["frames per second", fps, 1],
                             ["length", f"{seconds:.0f} s"]], name)

    def _on_frame(self, k, img, name, path=None):
        self._add_thumb(name, img)
        if path is not None:
            self.paths[name] = Path(path)
        self._bump("frames", [["frames extracted", k]], name)

    def _on_image(self, i, n, name, img, rows, ms, path=None):
        now = time.time()
        if self.seg_t0 is None:
            self.seg_t0 = now - ms / 1000
        self.crowns_total += len(rows)
        if path is not None:
            self.paths[name] = Path(path)
        if name not in self.thumbs:
            self._add_thumb(name, img)
        big = thumb(img, 960)
        s = big.shape[1] / img.shape[1]
        self.d["segment"] = dict(img=big, rows=[dict(poly=np.asarray(r["poly"]) * s, flower_px=r["flower_px"],
                                                     crown_px=r["crown_px"]) for r in rows])
        el = now - self.seg_t0
        self._bump("segment", [["images segmented", [i, n]], ["images per second", i / el if el > 0 else None, 2],
                               ["ms per image", ms, 0], ["crowns found", self.crowns_total]], name)

    def _on_features(self, i, path, K, n=None):
        name = Path(path).name
        self.paths.setdefault(name, Path(path))
        done = self.d["features"].get("done", 0) + 1
        counts = self.d["features"].get("counts", []) + [len(K)]
        self.d["features"] = dict(path=Path(path), K=np.asarray(K)[:: max(1, len(K) // 4000)], done=done, counts=counts)
        total = n or len(self.order) or done
        self._bump("features", [["images", [done, total]], ["features in this image", len(K)],
                                ["median per image", int(np.median(counts))]], name)

    def _on_pairs(self, stage, done, total):
        d = self.d["match"]
        d.update(stage=stage, done=done, total=total)
        self._match_kpis()

    def _on_pair(self, stage, a, b, ok, info, joined):
        """Hiện mọi cặp có từ 15 điểm khớp trở lên, nối được hay không; cặp gần như không chung gì thì bỏ qua."""
        self.pairs["tested"] += 1
        self.pairs["joined"] = max(self.pairs["joined"], joined)
        info = info or {}
        if ok or info.get("inliers", 0) >= 15:
            self.d["match"].update(a=a, b=b, ok=ok, pts=info.get("pts"), inl=info.get("inl"), inliers=info.get("inliers", 0),
                                   raw=info.get("raw", 0))
            self._match_kpis(bump=True, cap=f"{a} ↔ {b} · " + ("joined" if ok else "not joined: " + _why(info)))
        else:
            self._match_kpis(bump=False)

    def _match_kpis(self, bump=False, cap=None):
        d = self.d["match"]
        k = [["pass", [d.get("stage", 1), 3]], ["pairs checked", [d.get("done", 0), d.get("total", 0)]],
             ["pairs joined", self.pairs["joined"]], ["matching / candidate points, shown pair", [d.get("inliers", 0), d.get("raw", 0)]]]
        if bump:
            self._bump("match", k, cap)
        else:
            self.kpis["match"] = k

    def _on_placed(self, M, comps, W, H, size_m, edges):
        self.d["place"] = dict(M={n: np.asarray(m) for n, m in M.items()}, comps=comps, W=W, H=H)
        self._bump("place", [["images in the largest piece", [len(comps[0]) if comps else 0, len(M)]],
                             ["pieces", len(comps)], ["image pairs used", edges]], "")

    def _on_trees(self, trees, obs, k):
        self.d["merge"] = dict(trees=[(np.asarray(t["c"], float), int(t["n_images"])) for t in trees])
        multi = sum(t["n_images"] >= 2 for t in trees)
        self._bump("merge", [["crown views", obs], ["trees", len(trees)],
                             ["trees seen in 2+ images", f"{100 * multi / max(1, len(trees)):.0f}%"]], "")

    def _on_map(self, mosaic, px, crowns):
        self.d["layers"] = dict(mosaic=_fit(mosaic, OUT_W, OUT_H), scale=None, px=px, src=mosaic.shape[:2], crowns=crowns)
        self._bump("layers", [["crowns on the map", len(crowns)], ["zoom tiles", "0%"]], "")

    def _on_tiles(self, frac):
        if self.kpis["layers"]:
            self.kpis["layers"][1] = ["zoom tiles", f"{100 * frac:.0f}%"]

    # ---------- đọc
    def state(self) -> dict:
        with self.lock:
            return {s: dict(v=self.v[s], kpis=self.kpis[s], cap=self.cap[s]) for s in STEPS}

    def jpeg(self, step: str) -> bytes | None:
        with self.lock:
            v = self.v.get(step, 0)
            hit = self.cache.get(step)
            if not v or (hit and hit[0] == v):
                return hit[1] if hit else None
            snap = self._snapshot(step)
        img = self._render(step, snap)
        b = _jpeg(img)
        with self.lock:
            self.cache[step] = (v, b)
        return b

    def _snapshot(self, step):
        """Sao chép nông dữ liệu cần để vẽ (trong khoá), vẽ ở ngoài khoá."""
        d = dict(self.d[step])
        if step in ("check", "frames"):
            d["thumbs"] = [self.thumbs[n] for n in self.order]
        if step in ("place", "merge"):
            d["place"] = dict(self.d["place"])
            d["thumbs"] = dict(self.thumbs)
        return d

    def _render(self, step, d) -> np.ndarray:
        if step == "check":
            return _center(d["img"]) if "img" in d else sheet(d["thumbs"])
        if step == "frames":
            return sheet(d["thumbs"])
        if step == "segment":
            return _center(crowns_on(d["img"], d["rows"], 1.0))
        if step == "features":
            im, s = _read(d["path"], 960)
            if im is None:
                return _canvas()
            over = im.copy()
            for x, y in np.round(d["K"] * s).astype(int):
                cv2.circle(over, (int(x), int(y)), 2, (60, 230, 250), -1, cv2.LINE_AA)
            return _center(cv2.addWeighted(over, 0.85, im, 0.15, 0))
        if step == "match":
            return self._pair(d)
        if step == "place":
            return self._plan(d["place"], d["thumbs"])[0]
        if step == "merge":
            img, tf = self._plan(d["place"], d["thumbs"], outline=False)
            img = cv2.addWeighted(img, 0.45, np.full_like(img, 255), 0.55, 0)
            for c, n in d["trees"]:
                x, y = np.round(tf(c)).astype(int)
                cv2.circle(img, (int(x), int(y)), 3, REL_BGR[min(n, 3)], -1, cv2.LINE_AA)
            return img
        if step == "layers":
            m = d["mosaic"]
            s = m.shape[1] / d["src"][1] / d["px"]
            over = m.copy()
            polys = [np.round(np.asarray(c["poly"]) * s).astype(np.int32) for c in d["crowns"]]
            for c, p in zip(d["crowns"], polys):
                cv2.fillPoly(over, [p], LEVEL_BGR[c["level"]])
            img = cv2.addWeighted(over, 0.5, m, 0.5, 0)
            cv2.polylines(img, polys, True, (255, 255, 255), 1, cv2.LINE_AA)
            return _center(img)
        return _canvas()

    def _pair(self, d) -> np.ndarray:
        """Hai ảnh đặt cạnh nhau. Mọi cặp điểm qua ratio test đều vẽ: điểm khớp (qua RANSAC) chấm xanh, nối bằng đường
        mờ; cặp RANSAC loại chấm đỏ, không nối."""
        c = _canvas()
        if "a" not in d or d.get("pts") is None:
            return c
        pa, pb = self.paths.get(d["a"]), self.paths.get(d["b"])
        if pa is None or pb is None:
            return c
        bw, bh = (OUT_W - 18) // 2, OUT_H - 12
        (ia, sa), (ib, sb) = _read_box(pa, bw, bh), _read_box(pb, bw, bh)
        if ia is None or ib is None:
            return c
        xa, ya = 6 + (bw - ia.shape[1]) // 2, (OUT_H - ia.shape[0]) // 2
        xb, yb = OUT_W - 6 - bw + (bw - ib.shape[1]) // 2, (OUT_H - ib.shape[0]) // 2
        c[ya:ya + ia.shape[0], xa:xa + ia.shape[1]] = ia
        c[yb:yb + ib.shape[0], xb:xb + ib.shape[1]] = ib
        P = np.asarray(d["pts"], np.float32)
        inl = np.asarray(d["inl"], bool) if d.get("inl") is not None else np.zeros(len(P), bool)
        A = np.round(P[:, :2] * sa + [xa, ya]).astype(np.int32)
        B = np.round(P[:, 2:] * sb + [xb, yb]).astype(np.int32)
        for q in np.vstack([A[~inl], B[~inl]]):
            cv2.circle(c, (int(q[0]), int(q[1])), 2, (60, 60, 230), -1, cv2.LINE_AA)
        if inl.any():
            lines = c.copy()
            cv2.polylines(lines, [np.stack([p1, p2]) for p1, p2 in zip(A[inl], B[inl])], False, (90, 220, 120), 1, cv2.LINE_AA)
            c = cv2.addWeighted(lines, 0.35, c, 0.65, 0)
            for q in np.vstack([A[inl], B[inl]]):
                cv2.circle(c, (int(q[0]), int(q[1])), 2, (90, 220, 120), -1, cv2.LINE_AA)
        return c

    def _plan(self, p, thumbs, outline=True):
        """Mọi ảnh đặt lên mặt bằng theo lời giải, mỗi ảnh một viền; mảng lớn nhất viền màu chính, mảng khác màu cam."""
        c = _canvas()
        M, comps, W, H = p["M"], p["comps"], p["W"], p["H"]
        corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
        quads = {n: corners @ m[:, :2].T + m[:, 2] for n, m in M.items()}
        allq = np.vstack(list(quads.values()))
        lo, hi = allq.min(0), allq.max(0)
        pad = 16
        sc = min((OUT_W - 2 * pad) / max(1e-9, hi[0] - lo[0]), (OUT_H - 2 * pad) / max(1e-9, hi[1] - lo[1]))
        off = np.array([pad, pad]) + (np.array([OUT_W - 2 * pad, OUT_H - 2 * pad]) - (hi - lo) * sc) / 2

        def tf(pt):
            return (np.asarray(pt, float) - lo) * sc + off

        piece = {n: i for i, comp in enumerate(comps) for n in comp}
        for n, m in M.items():
            t = thumbs.get(n)
            if t is None:
                continue
            s_t = W / t.shape[1]
            A = np.hstack([sc * m[:, :2] * s_t, (sc * (m[:, 2] - lo) + off)[:, None]])
            warped = cv2.warpAffine(t, A, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            mask = cv2.warpAffine(np.full(t.shape[:2], 255, np.uint8), A, (OUT_W, OUT_H), flags=cv2.INTER_NEAREST)
            c[mask > 0] = warped[mask > 0]
        if outline:
            for n in M:
                q = np.round(tf(quads[n])).astype(np.int32)
                cv2.polylines(c, [q], True, BRAND if piece.get(n, 0) == 0 else OTHER, 1, cv2.LINE_AA)
        return c, tf

    def finish(self) -> None:
        """Hết xử lý: vẽ sẵn hình cuối của mọi bước rồi bỏ dữ liệu thô (ảnh thu nhỏ, ảnh ghép) cho nhẹ bộ nhớ."""
        for s in STEPS:
            try:
                self.jpeg(s)
            except Exception:  # noqa: BLE001  (hình xem trước không được làm hỏng lần bay)
                pass
        with self.lock:
            self.d = {s: {} for s in STEPS}
            self.thumbs.clear()
