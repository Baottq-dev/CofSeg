"""Nhánh stream: một phiên xử lý luồng (docs/10_web_trien_khai/stream_thoi_gian_thuc_2026-11-23/).

Nguồn -> khung khoá -> hàng đợi -> luồng xử lý khung khoá (phân đoạn + hoa, mapping.stream_map.StreamMapper.process)
-> trạng thái trực tiếp qua emit(kind, **data). Hết luồng (hoặc dừng): lượt cuối StreamMapper.finish, rồi bù thị sai,
gộp cây, lớp, ô bản đồ bằng đúng code của Upload (mapping.build.build).

Chưa có luồng thật, nên nguồn là mô phỏng:
- ImageReplay: ảnh gốc (không nén lại) phát theo giờ chụp trong tên ảnh DJI; khoảng nghỉ dài hơn GAP_CAP_S rút lại;
- VideoReplay: file video đọc theo đúng tốc độ quay; bám điểm KLT (Tracker) chọn khung khoá.
speed = 1 là đúng nhịp; 2 là nhanh gấp đôi; 0 là nhanh hết mức. Khi có luồng thật chỉ cần thêm một nguồn mới cùng giao
diện keyframes().

Phiên không biết gì về web (người dùng, cơ sở dữ liệu), nên chạy được trong tiến trình con (Jetson, segproc.py) hay trong
script đo.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from . import config as C
from .mapping import layers as L
from .mapping.placement import apply
from .mapping.stream_map import StreamMapper
from .video import normalize_frame

GAP_CAP_S = 30.0          # ảnh: khoảng nghỉ giữa hai ảnh dài hơn ngần này (thay pin) rút về ngần này
DEFAULT_INTERVAL_S = 7.0  # ảnh không có giờ chụp trong tên: trung vị của bộ dữ liệu là 6–8 s
TRACK_FPS = 15.0          # video: số khung/s đưa vào bám điểm
TRACK_LONG = 640          # cạnh dài của khung dùng để bám điểm
KF_OVERLAP = 0.65         # khung khoá mới khi phần chung với khung khoá trước còn dưới ngần này (dịch khoảng 35%)
MIN_TRACK = 20            # ít hơn ngần này điểm bám qua RANSAC là mất bám
MIN_ALIVE = 60            # điểm bám từ khung khoá còn sống ít hơn ngần này thì lấy khung khoá mới trước khi mất bám
MAX_CORNERS = 500
SCALE_KF = (0.85, 1.18)   # đổi độ cao quá khoảng này so với khung khoá trước thì lấy khung khoá mới
THUMB_LONG = 320
LIVE_MERGE_M = 0.8        # cây tạm trên trang trực tiếp: tâm tán cách nhau dưới ngần này coi là một cây
LEVEL_BGR = [(140, 140, 140), (120, 210, 250), (60, 160, 245), (40, 60, 215)]


# ---------------------------------------------------------------------------------------------- nguồn mô phỏng
def _wait_until(t_due: float, should_stop: Callable[[], bool]) -> None:
    while not should_stop():
        dt = t_due - time.time()
        if dt <= 0:
            return
        time.sleep(min(dt, 0.2))


class ImageReplay:
    """Bộ ảnh phát như luồng: mỗi ảnh là một khung khoá, tới theo giờ chụp."""

    kind = "images"

    def __init__(self, paths: list[Path], names: dict[Path, str] | None = None, speed: float = 1.0,
                 gap_cap: float = GAP_CAP_S):
        from .pipeline import capture_time, order_images

        names = {Path(k): v for k, v in (names or {}).items()}
        self.names = {Path(p): names.get(Path(p), Path(p).name) for p in paths}
        self.paths = order_images([Path(p) for p in paths], self.names)
        self.speed = speed
        ts = [capture_time(self.names[p]) for p in self.paths]
        t, acc = [0.0], 0.0
        for a, b in zip(ts, ts[1:]):
            dt = (b[0] - a[0]).total_seconds() if a and b else DEFAULT_INTERVAL_S
            acc += min(max(dt, 0.0), gap_cap)
            t.append(acc)
        self.t_src = t[:len(self.paths)]

    def count(self) -> int:
        return len(self.paths)

    def duration_s(self) -> float:
        return self.t_src[-1] if self.t_src else 0.0

    def keyframes(self, should_stop: Callable[[], bool], stats: dict) -> Iterator[dict]:
        t0 = time.time()
        for i, p in enumerate(self.paths):
            if self.speed > 0:
                _wait_until(t0 + self.t_src[i] / self.speed, should_stop)
            if should_stop():
                return
            stats.update(frames=i + 1, lag_s=round(max(0.0, time.time() - t0 - self.t_src[i] / max(self.speed, 1e-9)), 2)
                         if self.speed > 0 else 0.0)
            yield dict(name=p.name, path=p, img=None, t_src=self.t_src[i], track=None, brk=False)


class Tracker:
    """Bám điểm KLT trên khung thu nhỏ, chọn khung khoá theo độ dịch so với khung khoá trước.

    feed(khung) trả None (không phải khung khoá) hoặc dict(track=..., brk=...): track là phép đặt khung khoá trước ->
    khung này từ các điểm bám sống qua mọi khung giữa hai khung khoá (cùng dạng kết quả pairs.verify, toạ độ khung đã
    đưa về cạnh dài config.VIDEO_LONG_SIDE), None nếu đầu đoạn; brk = True khi là khung đầu đoạn mới sau mất bám."""

    def __init__(self, long_side: int = TRACK_LONG, kf_overlap: float = KF_OVERLAP, min_track: int = MIN_TRACK):
        self.long_side, self.kf_overlap, self.min_track = long_side, kf_overlap, min_track
        self.kf_pts = self.cur_pts = self.prev = None
        self.started = False
        self.pending_break = False
        self.n_kf = self.n_lost = self.n_frames = 0
        self.f = 1.0

    def _small(self, fr: np.ndarray) -> np.ndarray:
        h, w = fr.shape[:2]
        s = self.long_side / max(h, w)
        self.f = C.VIDEO_LONG_SIDE / self.long_side
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
        return cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)

    def _anchor(self, g: np.ndarray) -> bool:
        p = cv2.goodFeaturesToTrack(g, MAX_CORNERS, 0.01, 8)
        if p is None or len(p) < self.min_track:
            self.kf_pts = None
            return False
        self.kf_pts = p.reshape(-1, 2).astype(np.float32)
        self.cur_pts = self.kf_pts.copy()
        self.prev = g
        return True

    def _lost(self) -> None:
        self.n_lost += 1
        self.kf_pts = None
        self.pending_break = True

    def _edge(self, S: np.ndarray, inl: np.ndarray) -> dict:
        f = self.f
        Sf = S.astype(float).copy()
        Sf[:, 2] *= f
        ii = np.flatnonzero(inl)
        if len(ii) > 200:
            ii = np.random.default_rng(0).choice(ii, 200, replace=False)
        corr = np.hstack([self.kf_pts[ii] * f, self.cur_pts[ii] * f]).astype(np.float32)
        sc = float(np.hypot(S[0, 0], S[1, 0]))
        return dict(S=Sf, n=int(inl.sum()), raw=int(len(self.kf_pts)), corr=corr, far_scale=not (0.8 <= sc <= 1.25),
                    source="track")

    def feed(self, fr: np.ndarray) -> dict | None:
        self.n_frames += 1
        g = self._small(fr)
        if self.kf_pts is None:
            if not self._anchor(g):
                return None
            brk = self.started and self.pending_break
            self.started, self.pending_break = True, False
            self.n_kf += 1
            return dict(track=None, brk=brk)
        p0 = self.cur_pts.reshape(-1, 1, 2)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None, winSize=(21, 21), maxLevel=3, criteria=crit)
        if p1 is None:
            self._lost()
            return None
        back, st2, _ = cv2.calcOpticalFlowPyrLK(g, self.prev, p1, None, winSize=(21, 21), maxLevel=3, criteria=crit)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((back - p0).reshape(-1, 2), axis=1) < 1.0)
        self.kf_pts, self.cur_pts, self.prev = self.kf_pts[ok], p1.reshape(-1, 2)[ok], g
        if len(self.cur_pts) < self.min_track:
            self._lost()
            return None
        S, inl = cv2.estimateAffinePartial2D(self.kf_pts, self.cur_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if S is None or inl is None or int(inl.sum()) < self.min_track:
            self._lost()
            return None
        inl = inl.ravel().astype(bool)
        h, w = g.shape
        quad = apply(S, [[0, 0], [w, 0], [w, h], [0, h]]).astype(np.float32)
        rect = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
        inter, _ = cv2.intersectConvexConvex(quad.reshape(-1, 1, 2), rect.reshape(-1, 1, 2))
        sc = float(np.hypot(S[0, 0], S[1, 0]))
        if inter / (w * h) < self.kf_overlap or not (SCALE_KF[0] <= sc <= SCALE_KF[1]) or len(self.cur_pts) < MIN_ALIVE:
            edge = self._edge(S, inl)
            self._anchor(g)
            if self.kf_pts is None:          # khung không đủ điểm để bám tiếp: đoạn sau bắt đầu lại
                self.pending_break = True
            self.n_kf += 1
            return dict(track=edge, brk=False)
        return None


class VideoReplay:
    """File video phát như luồng: đọc từng khung theo tốc độ quay, bám điểm ở TRACK_FPS khung/s, khung khoá đưa về cạnh
    dài config.VIDEO_LONG_SIDE như video ở trang Upload."""

    kind = "video"

    def __init__(self, path: Path, speed: float = 1.0, track_fps: float = TRACK_FPS):
        self.path, self.speed, self.track_fps = Path(path), speed, track_fps
        cap = cv2.VideoCapture(str(self.path))
        self.vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        self.tracker = Tracker()

    def count(self) -> int:
        return self.n_frames

    def duration_s(self) -> float:
        return self.n_frames / self.vfps if self.vfps else 0.0

    def keyframes(self, should_stop: Callable[[], bool], stats: dict) -> Iterator[dict]:
        cap = cv2.VideoCapture(str(self.path))
        step = max(1, int(round(self.vfps / self.track_fps)))
        t0 = time.time()
        i, k, last, last_t, since_kf = 0, 0, None, 0.0, 0
        t_dec = 0.0
        try:
            while not should_stop():
                td = time.time()
                if not cap.grab():
                    break
                t_src = i / self.vfps
                if i % step:
                    t_dec += time.time() - td
                    i += 1
                    continue
                ok, fr = cap.retrieve()
                t_dec += time.time() - td
                if not ok:
                    break
                if self.speed > 0:
                    _wait_until(t0 + t_src / self.speed, should_stop)
                r = self.tracker.feed(fr)
                stats.update(frames=i + 1, decode_fps=round((i + 1) / max(t_dec, 1e-6), 1),
                             lag_s=round(max(0.0, time.time() - t0 - t_src / self.speed), 2) if self.speed > 0 else 0.0,
                             lost=self.tracker.n_lost, tracking=self.tracker.kf_pts is not None)
                if r is not None:
                    yield dict(name=f"kf_{k:05d}.jpg", path=None, img=normalize_frame(fr), t_src=t_src, **r)
                    k += 1
                    since_kf = 0
                else:
                    since_kf += 1
                last, last_t = fr, t_src
                i += 1
            # khung cuối: phần bay sau khung khoá cuối cũng vào bản đồ
            if last is not None and since_kf > 0 and not should_stop():
                yield dict(name=f"kf_{k:05d}.jpg", path=None, img=normalize_frame(last), t_src=last_t, track=None,
                           brk=True)
        finally:
            cap.release()


def make_source(spec: dict):
    """spec: dict(kind="images", paths=[...], names={đường dẫn: tên gốc}, speed) hoặc dict(kind="video", path, speed)."""
    if spec["kind"] == "images":
        return ImageReplay([Path(p) for p in spec["paths"]], {Path(k): v for k, v in (spec.get("names") or {}).items()},
                           float(spec.get("speed", 1.0)))
    if spec["kind"] == "video":
        return VideoReplay(Path(spec["path"]), float(spec.get("speed", 1.0)))
    raise ValueError(f"unknown stream source {spec['kind']}")


# ---------------------------------------------------------------------------------------------- phiên
def overlay_jpeg(img: np.ndarray, rows: list[dict], width: int = 960) -> bytes:
    over = img.copy()
    for r in rows:
        lv = L.level(r["flower_px"] / r["crown_px"]) if r["crown_px"] else 0
        cv2.fillPoly(over, [np.round(np.asarray(r["poly"])).astype(np.int32)], LEVEL_BGR[lv])
    out = cv2.addWeighted(over, 0.45, img, 0.55, 0)
    for r in rows:
        cv2.polylines(out, [np.round(np.asarray(r["poly"])).astype(np.int32)], True, (255, 255, 255), 3, cv2.LINE_AA)
    s = width / out.shape[1]
    out = cv2.resize(out, (width, int(out.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def _centroids(rows: list[dict], W: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """Tâm và độ phủ hoa của các tán nguyên (không chạm mép ảnh) của một khung khoá."""
    cs, cov = [], []
    b = L.BORDER_PX
    for r in rows:
        p = np.asarray(r["poly"], np.float32)
        if p[:, 0].min() < b or p[:, 1].min() < b or p[:, 0].max() > W - b or p[:, 1].max() > H - b:
            continue
        m = cv2.moments(p)
        if m["m00"] > 0 and r["crown_px"]:
            cs.append([m["m10"] / m["m00"], m["m01"] / m["m00"]])
            cov.append(r["flower_px"] / r["crown_px"])
    return np.asarray(cs, float).reshape(-1, 2), np.asarray(cov, float)


def live_trees(M: dict, cents: dict, merge_m: float = LIVE_MERGE_M) -> list[list[float]]:
    """Cây tạm cho trang trực tiếp: tâm tán của mọi khung khoá đặt theo vị trí tạm, gộp tâm cách nhau dưới merge_m.
    Chỉ để xem trong lúc bay; cây của bản đồ chốt do build.finish gộp như Upload."""
    pts, covs = [], []
    for n, m in M.items():
        c, cv = cents.get(n, (np.zeros((0, 2)), np.zeros(0)))
        if len(c):
            pts.append(apply(m, c))
            covs.append(cv)
    if not pts:
        return []
    P_, CV = np.vstack(pts), np.concatenate(covs)
    grid: dict[tuple[int, int], list[int]] = {}
    sx, sy, cnt, cs = [], [], [], []
    for (x, y), cv in zip(P_, CV):
        gx, gy = int(x // merge_m), int(y // merge_m)
        hit = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for t in grid.get((gx + dx, gy + dy), ()):
                    if (sx[t] / cnt[t] - x) ** 2 + (sy[t] / cnt[t] - y) ** 2 < merge_m ** 2:
                        hit = t
                        break
                if hit is not None:
                    break
            if hit is not None:
                break
        if hit is None:
            hit = len(cnt)
            sx.append(0.0), sy.append(0.0), cnt.append(0), cs.append(0.0)
            grid.setdefault((gx, gy), []).append(hit)
        sx[hit] += x
        sy[hit] += y
        cnt[hit] += 1
        cs[hit] += cv
    return [[round(sx[t] / cnt[t], 2), round(sy[t] / cnt[t], 2), L.level(cs[t] / cnt[t])] for t in range(len(cnt))]


def _rss_mb() -> float | None:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 2 ** 20, 1)
    except Exception:  # noqa: BLE001
        return None


class Session:
    """Một luồng -> một lần bay. segment(tên, khung) -> lượt tán (pipeline.flower_rows). emit(kind, **data) nhận trạng
    thái trực tiếp: "start", "reader", "keyframe", "phase". should_stop() = True thì nguồn dừng; khung đã tới vẫn được
    xử lý và lần bay vẫn được dựng từ phần đã bay."""

    def __init__(self, source, out: Path, segment: Callable[[str, np.ndarray], list[dict]], model_label: str = "",
                 emit: Callable[..., None] | None = None, should_stop: Callable[[], bool] | None = None,
                 display_names: dict[str, str] | None = None, mapper_kw: dict | None = None, thumbs: bool = True):
        self.source, self.out, self.segment, self.model_label = source, Path(out), segment, model_label
        self.emit = emit or (lambda kind, **k: None)
        self.should_stop = should_stop or (lambda: False)
        self.display_names = display_names or {}
        self.mapper_kw = mapper_kw or {}
        self.thumbs = thumbs
        self.reader_stats: dict = {}
        self.log: list[dict] = []
        self.queue_max = 0
        self.mapper: StreamMapper | None = None

    def _reader(self, q: queue.Queue, err: list) -> None:
        last_emit = 0.0
        try:
            for kf in self.source.keyframes(self.should_stop, self.reader_stats):
                kf["t_arrive"] = time.time()
                q.put(kf)
                self.queue_max = max(self.queue_max, q.qsize())
                if time.time() - last_emit > 1.0:
                    self.emit("reader", **self.reader_stats, queue=q.qsize())
                    last_emit = time.time()
        except Exception as e:  # noqa: BLE001
            err.append(e)
        finally:
            q.put(None)

    def run(self) -> dict:
        from .mapping.build import build
        from .pipeline import CACHE

        frames_dir = self.out / "frames"
        thumb_dir = self.out / "stream_thumbs"
        t_start = time.time()
        self.emit("start", source=self.source.kind, count=self.source.count(), duration_s=self.source.duration_s())
        q: queue.Queue = queue.Queue()
        err: list = []
        th = threading.Thread(target=self._reader, args=(q, err), daemon=True, name="stream-reader")
        th.start()
        names, paths, obs_img, cents = [], {}, {}, {}
        W = H = None
        rss0 = idx0 = None
        t_last_arrive = None
        while True:
            kf = q.get()
            if kf is None:
                break
            t0 = time.time()
            waiting = q.qsize()
            img = kf["img"] if kf["img"] is not None else cv2.imread(str(kf["path"]))
            if img is None:
                continue
            path = kf["path"]
            if path is None:
                frames_dir.mkdir(parents=True, exist_ok=True)
                path = frames_dir / kf["name"]
                cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            name = Path(path).name
            ts = time.time()
            rows = self.segment(name, img)
            seg_s = time.time() - ts
            if self.mapper is None:
                H, W = img.shape[:2]
                self.mapper = StreamMapper(W, H, CACHE, **self.mapper_kw)
            k = self.mapper.add_keyframe(Path(path), name, track=kf.get("track"))
            info = self.mapper.process(k)
            names.append(name)
            paths[name] = Path(path)
            obs_img[name] = rows
            cents[name] = _centroids(rows, W, H)
            td = time.time()
            lay = self.mapper.live_layout()
            pieces, largest = self.mapper.n_pieces()
            trees = live_trees(lay["M"], cents)
            thumb = None
            if self.thumbs:
                thumb_dir.mkdir(parents=True, exist_ok=True)
                s = THUMB_LONG / max(W, H)
                small = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
                thumb = thumb_dir / f"{k}.jpg"
                cv2.imwrite(str(thumb), small, [cv2.IMWRITE_JPEG_QUALITY, 75])
            jpeg = overlay_jpeg(img, rows)
            display_s = time.time() - td
            t_done = time.time()
            t_last_arrive = kf["t_arrive"]
            rss, imb = _rss_mb(), self.mapper.index_mb()
            if k == 19:
                rss0, idx0 = rss, imb
            rec = dict(k=k, name=name, t_src=round(kf["t_src"], 2), arrive_s=round(kf["t_arrive"] - t_start, 2),
                       wait_s=round(t0 - kf["t_arrive"], 3), latency_s=round(t_done - kf["t_arrive"], 3),
                       seg_s=round(seg_s, 3), display_s=round(display_s, 3), queue=waiting, crowns=len(rows),
                       pieces=pieces, largest=largest, rss_mb=rss, index_mb=imb, brk=bool(kf.get("brk")),
                       **{x: round(v, 3) if isinstance(v, float) else v for x, v in info.items()})
            self.log.append(rec)
            self.emit("keyframe", k=k, name=name, latency_s=rec["latency_s"], crowns=len(rows), queue=waiting,
                      pieces=pieces, largest=largest, M={n: np.round(m, 4).tolist() for n, m in lay["M"].items()},
                      piece=lay["piece"], trees=trees, jpeg=jpeg, thumb=str(thumb) if thumb else None, W=W, H=H,
                      reader=dict(self.reader_stats))
        th.join()
        if err:
            raise err[0]
        if not names:
            raise RuntimeError("no keyframe received")
        stream_s = time.time() - t_start
        self.emit("phase", phase="finishing")
        t_fin = time.time()
        r = build(names, paths, None, obs_img, self.out / "result", W=W, H=H, model_name=self.model_label,
                  placer=self.mapper.finish)
        s = r["summary"]
        lat = np.array([x["latency_s"] for x in self.log])
        rss_end, idx_end = (self.log[-1]["rss_mb"], self.log[-1]["index_mb"])
        s["display_names"] = {n: self.display_names.get(n, n) for n in names}
        s["stream"] = dict(
            source=self.source.kind, keyframes=len(names), frames=self.reader_stats.get("frames", len(names)),
            stopped=bool(self.should_stop()), stream_s=round(stream_s, 1), finish_s=round(time.time() - t_fin, 1),
            after_end_s=round(time.time() - t_last_arrive, 1), latency_p50_s=round(float(np.median(lat)), 3),
            latency_p95_s=round(float(np.percentile(lat, 95)), 3), latency_max_s=round(float(lat.max()), 3),
            queue_max=self.queue_max, rss_end_mb=rss_end, index_end_mb=idx_end, rss_kf20_mb=rss0, index_kf20_mb=idx0,
            reader=dict(self.reader_stats),
            tracker=dict(keyframes=self.source.tracker.n_kf, lost=self.source.tracker.n_lost,
                         frames=self.source.tracker.n_frames) if hasattr(self.source, "tracker") else None)
        res = self.out / "result"
        tj = res / "trees.json"
        trees = json.loads(tj.read_text(encoding="utf-8"))
        for t in trees:
            t["image_labels"] = [s["display_names"].get(n, n) for n in t["images"]]
        tj.write_text(json.dumps(trees, ensure_ascii=False), encoding="utf-8")
        (self.out / "images.json").write_text(json.dumps({n: str(paths[n]) for n in names}), encoding="utf-8")
        (res / "stream_log.json").write_text(json.dumps(self.log), encoding="utf-8")
        s["stream"].update(finish_s=round(time.time() - t_fin, 1), after_end_s=round(time.time() - t_last_arrive, 1))
        (res / "summary.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
        self.emit("phase", phase="done")
        return dict(summary=s, log=self.log, n=len(names))


def model_segmenter(model, estimator_name: str = "hsv") -> Callable[[str, np.ndarray], list[dict]]:
    from . import flower as FL
    from .pipeline import flower_rows

    est = FL.get(estimator_name)
    return lambda name, img: flower_rows(img, model.predict(img), est)
