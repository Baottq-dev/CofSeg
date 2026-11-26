"""Hàng đợi việc: một luồng, xử lý từng lần bay một (Chương V: không cần xử lý đồng thời).
Mô hình nạp một lần và giữ lại; trang Hệ thống đổi loại mô hình (cuối / YOLO26n-seg / gốc)."""

from __future__ import annotations

import json
import queue
import shutil
import threading
import time
import traceback
from pathlib import Path

import cv2

from . import config as C
from . import db, segproc
from .model import CrownModel, fold_for_field, model_label
from .pipeline import STEPS, order_images, run_flight
from .preview import LiveFlight
from .video import extract_frames

_q: "queue.Queue[dict]" = queue.Queue()
_progress: dict[str, dict] = {}
_live: dict[str, LiveFlight] = {}   # hình trực quan từng bước của các lần bay xử lý từ khi máy chủ chạy
_models: dict[tuple[str, int], CrownModel] = {}
_mlock = threading.Lock()
SETTINGS = C.STORAGE / "settings.json"
GPU_LOCK = threading.Lock()  # một việc suy luận tại một lúc (lô, thời gian thực, đo tốc độ)


def current_kind() -> str:
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8")).get("model_kind", "final")
    except Exception:
        return "final"


def set_kind(kind: str) -> None:
    if kind not in ("final", "yolo26n", "base"):
        raise ValueError(kind)
    SETTINGS.write_text(json.dumps({"model_kind": kind}), encoding="utf-8")


def get_model(kind: str, fold: int, allow_unchecked: bool = False) -> CrownModel:
    with _mlock:
        key = (kind, fold)
        if key not in _models:
            m = CrownModel(kind, fold, allow_unchecked=allow_unchecked)
            m.warmup()
            _models[key] = m
        return _models[key]


def loaded_models() -> list[dict]:
    return [dict(kind=k, fold=f, provider=m.provider, file=m.path.name, conf=m.conf) for (k, f), m in _models.items()]


def progress(fid: str) -> dict | None:
    return _progress.get(fid)


def live_state(fid: str) -> dict:
    lf = _live.get(fid)
    return lf.state() if lf else {}


def live_jpeg(fid: str, step: str) -> bytes | None:
    lf = _live.get(fid)
    return lf.jpeg(step) if lf else None


def _set(fid: str, step: str, frac: float, note: str = "") -> None:
    p = _progress.setdefault(fid, {s: dict(state="waiting", frac=0.0, note="") for s in STEPS})
    i = STEPS.index(step)
    for s in STEPS[:i]:
        if p[s]["state"] != "skipped":
            p[s].update(state="done", frac=1.0)
    p[step].update(state="done" if frac >= 1.0 else "running", frac=round(frac, 3), note=note)
    p["_updated"] = time.time()


def submit(fid: str, kind: str, **kw) -> None:
    _progress[fid] = {s: dict(state="waiting", frac=0.0, note="") for s in STEPS}
    _live.pop(fid, None)
    db.x("update flights set status='queued' where id=?", (fid,))
    _q.put(dict(fid=fid, kind=kind, **kw))


def _worker() -> None:
    while True:
        job = _q.get()
        fid = job["fid"]
        try:
            _run(job)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            db.x("update flights set status='failed', error=?, finished=? where id=?", (str(e)[:500], time.time(), fid))
        finally:
            if fid in _live:
                _live[fid].finish()
            _q.task_done()


def _run(job: dict) -> None:
    fid = job["fid"]
    f = db.q("select * from flights where id=?", (fid,), one=True)
    if f is None:
        return
    d = C.FLIGHTS / fid
    db.x("update flights set status='running' where id=?", (fid,))
    t0 = time.time()
    lf = _live[fid] = LiveFlight()
    live = lf.event
    if job["kind"] == "video":
        _set(fid, "check", 0.0)
        cap = cv2.VideoCapture(str(job["video"]))
        ok, fr = cap.read()
        info = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                float(cap.get(cv2.CAP_PROP_FPS) or 0.0), int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        cap.release()
        if ok:
            live("video", img=fr, width=info[0], height=info[1], fps=info[2],
                 seconds=info[3] / info[2] if info[2] else 0.0, name=job.get("video_name") or Path(job["video"]).name)
        _set(fid, "check", 1.0, job.get("check_note", ""))
        frames = extract_frames(Path(job["video"]), d / "frames", mode=job.get("frame_mode", "fps"),
                                fps=float(job.get("fps", 1.0)), shift=float(job.get("shift", 0.5)),
                                progress=lambda fr, note="": _set(fid, "frames", fr, note),
                                on_frame=lambda k, fr, p: live("frame", k=k, img=fr, name=p.name, path=p))
        _set(fid, "frames", 1.0, f"{len(frames)} frames")
        paths = frames
        names = {p: p.name for p in paths}
    else:
        _progress[fid]["frames"].update(state="skipped", frac=1.0, note="images")
        paths = [Path(p) for p in job["images"]]
        names = {Path(p): n for p, n in job["sort_names"].items()} if job.get("sort_names") else {p: p.name for p in paths}
        names = {Path(k): v for k, v in names.items()}
        paths = order_images(paths, names)
        for i, p in enumerate(paths):   # ảnh thu nhỏ: hình của bước kiểm tệp và của bước đặt ảnh
            im = cv2.imread(str(p), cv2.IMREAD_REDUCED_COLOR_4)
            if im is not None:
                live("input", i=i + 1, n=len(paths), name=p.name, img=im, path=p)
            _set(fid, "check", (i + 1) / len(paths), f"{i + 1}/{len(paths)}")
        _set(fid, "check", 1.0, job.get("check_note", ""))
    if len(paths) == 0:
        raise ValueError("no usable image")
    fold = fold_for_field(int(f["field"]) if str(f["field"]).isdigit() else None)
    kind = job.get("model_kind") or current_kind()
    with GPU_LOCK:
        say = lambda step, fr, note="": _set(fid, step, fr, note)  # noqa: E731
        shown = {p: names.get(p, p.name) for p in paths}
        if segproc.use_child():
            # Jetson: phân đoạn và phần ghép bản đồ chạy trong hai tiến trình con; web không giữ RAM của chúng (segproc.py)
            db.x("update flights set model=?, n_images=? where id=?", (model_label(kind, fold), len(paths), fid))
            r = segproc.run_flight_in_children(paths, d / "result", kind, fold, job.get("estimator", "hsv"),
                                               say=say, display_names=shown, live=live)
        else:
            model = get_model(kind, fold)
            db.x("update flights set model=?, n_images=? where id=?", (model.label, len(paths), fid))
            r = run_flight(paths, d / "result", model, job.get("estimator", "hsv"), say=say, display_names=shown,
                           live=live)
    s = r["summary"]
    s["timings"]["total_s"] = round(time.time() - t0, 1)
    (d / "result" / "summary.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    for x in r["per_image"]:
        db.add_timing("image", x, fid)
    db.add_timing("flight", dict(n_images=len(paths), **s["timings"]), fid)
    small = {k: s[k] for k in ("n_trees", "coverage_mean", "level_pct", "cv", "quality")}
    db.x("update flights set status='done', finished=?, summary=? where id=?", (time.time(), json.dumps(small), fid))
    for st in STEPS:
        if _progress[fid][st]["state"] != "skipped":
            _progress[fid][st].update(state="done", frac=1.0)
    if job["kind"] == "video" and job.get("drop_video", False):
        Path(job["video"]).unlink(missing_ok=True)


def delete_flight(fid: str) -> None:
    db.x("delete from timings where flight_id=?", (fid,))
    db.x("delete from flights where id=?", (fid,))
    shutil.rmtree(C.FLIGHTS / fid, ignore_errors=True)
    _progress.pop(fid, None)


INTERRUPTED = "interrupted: the server stopped while this flight was being processed; upload it again"


def recover_interrupted() -> int:
    """Hàng đợi nằm trong bộ nhớ, nên lần bay đang chờ hoặc đang xử lý khi máy chủ dừng (tắt, hết RAM) sẽ không bao giờ
    chạy tiếp. Đánh dấu chúng thất bại để người dùng thấy lý do và xoá được. Không tự chạy lại: nếu máy chủ chết vì
    chính lần bay đó (hết RAM), chạy lại sẽ chết tiếp."""
    n = db.q("select count(*) n from flights where status in ('queued','running')", one=True)["n"]
    db.x("update flights set status='failed', error=?, finished=? where status in ('queued','running')",
         (INTERRUPTED, time.time()))
    return n


def start() -> None:
    n = recover_interrupted()
    if n:
        print(f"[CoffeeSeg] {n} flight(s) interrupted by the last stop marked as failed", flush=True)
    threading.Thread(target=_worker, daemon=True, name="flight-queue").start()
