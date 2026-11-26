"""Chế độ Stream của trang "Stream and upload": quản lý phiên stream (stream.Session) cho web
(docs/10_web_trien_khai/stream_thoi_gian_thuc_2026-11-23/).

Chưa có luồng thật, nên luồng được mô phỏng bằng ảnh hoặc video tải lên (hoặc bộ ảnh của bộ dữ liệu), phát lại đúng nhịp
như đang bay. Mỗi lúc một phiên; phiên giữ GPU (GPU_LOCK) như một lần bay của hàng đợi Upload. Trên Jetson cả phiên chạy
trong một tiến trình con (segproc.run_stream_in_child), nên tiến trình web không giữ mô hình lẫn RAM của bước ghép.
Hết luồng (hoặc bấm dừng) thì phần đã bay được dựng thành một lần bay như Upload.

Trạng thái trực tiếp: khung khoá vừa xử lý kèm tán (frame_jpeg), danh sách khung khoá (độ trễ, số tán), vị trí tạm của
mọi khung khoá (mét, cập nhật khi giải lại), cây tạm, số mảnh, hàng đợi, tốc độ đọc nguồn.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
import traceback
from pathlib import Path

from fastapi import HTTPException

from . import config as C
from . import db, segproc
from . import stream as ST
from .jobs import GPU_LOCK, current_kind, get_model
from .model import fold_for_field, model_label

SPEEDS = (0.0, 1.0, 2.0, 4.0, 8.0)   # 1 = đúng nhịp; 0 = nhanh hết mức
_S: dict = {"running": False}
_lock = threading.Lock()
_stop = threading.Event()
_last: dict = {}


def sources() -> list[dict]:
    """Bộ ảnh của bộ dữ liệu phát được như luồng (ngoài ảnh/video người dùng tải lên)."""
    return [dict(id=f"dataset:{k}", label=k, kind="dataset") for k in C.REALTIME_FOLDERS]


def dataset_spec(source: str) -> dict:
    kind, _, name = source.partition(":")
    if kind != "dataset" or name not in C.REALTIME_FOLDERS:
        raise HTTPException(400, "unknown source")
    d = C.REALTIME_FOLDERS[name]
    paths = sorted(p for p in d.iterdir() if p.suffix.lower() in C.ALLOWED_IMAGE) if d.exists() else []
    if not paths:
        raise HTTPException(400, "no image in this source")
    return dict(kind="images", paths=[str(p) for p in paths], names={})


def start(spec: dict, user: dict, field: str, estimator: str, speed: float, name: str, fid: str | None = None,
          n_images: int = 0, flight_date: str = "") -> dict:
    """spec: stream.make_source (chưa có speed). fid: lần bay đã có thư mục (ảnh/video vừa tải lên); None thì tạo mới."""
    if speed not in SPEEDS:
        raise HTTPException(400, f"speed must be one of {', '.join(str(s) for s in SPEEDS)}")
    with _lock:
        if _S.get("running"):
            raise HTTPException(409, "a stream is already running")
        fid = fid or secrets.token_hex(8)
        _stop.clear()
        _S.clear()
        _S.update(running=True, owner=user["id"], fid=fid, phase="waiting", t0=time.time(), source=spec["kind"],
                  speed=speed, count=None, duration_s=None, keyframes=[], thumbs={}, M={}, piece={}, trees=[], version=0,
                  jpeg=None, reader={}, latency_s=None, queue=0, pieces=0, largest=0, W=None, H=None, final=None,
                  error=None, name=name)
        db.x("insert into flights (id, owner_id, field, flight_date, n_images, source, status, estimator, created, name, "
             "progress) values (?,?,?,?,?,?,?,?,?,?,?)", (fid, user["id"], field, flight_date, n_images, "stream", "running",
                                                         estimator, time.time(), name, "stream"))
        th = threading.Thread(target=_run, args=(fid, dict(spec, speed=speed), field, estimator), daemon=True,
                              name="stream")
        th.start()
    return dict(id=fid)


def stop(user: dict) -> dict:
    if _S.get("running") and (_S.get("owner") == user["id"] or user["role"] == "admin"):
        _stop.set()
    return dict(ok=True)


def _emit(kind: str, **d) -> None:
    if kind == "start":
        _S.update(phase="stream", count=d.get("count"), duration_s=d.get("duration_s"))
    elif kind == "reader":
        _S["reader"] = {k: v for k, v in d.items()}
    elif kind == "keyframe":
        _S["keyframes"].append(dict(k=d["k"], name=d["name"], latency_s=d["latency_s"], crowns=d["crowns"]))
        if d.get("thumb"):
            _S["thumbs"][d["k"]] = d["thumb"]
        _S.update(M=d["M"], piece=d["piece"], trees=d["trees"], jpeg=d["jpeg"], latency_s=d["latency_s"],
                  queue=d["queue"], pieces=d["pieces"], largest=d["largest"], W=d["W"], H=d["H"],
                  reader=d.get("reader") or _S["reader"])
        _S["version"] += 1
    elif kind == "phase":
        _S["phase"] = d["phase"]


def _run(fid: str, spec: dict, field: str, estimator: str) -> None:
    d = C.FLIGHTS / fid
    d.mkdir(parents=True, exist_ok=True)
    shown = {Path(p).name: n for p, n in (spec.get("names") or {}).items()}
    try:
        fold = fold_for_field(int(field) if field.isdigit() else None)
        kind = current_kind()
        with GPU_LOCK:
            db.x("update flights set model=? where id=?", (model_label(kind, fold), fid))
            if segproc.use_child():
                r = segproc.run_stream_in_child(dict(source=spec, out=str(d), kind=kind, fold=fold, estimator=estimator,
                                                     display_names=shown), _emit, _stop)
            else:
                model = get_model(kind, fold)
                sess = ST.Session(ST.make_source(spec), d, ST.model_segmenter(model, estimator), model.label,
                                  emit=_emit, should_stop=_stop.is_set, display_names=shown)
                r = sess.run()
        s = r["summary"]
        small = {k: s[k] for k in ("n_trees", "coverage_mean", "level_pct", "cv", "quality")}
        db.x("update flights set status='done', finished=?, summary=?, n_images=? where id=?",
             (time.time(), json.dumps(small), s["stream"]["keyframes"], fid))
        db.add_timing("stream", {k: v for k, v in s["stream"].items() if isinstance(v, (int, float))
                                 and not isinstance(v, bool)}, fid)
        _S["final"] = fid
        _S["phase"] = "done"
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        _S["error"] = str(e)[:300] or type(e).__name__
        _S["phase"] = "failed"
        db.x("update flights set status='failed', error=?, finished=? where id=?", (_S["error"], time.time(), fid))
    finally:
        _last.update(latency_s=_S.get("latency_s"), keyframes=len(_S.get("keyframes", [])), t=time.time(),
                     source=_S.get("source"))
        _S["running"] = False


def _visible(user: dict) -> bool:
    return "fid" in _S and (_S.get("owner") == user["id"] or user["role"] == "admin")


def state(user: dict, since: int = 0, version: int = -1) -> dict:
    """since: số khung khoá trình duyệt đã có; version: phiên bản vị trí/cây trình duyệt đã có (khác thì gửi lại cả)."""
    if not _visible(user):
        return dict(running=False, idle=True)
    out = {k: _S.get(k) for k in ("running", "phase", "fid", "source", "speed", "count", "duration_s", "reader",
                                  "latency_s", "queue", "pieces", "largest", "final", "error", "W", "H", "version",
                                  "name")}
    out["elapsed_s"] = round(time.time() - _S["t0"], 1)
    out["n_keyframes"] = len(_S["keyframes"])
    out["keyframes"] = _S["keyframes"][since:]
    if version != _S["version"]:
        out.update(M=_S["M"], piece=_S["piece"], trees=_S["trees"])
    return out


def frame_jpeg(user: dict) -> bytes | None:
    return _S.get("jpeg") if _visible(user) else None


def thumb_path(user: dict, k: int) -> Path | None:
    if not _visible(user):
        return None
    p = _S.get("thumbs", {}).get(k)
    return Path(p) if p else None


def last_stats() -> dict:
    return dict(_last)
