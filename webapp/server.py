"""CoffeeSeg web: một tiến trình FastAPI trên laptop, dùng qua trình duyệt trong mạng LAN (Chương V).

    python -m webapp.server            (env CoffeeSegApp, từ gốc repo)

Mô hình tán nạp khi khởi động; các lần bay xử lý từng cái một từ hàng đợi.
"""

from __future__ import annotations

import ipaddress
import json
from contextlib import asynccontextmanager
import os
import secrets
import threading
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("YOLO_OFFLINE", "True")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from . import auth, db, jobs, metrics, realtime  # noqa: E402
from . import config as C  # noqa: E402
from .mapping import export as EX  # noqa: E402
from .model import catalogue  # noqa: E402
from .uploads import UploadError, accept  # noqa: E402

@asynccontextmanager
async def _lifespan(_app):
    _startup()  # định nghĩa ở cuối file
    yield


app = FastAPI(title="CoffeeSeg", docs_url=None, redoc_url=None, openapi_url=None, lifespan=_lifespan)
_NETS = [ipaddress.ip_network(n) for n in C.PRIVATE_NETS]


@app.middleware("http")
async def lan_only(request: Request, call_next):
    host = request.client.host if request.client else ""
    try:
        ip = ipaddress.ip_address(host)
        ok = any(ip in n for n in _NETS)
    except ValueError:
        ok = host in ("testclient",)
    if not ok:
        return JSONResponse({"detail": "local network only"}, status_code=403)
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    return resp


# ------------------------------------------------------------------ đăng nhập
class LoginIn(BaseModel):
    username: str
    password: str


@app.post("/api/login")
def api_login(body: LoginIn):
    tok = auth.login(body.username, body.password)
    if not tok:
        time.sleep(0.5)
        raise HTTPException(401, "wrong user name or password")
    r = JSONResponse({"ok": True})
    r.set_cookie(C.COOKIE, tok, httponly=True, samesite="lax", max_age=C.SESSION_HOURS * 3600)
    return r


@app.post("/api/register")
def api_register(body: LoginIn, request: Request):
    """Tự tạo tài khoản viewer rồi đăng nhập luôn (auth.register)."""
    try:
        tok = auth.register(body.username, body.password, request.client.host if request.client else "")
    except auth.RegisterError as e:
        time.sleep(0.3)
        raise HTTPException(e.status, str(e)) from None
    r = JSONResponse({"ok": True})
    r.set_cookie(C.COOKIE, tok, httponly=True, samesite="lax", max_age=C.SESSION_HOURS * 3600)
    return r


@app.post("/api/logout")
def api_logout(request: Request):
    tok = request.cookies.get(C.COOKIE)
    if tok:
        auth.logout(tok)
    r = JSONResponse({"ok": True})
    r.delete_cookie(C.COOKIE)
    return r


@app.get("/api/me")
def api_me(user=Depends(auth.current_user)):
    return user


@app.get("/api/limits")
def api_limits(user=Depends(auth.current_user)):
    return dict(video_gb=C.MAX_VIDEO_BYTES / 1024 ** 3, video_w=C.MAX_VIDEO_W, video_h=C.MAX_VIDEO_H,
                video_min=C.MAX_VIDEO_SECONDS // 60, image_mb=C.MAX_IMAGE_BYTES // 1024 ** 2, zip_files=C.MAX_ZIP_FILES)


# ------------------------------------------------------------------ lần bay
def _flight(fid: str, user: dict) -> dict:
    f = db.q("select * from flights where id=?", (fid,), one=True)
    if not f or not auth.can_access_flight(user, f):
        raise HTTPException(404, "flight not found")
    return f


def _rdir(fid: str) -> Path:
    return C.FLIGHTS / fid / "result"


@app.get("/api/flights")
def api_flights(user=Depends(auth.current_user)):
    if user["role"] == "admin":
        rows = db.q("select f.*, u.username as owner from flights f join users u on u.id=f.owner_id order by created desc")
    else:
        rows = db.q("select f.*, u.username as owner from flights f join users u on u.id=f.owner_id where owner_id=? "
                    "order by created desc", (user["id"],))
    for r in rows:
        r["summary"] = json.loads(r["summary"]) if r.get("summary") else None
        r["label"] = r.pop("progress", None) or ""
    return rows


def _check_flight_form(name: str, field: str, estimator: str) -> str:
    name = " ".join(name.split())[:80]
    if not name:
        raise HTTPException(400, "give the flight a name")
    if field not in ("1", "2", "3", "4", "5", "6", "new"):
        raise HTTPException(400, "field must be 1-6 or new")
    if estimator not in ("hsv", "otsu"):
        raise HTTPException(400, "estimator must be hsv or otsu")
    return name


@app.post("/api/flights")
async def api_upload(field: str = Form(...), flight_date: str = Form(""), estimator: str = Form("hsv"),
                     frame_mode: str = Form("fps"), fps: float = Form(1.0), shift: float = Form(0.5),
                     name: str = Form(""), files: list[UploadFile] = File(...), user=Depends(auth.current_user)):
    name = _check_flight_form(name, field, estimator)
    if frame_mode not in ("fps", "shift") or not (0.1 <= fps <= 5) or not (0.1 <= shift <= 0.9):
        raise HTTPException(400, "bad frame extraction settings")
    fid = secrets.token_hex(8)
    acc = await _receive(files, fid)
    src = "video" if acc.videos else "images"
    db.x("insert into flights (id, owner_id, field, flight_date, n_images, source, status, estimator, created, name) "
         "values (?,?,?,?,?,?,?,?,?,?)", (fid, user["id"], field, flight_date[:20] or _date_from(acc), len(acc.images), src,
                                          "queued", estimator, time.time(), name))
    note = f"{len(acc.images)} images" if acc.images else "1 video"
    if acc.rejected:
        note += f", {len(acc.rejected)} files rejected"
    imgs_json = {str(p.name): str(p) for p in acc.images}
    (C.FLIGHTS / fid / "images.json").write_text(json.dumps(imgs_json), encoding="utf-8")
    if acc.videos:
        jobs.submit(fid, "video", video=str(acc.videos[0]), frame_mode=frame_mode, fps=fps, shift=shift,
                    estimator=estimator, check_note=note)
    else:
        jobs.submit(fid, "images", images=[str(p) for p in acc.images],
                    sort_names={str(p): n for p, n in acc.sort_name.items()}, estimator=estimator, check_note=note)
    return {"id": fid, "accepted": len(acc.images) or 1, "rejected": acc.rejected}


async def _receive(files: list[UploadFile], fid: str):
    """Nhận các tệp tải lên vào thư mục lần bay (uploads.accept: kiểm đuôi, nội dung, ZIP, video); lỗi thì xoá sạch."""
    tmpd = C.UPLOAD_TMP / fid
    tmpd.mkdir(parents=True, exist_ok=True)
    received, total = [], 0
    try:
        for uf in files:
            tmp = tmpd / secrets.token_hex(8)
            with open(tmp, "wb") as out:
                while True:
                    b = await uf.read(1 << 20)
                    if not b:
                        break
                    total += len(b)
                    if total > C.MAX_UPLOAD_BYTES:
                        raise UploadError("upload too large")
                    out.write(b)
            received.append((uf.filename or "file", tmp))
        acc = accept(received, C.FLIGHTS / fid / "images")
    except UploadError as e:
        import shutil

        shutil.rmtree(C.FLIGHTS / fid, ignore_errors=True)
        shutil.rmtree(tmpd, ignore_errors=True)
        raise HTTPException(400, str(e)) from None
    finally:
        import shutil

        shutil.rmtree(tmpd, ignore_errors=True)
    if not acc.images and not acc.videos:
        import shutil

        shutil.rmtree(C.FLIGHTS / fid, ignore_errors=True)
        raise HTTPException(400, "no accepted image or video" + (": " + "; ".join(acc.rejected[:5]) if acc.rejected else ""))
    return acc


def _date_from(acc) -> str:
    from .pipeline import capture_time

    for n in acc.sort_name.values():
        t = capture_time(n)
        if t:
            return t[0].strftime("%Y-%m-%d")
    return ""


@app.get("/api/flights/{fid}")
def api_flight(fid: str, user=Depends(auth.current_user)):
    f = _flight(fid, user)
    f["summary"] = None
    sp = _rdir(fid) / "summary.json"
    if sp.exists():
        f["summary"] = json.loads(sp.read_text(encoding="utf-8"))
        f["summary"].pop("display_names", None)
    f["progress_steps"] = jobs.progress(fid)
    f["label"] = f.pop("progress", None) or ""
    return f


@app.get("/api/flights/{fid}/live")
def api_live(fid: str, user=Depends(auth.current_user)):
    """Mỗi bước: phiên bản hình (0: chưa có), các số chính, chú thích."""
    _flight(fid, user)
    return jobs.live_state(fid)


@app.get("/api/flights/{fid}/live/{step}.jpg")
def api_live_jpg(fid: str, step: str, user=Depends(auth.current_user)):
    """Hình mới nhất của một bước (preview.LiveFlight)."""
    _flight(fid, user)
    b = jobs.live_jpeg(fid, step)
    if not b:
        raise HTTPException(404, "no preview")
    return Response(b, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.delete("/api/flights/{fid}")
def api_delete(fid: str, user=Depends(auth.current_user)):
    f = _flight(fid, user)
    if f["status"] in ("queued", "running"):
        raise HTTPException(409, "flight is being processed")
    jobs.delete_flight(fid)
    return {"ok": True}


LAYERS = {"trees": "trees.json", "crowns": "crowns.json"}


@app.get("/api/flights/{fid}/layer/{name}")
def api_layer(fid: str, name: str, user=Depends(auth.current_user)):
    _flight(fid, user)
    d = _rdir(fid)
    if name == "meta":
        pl = json.loads((d / "placement.json").read_text(encoding="utf-8"))
        mv = int((d / "mosaic.jpg").stat().st_mtime) if (d / "mosaic.jpg").exists() else 0
        tm = d / "tiles" / "meta.json"
        tiles = dict(json.loads(tm.read_text(encoding="utf-8")), v=int(tm.stat().st_mtime)) if tm.exists() else None
        return dict(size_m=pl["size_m"], px_m=pl["px_m"], mosaic_px=pl["mosaic_px"], mosaic_v=mv, tiles=tiles)
    if name == "footprints":  # viền từng ảnh gốc trên mặt bằng (mét)
        pl = json.loads((d / "placement.json").read_text(encoding="utf-8"))
        W, H = pl["image_wh"]
        sp = d / "summary.json"
        disp = json.loads(sp.read_text(encoding="utf-8")).get("display_names", {}) if sp.exists() else {}
        out = []
        for n, ((a, b, c), (e, f, g)) in pl["M"].items():
            quad = [[round(a * x + b * y + c, 2), round(e * x + f * y + g, 2)] for x, y in ((0, 0), (W, 0), (W, H), (0, H))]
            out.append(dict(name=disp.get(n, n), quad=quad))
        return out
    if name not in LAYERS or not (d / LAYERS[name]).exists():
        raise HTTPException(404, "layer not found")
    return Response((d / LAYERS[name]).read_bytes(), media_type="application/json")


@app.get("/api/flights/{fid}/mosaic.jpg")
def api_mosaic(fid: str, user=Depends(auth.current_user)):
    _flight(fid, user)
    return FileResponse(_rdir(fid) / "mosaic.jpg", media_type="image/jpeg")


_BLANK_TILE: bytes | None = None


@app.get("/api/flights/{fid}/tiles/{z}/{x}/{y}.jpg")
def api_tile(fid: str, z: int, x: int, y: int, user=Depends(auth.current_user)):
    """Một ô 256 px của ảnh ghép nhiều tầng (mapping/tiles.py). Ô ngoài vùng được chụp trả về ô màu nền."""
    global _BLANK_TILE
    _flight(fid, user)
    p = _rdir(fid) / "tiles" / str(z) / str(x) / f"{y}.jpg"
    hdr = {"Cache-Control": "private, max-age=86400"}
    if p.exists():
        return FileResponse(p, media_type="image/jpeg", headers=hdr)
    if _BLANK_TILE is None:
        from .mapping.tiles import BG, TILE

        _BLANK_TILE = cv2.imencode(".jpg", np.full((TILE, TILE, 3), BG, np.uint8))[1].tobytes()
    return Response(_BLANK_TILE, media_type="image/jpeg", headers=hdr)


@app.get("/api/flights/{fid}/cover.png")
def api_cover(fid: str, user=Depends(auth.current_user)):
    _flight(fid, user)
    return FileResponse(_rdir(fid) / "cover.png", media_type="image/png")


def _image_path(fid: str, name: str) -> Path:
    mp = C.FLIGHTS / fid / "images.json"
    m = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    if name in m:
        return Path(m[name])
    p = C.FLIGHTS / fid / "frames" / name
    if p.exists() and p.parent == C.FLIGHTS / fid / "frames":
        return p
    raise HTTPException(404, "image not found")


@app.get("/api/flights/{fid}/trees/{tid}")
def api_tree(fid: str, tid: int, user=Depends(auth.current_user)):
    _flight(fid, user)
    d = _rdir(fid)
    trees = json.loads((d / "trees.json").read_text(encoding="utf-8"))
    if not (0 <= tid < len(trees)):
        raise HTTPException(404, "tree not found")
    t = trees[tid]
    obs = json.loads((d / "observations.json").read_text(encoding="utf-8"))
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    dn = s.get("display_names", {})
    return dict(tree=t, observations=[dict(obs_id=i, image=dn.get(obs[i]["img"], obs[i]["img"]), coverage=obs[i]["coverage"],
                                           cut=obs[i]["cut"]) for i in t["obs"]])


@app.get("/api/flights/{fid}/obs/{oid}.jpg")
def api_obs_image(fid: str, oid: int, user=Depends(auth.current_user)):
    """Ảnh gốc có tán được viền sáng (thu nhỏ để xem)."""
    _flight(fid, user)
    obs = json.loads((_rdir(fid) / "observations.json").read_text(encoding="utf-8"))
    if not (0 <= oid < len(obs)):
        raise HTTPException(404, "observation not found")
    o = obs[oid]
    img = cv2.imread(str(_image_path(fid, o["img"])))
    pts = np.round(np.array(o["poly"])).astype(np.int32)
    cv2.polylines(img, [pts], True, (0, 0, 0), 9, cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (0, 255, 255), 5, cv2.LINE_AA)
    s = 1280 / img.shape[1]
    img = cv2.resize(img, (1280, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(buf.tobytes(), media_type="image/jpeg")


@app.get("/api/flights/{fid}/export.{fmt}")
def api_export(fid: str, fmt: str, user=Depends(auth.current_user)):
    f = _flight(fid, user)
    d = _rdir(fid)
    base = f"coffeeseg_field{f['field']}_{f['flight_date'] or fid}"
    if fmt == "png":
        data, mt = EX.png(d), "image/png"
    elif fmt == "csv":
        data, mt = EX.csv_trees(d), "text/csv"
    elif fmt == "geojson":
        data, mt = EX.geojson(d), "application/geo+json"
    else:
        raise HTTPException(404, "format not found")
    return Response(data, media_type=mt, headers={"Content-Disposition": f'attachment; filename="{base}.{fmt}"'})


# ------------------------------------------------------------------ stream (chế độ Stream của trang Stream and upload)
@app.get("/api/stream/sources")
def api_stream_sources(user=Depends(auth.current_user)):
    return realtime.sources()


@app.post("/api/stream/start")
async def api_stream_start(field: str = Form(...), estimator: str = Form("hsv"), speed: float = Form(1.0),
                           name: str = Form(""), dataset: str = Form(""), files: list[UploadFile] | None = File(None),
                           user=Depends(auth.current_user)):
    """Bắt đầu một luồng mô phỏng: ảnh/video tải lên (hoặc bộ ảnh của bộ dữ liệu) phát lại đúng nhịp như đang bay."""
    name = _check_flight_form(name, field, estimator)
    if realtime._S.get("running"):
        raise HTTPException(409, "a stream is already running")
    if dataset:
        return realtime.start(realtime.dataset_spec(dataset), user, field, estimator, speed, name)
    if not files:
        raise HTTPException(400, "choose images, a ZIP or a video, or a dataset source")
    fid = secrets.token_hex(8)
    acc = await _receive(files, fid)
    if acc.videos:
        spec = dict(kind="video", path=str(acc.videos[0]))
    else:
        spec = dict(kind="images", paths=[str(p) for p in acc.images],
                    names={str(p): n for p, n in acc.sort_name.items()})
    try:
        r = realtime.start(spec, user, field, estimator, speed, name, fid=fid, n_images=len(acc.images),
                           flight_date=_date_from(acc))
    except HTTPException:
        import shutil

        shutil.rmtree(C.FLIGHTS / fid, ignore_errors=True)
        raise
    return {**r, "accepted": len(acc.images) or 1, "rejected": acc.rejected}


@app.post("/api/stream/stop")
def api_stream_stop(user=Depends(auth.current_user)):
    return realtime.stop(user)


@app.get("/api/stream/state")
def api_stream_state(since: int = 0, version: int = -1, user=Depends(auth.current_user)):
    return realtime.state(user, since, version)


@app.get("/api/stream/frame.jpg")
def api_stream_frame(user=Depends(auth.current_user)):
    b = realtime.frame_jpeg(user)
    if b is None:
        raise HTTPException(404, "no frame yet")
    return Response(b, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/stream/thumb/{k}.jpg")
def api_stream_thumb(k: int, user=Depends(auth.current_user)):
    p = realtime.thumb_path(user, k)
    if p is None or not p.exists():
        raise HTTPException(404, "no thumbnail")
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


# ------------------------------------------------------------------ hệ thống (quản trị)
@app.get("/api/system")
def api_system(user=Depends(auth.require_admin)):
    img = db.recent_timings("image", 200)
    bench = db.recent_timings("bench", 200)
    fl = db.q("select f.id, f.field, f.flight_date, f.n_images, f.model, t.data from timings t join flights f on f.id=t.flight_id "
              "where t.kind='flight' order by t.id desc limit 20")
    keys = ["read_ms", "preprocess_ms", "model_ms", "nms_ms", "mask_post_ms", "flower_ms"]
    rt = realtime.last_stats()
    cat = catalogue()
    return dict(latency_batch=metrics.stats(img, keys), latency_bench=metrics.stats(bench, keys + ["sift_ms", "match_ms"]),
                bench_info=(bench[0].get("info") if bench else None),
                flights=[{**json.loads(r["data"]), "id": r["id"], "field": r["field"], "date": r["flight_date"],
                          "n_images": r["n_images"], "model": r["model"]} for r in fl],
                realtime=rt, resources=list(metrics.HIST)[-300:], model_kind=jobs.current_kind(),
                loaded=jobs.loaded_models(),
                catalogue=[{k: m.get(k) for k in ("kind", "label", "fold", "params", "gflops", "map_pt", "map_onnx", "map75_pt",
                                                  "map75_onnx", "score_threshold", "onnx_sha256", "train_date", "train_commit",
                                                  "exported", "usable")} for m in cat.get("models", [])],
                margin_map=cat.get("margin_map"))


class KindIn(BaseModel):
    kind: str


@app.post("/api/system/model")
def api_set_model(body: KindIn, user=Depends(auth.require_admin)):
    try:
        jobs.set_kind(body.kind)
    except ValueError:
        raise HTTPException(400, "kind must be final, yolo26n or base") from None
    return {"model_kind": jobs.current_kind()}


class BenchIn(BaseModel):
    kind: str = "final"
    fold: int = 6
    runs: int = 200


_bench_state = {"running": False}


@app.post("/api/system/benchmark")
def api_bench(body: BenchIn, user=Depends(auth.require_admin)):
    if _bench_state["running"]:
        raise HTTPException(409, "benchmark already running")
    if body.kind not in ("final", "yolo26n", "base") or body.fold not in range(1, 7) or not (10 <= body.runs <= 500):
        raise HTTPException(400, "bad benchmark settings")

    def run():
        from . import bench

        _bench_state["running"] = True
        try:
            bench.run(body.kind, body.fold, body.runs)
        finally:
            _bench_state["running"] = False

    threading.Thread(target=run, daemon=True).start()
    return {"started": True}


@app.get("/api/system/benchmark")
def api_bench_state(user=Depends(auth.require_admin)):
    return dict(_bench_state)


# ------------------------------------------------------------------ trang
app.mount("/static", StaticFiles(directory=C.STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(C.STATIC / "index.html", headers={"Cache-Control": "no-store"})


def _addresses() -> list[str]:
    """Địa chỉ để mở web: chính máy, và các IP mạng LAN của máy khi server mở cho cả mạng."""
    import socket

    out = [f"http://127.0.0.1:{C.PORT}"]
    if C.HOST in ("0.0.0.0", "::"):
        try:
            ips = socket.gethostbyname_ex(socket.gethostname())[2]
        except OSError:
            ips = []
        for ip in ips:
            try:
                a = ipaddress.ip_address(ip)
            except ValueError:
                continue
            if any(a in n for n in _NETS) and not a.is_loopback:
                out.append(f"http://{ip}:{C.PORT}")
    return out


def _startup():
    db.init()
    metrics.start()
    jobs.start()

    def preload():
        from . import segproc

        if segproc.use_child():   # Jetson: mỗi lần bay chạy trong tiến trình con, web không giữ mô hình
            print("[CoffeeSeg] model not preloaded: each flight runs in separate processes, "
                  "so the web process keeps neither the model nor the map-building memory", flush=True)
            return
        try:
            m = jobs.get_model(jobs.current_kind(), 6)
            print(f"[CoffeeSeg] model loaded: {m.label} ({m.path.name}), provider {m.provider}, score threshold {m.conf}",
                  flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[CoffeeSeg] model not loaded: {e}", flush=True)

    preload()
    print("[CoffeeSeg] ready, open: " + "  ".join(_addresses()) + "   (Ctrl+C to stop)", flush=True)


def main():
    uvicorn.run(app, host=C.HOST, port=C.PORT, log_level="warning")


if __name__ == "__main__":
    main()
