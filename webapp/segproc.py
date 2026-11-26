"""Xử lý một lần bay trong tiến trình con, để trả RAM cho SIFT trên máy GPU dùng chung RAM với CPU (Jetson).

Mỗi lần bay dùng hai tiến trình con nối tiếp, mỗi tiến trình xong việc thì thoát và hệ điều hành thu lại hết RAM của nó:
1. phân đoạn: nạp mô hình, phân đoạn, gửi về từng ảnh cho khung Processing;
2. phần còn lại của pipeline.run_flight (SIFT, ghép, gộp cây, các lớp, ô bản đồ) trên kết quả phân đoạn vừa nhận.
Tiến trình web chỉ điều phối, nên không giữ mô hình (khoảng 1,9 GB RAM dùng chung sau phân đoạn: mô hình ONNX, ngữ cảnh
CUDA của ONNX Runtime và của torch, vùng nhớ đệm; xoá mô hình chỉ trả 0,3 GB) và không giữ RAM của bước ghép (RSS lên
4,4 GB ở ruộng 5 và không trả lại). Mỗi lần bay bắt đầu với RAM như lúc mới bật web, và bản đồ không phụ thuộc lần bay
trước (bước bỏ phiếu dùng FLANN có phần ngẫu nhiên theo trạng thái tiến trình). Số đo 23/11 trên Jetson:
docs/10_web_trien_khai/tang_toc_ghep_ban_do_2026-11-22/thu_nghiem/ket_qua.md, mục 10–11.

Tiến trình con chạy bằng `python -m webapp.segproc`, không qua multiprocessing: cách "spawn" nạp lại mô-đun chính của
tiến trình cha (trên Jetson là script chạy máy chủ có đo tài nguyên, sẽ chạy lại cả máy chủ). Cha gửi việc qua stdin; con
gửi tin về qua stdout gốc (pickle), còn mọi chữ in ra khác của con (Ultralytics, ONNX Runtime) chuyển sang stderr.
"""

from __future__ import annotations

import importlib
import os
import pickle
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable

from . import config as C

FACTORY = "webapp.model:CrownModel"


def use_child() -> bool:
    """config.SEGMENT_PROCESS: "child", "inline", hoặc "auto" (tiến trình con khi GPU dùng chung RAM với CPU: Jetson)."""
    mode = C.SEGMENT_PROCESS
    if mode in ("child", "inline"):
        return mode == "child"
    return Path("/etc/nv_tegra_release").exists()


def _watch_stop(proc: subprocess.Popen, stop: threading.Event) -> None:
    """Phiên stream: khi người dùng bấm dừng, báo tiến trình con qua stdin (con vẫn dựng lần bay từ phần đã bay)."""
    while proc.poll() is None:
        if stop.wait(0.5):
            try:
                pickle.dump(("stop",), proc.stdin, protocol=pickle.HIGHEST_PROTOCOL)
                proc.stdin.flush()
            except OSError:
                pass
            break
    try:
        proc.stdin.close()
    except OSError:
        pass


def _run_child(job: dict, say: Callable[..., None], live: Callable[..., None] | None, on_model=None,
               stop: threading.Event | None = None):
    """Chạy một việc trong `python -m webapp.segproc`, chuyển tiến độ và hình từng bước về; trả kết quả của việc.
    stop: phiên stream, stdin để ngỏ cho tới khi dừng."""
    import cv2

    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(C.REPO), os.environ.get("PYTHONPATH", "")]))
    proc = subprocess.Popen([sys.executable, "-m", "webapp.segproc"], cwd=str(C.REPO), env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        pickle.dump(dict(job, live=live is not None), proc.stdin, protocol=pickle.HIGHEST_PROTOCOL)
        if stop is None:
            proc.stdin.close()
        else:
            proc.stdin.flush()
            threading.Thread(target=_watch_stop, args=(proc, stop), daemon=True, name="stream-stop").start()
        while True:
            try:
                msg = pickle.load(proc.stdout)
            except (EOFError, pickle.UnpicklingError, OSError):
                code = proc.wait()
                raise RuntimeError(f"{job['task']} process ended unexpectedly (exit code {code})") from None
            kind = msg[0]
            if kind == "say":
                say(*msg[1:])
            elif kind == "image":
                k = msg[1]
                img = cv2.imread(k["path"])     # ảnh đọc lại ở đây: gửi ảnh gốc qua ống thì nặng hơn đọc
                if live and img is not None:
                    live("image", img=img, **k)
            elif kind == "live":
                if live:
                    live(msg[1], **msg[2])
            elif kind == "model":
                if on_model:
                    on_model(*msg[1:])
            elif kind == "done":
                return msg[1]
            elif kind == "error":
                raise RuntimeError(msg[1])
    finally:
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class ChildSegmenter:
    """Đứng thay CrownModel ở pipeline.run_flight: chỉ có nhãn mô hình, phân đoạn chạy trong tiến trình con."""

    def __init__(self, kind: str, fold: int, factory: str = FACTORY):
        from .model import model_label

        self.kind, self.fold, self.factory = kind, fold, factory
        self.label = model_label(kind, fold)
        self.provider = None
        self.load_s = None

    def segment_flight(self, paths: list[Path], estimator_name: str, say: Callable[..., None], per_image: list[dict],
                       live: Callable[..., None] | None = None) -> dict:
        def got_model(provider, load_s):
            self.provider, self.load_s = provider, load_s

        obs, timings = _run_child(dict(task="segmentation", factory=self.factory, kind=self.kind, fold=self.fold,
                                       estimator=estimator_name, paths=[str(p) for p in paths]), say, live, got_model)
        per_image.extend(timings)
        return obs


class Precomputed:
    """Đứng thay mô hình ở pipeline.run_flight khi đã có kết quả phân đoạn (tiến trình con 2)."""

    def __init__(self, obs: dict, per_image: list[dict], label: str, load_s, segment_s):
        self.obs, self.per_image, self.label, self.load_s, self.segment_s = obs, per_image, label, load_s, segment_s

    def segment_flight(self, paths, estimator_name, say, per_image, live=None) -> dict:
        per_image.extend(self.per_image)
        return self.obs


def run_flight_in_children(paths: list[Path], out: Path, kind: str, fold: int, estimator_name: str = "hsv",
                           say: Callable[..., None] | None = None, display_names: dict[Path, str] | None = None,
                           live: Callable[..., None] | None = None, factory: str = FACTORY) -> dict:
    """Như pipeline.run_flight, nhưng phân đoạn ở tiến trình con 1 và phần còn lại ở tiến trình con 2."""
    say = say or (lambda *a: None)
    seg = ChildSegmenter(kind, fold, factory)
    per_image: list[dict] = []
    t = time.time()
    obs = seg.segment_flight(paths, estimator_name, say, per_image, live)
    job = dict(task="mapping", paths=[str(p) for p in paths], out=str(out), estimator=estimator_name,
               display_names={str(p): n for p, n in (display_names or {}).items()}, obs=obs, per_image=per_image,
               label=seg.label, load_s=seg.load_s, segment_s=round(time.time() - t, 1))
    return _run_child(job, say, live)


def run_stream_in_child(job: dict, emit: Callable[..., None], stop: threading.Event,
                        factory: str = FACTORY) -> dict:
    """Phiên stream (stream.Session) trong một tiến trình con: nạp mô hình, đọc nguồn, xử lý từng khung khoá, lượt cuối.
    job: source (stream.make_source), out (thư mục lần bay), kind, fold, estimator, display_names, mapper_kw.
    emit(kind, **data) nhận trạng thái trực tiếp như khi chạy trong tiến trình web; stop.set() để dừng luồng."""
    return _run_child(dict(job, task="stream", factory=job.get("factory", factory)), lambda *a: None,
                      lambda kind, **k: emit(kind, **k), stop=stop)


def _stream_child(job: dict, send) -> None:
    from . import stream as ST

    stop = threading.Event()

    def listen():                         # tin dừng từ cha; stdin đóng (cha dừng hoặc chết) cũng là dừng
        try:
            while True:
                m = pickle.load(sys.stdin.buffer)
                if m and m[0] == "stop":
                    stop.set()
        except Exception:  # noqa: BLE001
            stop.set()

    threading.Thread(target=listen, daemon=True, name="stream-listen").start()
    mod, name = job["factory"].split(":")
    t0 = time.time()
    model = getattr(importlib.import_module(mod), name)(job["kind"], job["fold"])
    model.warmup()
    send("model", model.provider, round(time.time() - t0, 2))
    sess = ST.Session(ST.make_source(job["source"]), Path(job["out"]), ST.model_segmenter(model, job["estimator"]),
                      model.label, emit=lambda kind, **k: send("live", kind, k), should_stop=stop.is_set,
                      display_names=job.get("display_names"), mapper_kw=job.get("mapper_kw"))
    r = sess.run()
    send("done", dict(summary=r["summary"], n=r["n"]))


def _child_main() -> None:
    out = os.fdopen(os.dup(1), "wb")     # ống tin về cha
    os.dup2(2, 1)                        # chữ in ra khác (kể cả từ thư viện C) đi sang stderr
    sys.stdout = sys.stderr
    lock = threading.Lock()              # phiên stream gửi tin từ hai luồng (đọc nguồn, xử lý khung khoá)

    def send(*msg):
        with lock:
            pickle.dump(msg, out, protocol=pickle.HIGHEST_PROTOCOL)
            out.flush()

    say = lambda step, fr, note="": send("say", step, fr, note)  # noqa: E731
    stream_task, code = False, 0
    try:
        job = pickle.load(sys.stdin.buffer)
        paths = [Path(p) for p in job.get("paths", [])]
        if job["task"] == "stream":
            stream_task = True
            _stream_child(job, send)
        elif job["task"] == "segmentation":
            from . import flower as FL
            from .pipeline import segment_and_flower

            mod, name = job["factory"].split(":")
            t0 = time.time()
            model = getattr(importlib.import_module(mod), name)(job["kind"], job["fold"])
            model.warmup()
            send("model", model.provider, round(time.time() - t0, 2))
            timings: list[dict] = []

            def live(kind, **k):
                if kind == "image":
                    k.pop("img", None)
                    k["path"] = str(k["path"])
                    send("image", k)

            obs = segment_and_flower(model, FL.get(job["estimator"]), paths, say, timings, live if job["live"] else None)
            send("done", (obs, timings))
        else:
            from .pipeline import run_flight

            pre = Precomputed(job["obs"], job["per_image"], job["label"], job["load_s"], job["segment_s"])
            r = run_flight(paths, Path(job["out"]), pre, job["estimator"], say=say,
                           display_names={Path(k): v for k, v in job["display_names"].items()},
                           live=(lambda kind, **k: send("live", kind, k)) if job["live"] else None)
            send("done", r)
    except BaseException as e:  # noqa: BLE001
        code = 1
        traceback.print_exc()
        try:
            send("error", str(e) or type(e).__name__)
        except Exception:  # noqa: BLE001
            pass
    finally:
        out.close()
    if stream_task:
        # luồng nghe lệnh dừng còn chờ đọc stdin: thoát thẳng, không qua bước dọn của Python (Linux báo "Fatal Python error:
        # _enter_buffered_busy" khi một luồng nền đang giữ khoá của stdin lúc thoát; Jetson 23/11)
        sys.stderr.flush()
        os._exit(code)


if __name__ == "__main__":
    _child_main()
