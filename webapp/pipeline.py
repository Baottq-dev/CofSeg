"""Xử lý một lần bay (Chương V, Data Flow and Processing): ảnh theo giờ chụp -> phân đoạn tán ->
độ phủ hoa từng tán -> SIFT -> ghép mặt bằng -> gộp cây -> các lớp bản đồ.

Gọi từ hàng đợi việc của server và từ `python -m webapp.manage build-flights` (dựng sẵn các lần bay
của bộ dữ liệu), nên cả hai đi đúng một đường.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import config as C
from . import flower as FL
from .mapping import features as F
from .mapping.build import build
from .mapping.incremental import IncrementalMapper, map_mode

DJI = re.compile(r"DJI_(\d{14})_(\d{4})")
STEPS = ["check", "frames", "segment", "features", "match", "place", "merge", "layers"]
CACHE = C.STORAGE / "cache" / "sift"   # mặc định webapp/storage/cache/sift; theo COFSEG_STORAGE (cả tiến trình con)


def capture_time(name: str):
    m = DJI.search(name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d%H%M%S"), int(m.group(2))
    except ValueError:
        return None


def order_images(paths: list[Path], names: dict[Path, str] | None = None) -> list[Path]:
    """Sắp theo giờ chụp DJI trong tên file gốc; ảnh không có giờ chụp giữ thứ tự tải lên, xếp sau."""
    names = names or {p: p.name for p in paths}
    timed = [(capture_time(names[p]), i, p) for i, p in enumerate(paths)]
    with_t = sorted([x for x in timed if x[0] is not None], key=lambda x: (x[0], x[1]))
    without = [x for x in timed if x[0] is None]
    return [p for _, _, p in with_t + without]


def flower_rows(img, crowns, estimator) -> list[dict]:
    """Lượt tán của một ảnh: đa giác rút gọn (sai lệch 1 px), số điểm ảnh tán và hoa. Upload và stream dùng chung."""
    rows = []
    for c in crowns:
        poly = cv2.approxPolyDP(c.poly.reshape(-1, 1, 2), 1.0, True).reshape(-1, 2)
        if len(poly) < 3:
            poly = c.poly
        fpx, tpx = estimator.counts(img, poly)
        if tpx > 0:
            rows.append(dict(poly=poly, crown_px=tpx, flower_px=fpx, score=c.score))
    return rows


def segment_and_flower(model, estimator, paths: list[Path], say, timings: list[dict], live=None) -> dict:
    obs = {}
    n = len(paths)
    for i, p in enumerate(paths):
        t0 = time.perf_counter()
        img = cv2.imread(str(p))
        t_read = (time.perf_counter() - t0) * 1000
        crowns = model.predict(img)
        mt = dict(model.timings)
        t1 = time.perf_counter()
        rows = flower_rows(img, crowns, estimator)
        t_fl = (time.perf_counter() - t1) * 1000
        obs[p.name] = rows
        timings.append(dict(read_ms=t_read, preprocess_ms=mt.get("preprocess_ms", 0), model_ms=mt.get("model_ms", 0),
                            nms_ms=mt.get("nms_ms", 0), mask_post_ms=mt.get("mask_post_ms", 0), flower_ms=t_fl))
        say("segment", (i + 1) / n, f"{i + 1}/{n}")
        if live:
            live("image", i=i + 1, n=n, name=p.name, img=img, rows=rows, ms=(time.perf_counter() - t0) * 1000, path=p)
    return obs


def _free_gpu_cache() -> None:
    """Trả bộ nhớ torch còn giữ sau phân đoạn (mặt nạ ở độ phân giải ảnh). Trên Jetson RAM dùng chung với GPU, nên phần
    này chiếm chỗ của bước SIFT (22/11: tiến trình còn 3,5 GB lúc vào SIFT sau 851 ảnh)."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def run_flight(paths: list[Path], out: Path, model, estimator_name: str = "hsv",
               say: Callable[..., None] | None = None, display_names: dict[Path, str] | None = None,
               live: Callable[..., None] | None = None) -> dict:
    """live(kind, **data): trạng thái để trang Tải lên hiện từng bước (ảnh đang phân đoạn, cặp ảnh, vị trí ảnh, số cây).
    paths: ảnh đã kiểm (hoặc khung đã tách từ video), theo đúng thứ tự xử lý.
    model: CrownModel, hoặc đối tượng có segment_flight: segproc.ChildSegmenter (phân đoạn trong tiến trình con),
    segproc.Precomputed (đã có kết quả phân đoạn, có segment_s)."""
    say = say or (lambda *a: None)
    T = {}
    per_image: list[dict] = []
    t = time.time()
    in_child = getattr(model, "segment_flight", None)
    if in_child:
        obs = in_child(paths, estimator_name, say, per_image, live)
        T["model_load_s"] = model.load_s
    else:
        obs = segment_and_flower(model, FL.get(estimator_name), paths, say, per_image, live)
    T["segment_flower_s"] = getattr(model, "segment_s", None) or round(time.time() - t, 1)
    if not in_child:
        _free_gpu_cache()
    F.release_memory()

    t = time.time()
    W, H = cv2.imread(str(paths[0])).shape[1::-1]
    names = [p.name for p in paths]
    say("features", 0.0)
    on_feat = (lambda i, f: live("features", i=i, path=paths[i], K=f["K"], n=len(paths))) if live else None
    prog = lambda d, n: say("features", d / n, f"{d}/{n}")  # noqa: E731
    # Cách hiện tại giữ đặc trưng mọi ảnh và chỉ mục bỏ phiếu của cả lần bay trong RAM (khoảng 28 MB mỗi ảnh); lần bay
    # không vừa RAM thì dựng dần theo vị trí (mapping/incremental.py), RAM không tăng theo số ảnh.
    mode = map_mode(len(paths), C.MAP_MODE)
    feats, placer = None, None
    if mode == "incremental":
        mapper = IncrementalMapper(W, H, CACHE)
        for p in paths:
            mapper.add(p)
        mapper.on_feat = on_feat
        mapper.extract(progress=prog)
        placer = mapper.place
    else:
        workers = F.sift_workers()
        T["sift_workers"] = workers                              # ghi lại để đo RAM trả cho SIFT (segproc.py)
        T["ram_free_gb_at_sift"] = F.ram_free_gb()
        feats = F.extract_many(paths, CACHE, workers=workers, progress=prog, on_feat=on_feat)
    T["sift_s"] = round(time.time() - t, 1)

    r = build(names, {p.name: p for p in paths}, feats, obs, out, W=W, H=H, model_name=model.label,
              progress=lambda step, f: say(step, f), live=live, placer=placer)
    s = r["summary"]
    s["timings"].update(T)
    s["estimator"] = estimator_name
    s["display_names"] = {p.name: (display_names or {}).get(p, p.name) for p in paths}
    tj = out / "trees.json"
    trees = json.loads(tj.read_text(encoding="utf-8"))
    for t in trees:  # tên hiển thị (dấu giờ DJI), không phải tên lưu ngẫu nhiên
        t["image_labels"] = [s["display_names"].get(n, n) for n in t["images"]]
    tj.write_text(json.dumps(trees, ensure_ascii=False), encoding="utf-8")
    s["per_image_ms"] = {k: round(float(np.median([x[k] for x in per_image])), 1) for k in per_image[0]} if per_image else {}
    (out / "summary.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    return dict(summary=s, per_image=per_image)
