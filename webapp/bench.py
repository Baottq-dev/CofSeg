"""Đo tốc độ trên một ảnh thật (trang Hệ thống): 20 lượt khởi động rồi N lượt; mỗi lượt đo đọc ảnh, tiền
xử lý, mô hình, NMS, hậu xử lý mặt nạ, độ phủ hoa, trích SIFT; ghép đo trên một cặp ảnh liền nhau."""

from __future__ import annotations

import glob
import time
from pathlib import Path

import cv2

from . import config as C
from . import db
from . import flower as FL
from .jobs import GPU_LOCK, get_model
from .mapping import features as F
from .mapping import pairs as P

WARMUP = 20


def _images() -> list[Path]:
    ps = sorted(glob.glob(str(C.REPO / "data/export/field/f4/images/test/*.jpg")))
    return [Path(p) for p in ps[:2]]


def run(kind: str, fold: int, runs: int) -> None:
    a, b = _images()
    est = FL.HSVEstimator()
    with GPU_LOCK:
        m = get_model(kind, fold, allow_unchecked=True)  # chỉ đo tốc độ, không dựng bản đồ
        img = cv2.imread(str(a))
        for _ in range(WARMUP):
            m.predict(img)
        info = dict(model=m.label, provider=m.provider, image="2560x1440 field 4", runs=runs, file=m.path.name)
        for i in range(runs):
            t0 = time.perf_counter()
            img = cv2.imread(str(a))
            t_read = (time.perf_counter() - t0) * 1000
            crowns = m.predict(img)
            t1 = time.perf_counter()
            for c in crowns:
                est.counts(img, c.poly)
            t_fl = (time.perf_counter() - t1) * 1000
            row = dict(read_ms=t_read, flower_ms=t_fl, n_crowns=len(crowns), **m.timings)
            if i < 10:  # SIFT và ghép chậm hơn nhiều, chỉ đo 10 lượt
                t2 = time.perf_counter()
                fa = F.extract(a)
                t3 = time.perf_counter()
                fb = F.extract(b)
                t4 = time.perf_counter()
                P.verify(fa, fb)
                t5 = time.perf_counter()
                row.update(sift_ms=(t3 - t2) * 1000, match_ms=(t5 - t4) * 1000)
            row["info"] = info
            db.add_timing("bench", row)
