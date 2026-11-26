"""Video và nguồn luồng (Chương V).

- Tách khung: theo nhịp (mặc định 1 khung/giây), hoặc lấy khung mới khi khung đã dịch đi ít nhất một
  phần đặt trước của khung so với khung giữ trước đó (đo dịch bằng tương quan pha trên khung thu nhỏ).
- Nguồn luồng chung cho thư mục ảnh và file video (trang thời gian thực): cùng một giao diện `frames()`.
- Dựng video demo từ chuỗi ảnh của một lần bay (dự án chưa có video thật của mùa hoa).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from . import config as C


def normalize_frame(fr: np.ndarray) -> np.ndarray:
    """Đưa khung về cạnh dài C.VIDEO_LONG_SIDE px, giữ tỉ lệ và hướng ngang/dọc."""
    h, w = fr.shape[:2]
    s = C.VIDEO_LONG_SIDE / max(h, w)
    if abs(s - 1.0) < 1e-3:
        return fr
    return cv2.resize(fr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def _shift_frac(a: np.ndarray, b: np.ndarray) -> float:
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow(ga.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(ga, gb, win)
    h, w = ga.shape
    return float(max(abs(dx) / w, abs(dy) / h))


def iter_video(path: Path, mode: str = "fps", fps: float = 1.0, shift: float = 0.5) -> Iterator[tuple[int, float, np.ndarray]]:
    """(chỉ số khung, giây, khung BGR) của các khung giữ lại, đã đưa về cạnh dài C.VIDEO_LONG_SIDE px."""
    cap = cv2.VideoCapture(str(path))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(vfps / max(fps, 1e-3))))
    last_small = None
    i = 0
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            t = i / vfps
            if mode == "fps":
                if i % step == 0:
                    yield i, t, normalize_frame(fr)
            else:
                small = cv2.resize(fr, (320, int(320 * fr.shape[0] / fr.shape[1])), interpolation=cv2.INTER_AREA)
                if last_small is None or _shift_frac(last_small, small) >= shift:
                    last_small = small
                    yield i, t, normalize_frame(fr)
            i += 1
    finally:
        cap.release()


def extract_frames(path: Path, dest: Path, mode: str = "fps", fps: float = 1.0, shift: float = 0.5,
                   progress=None, on_frame=None) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    for k, (i, t, fr) in enumerate(iter_video(path, mode, fps, shift)):
        p = dest / f"frame_{k:05d}.jpg"
        cv2.imwrite(str(p), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out.append(p)
        if on_frame:
            on_frame(k + 1, fr, p)
        if progress and n:
            progress(min(1.0, (i + 1) / n), f"{k + 1} frames")
    return out


class Source:
    """Nguồn luồng: thư mục ảnh đọc như camera, hoặc file video. `frames()` trả (tên, khung)."""

    def __init__(self, kind: str, path: Path, fps: float = 1.0, mode: str = "fps", pace: float = 0.0):
        self.kind, self.path, self.fps, self.mode, self.pace = kind, Path(path), fps, mode, pace

    def count(self) -> int:
        if self.kind == "folder":
            return len(self._images())
        cap = cv2.VideoCapture(str(self.path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        vf = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
        return int(n / max(1, round(vf / self.fps))) if self.mode == "fps" else 0

    def _images(self) -> list[Path]:
        from .pipeline import order_images

        ps = [p for p in self.path.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        return order_images(ps)

    def frames(self) -> Iterator[tuple[str, np.ndarray]]:
        if self.kind == "folder":
            for p in self._images():
                t = time.time()
                fr = cv2.imread(str(p))
                if fr is not None:
                    yield p.name, fr
                if self.pace:
                    time.sleep(max(0.0, self.pace - (time.time() - t)))
        else:
            for i, t, fr in iter_video(self.path, self.mode, self.fps):
                yield f"frame_{i:06d}", fr


def make_demo_video(images: list[Path], out: Path, fps: float = 1.0) -> Path:
    """Video dựng từ ảnh của một lần bay, 1 khung/giây: chỉ thử đường đi của pipeline, độ chồng lấp vẫn là
    của ảnh chụp."""
    first = cv2.imread(str(images[0]))
    h, w = first.shape[:2]
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for p in images:
        fr = cv2.imread(str(p))
        if fr is not None and fr.shape[:2] == (h, w):
            vw.write(fr)
    vw.release()
    return out
