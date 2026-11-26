"""Điểm đặc trưng SIFT (OpenCV) ở độ phân giải ảnh tải lên, có lưu đệm.

Chương V: "SIFT features are extracted from each image at its uploaded resolution".
Mỗi ảnh lưu một file .npz (toạ độ điểm float32 N x 2, descriptor uint8 N x 128) đặt tên theo
mã băm nội dung ảnh, nên ảnh giống nhau ở hai lần tải lên chỉ trích một lần.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

# Chọn 15/11 bằng chẩn đoán trên cặp COLMAP đã nối (cặp thật) và cặp không chồng nhau (cặp sai)
# (docs/10_web_trien_khai/ket_qua/log/b2_chan_doan_ghep*.log, b5_chan_doan_ruong5.log):
#   mặc định OpenCV (ngưỡng tương phản 0,04, 15 000 điểm): 17% cặp thật của ruộng 4;
#   ngưỡng 0,005, 40 000 điểm: 75% ở ruộng 4 nhưng chỉ 68% ở ruộng 5;
#   ngưỡng 0,005, mọi điểm rồi bỏ tầng ảnh phóng to (octave -1) và giữ 20 000 điểm phản hồi mạnh nhất:
#   96% cặp thật ở ruộng 5, 0/60 cặp sai ở ruộng 4. Tầng phóng to sinh rất nhiều điểm cỡ vài pixel trên
#   lá, chiếm hết chỗ của các điểm cỡ lớn hơn vốn nối ảnh tốt hơn. Điểm vẫn trích trên ảnh ở độ phân giải
#   tải lên (Chương V), chỉ không dùng tầng phóng to gấp đôi của OpenCV.
N_FEATURES = 20000
CONTRAST = 0.005
TAG = "noup_c0005_n20000"


def file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def extract(path: Path) -> dict:
    """Dò mọi điểm, giữ N_FEATURES điểm phản hồi mạnh nhất ngoài tầng phóng to, rồi chỉ tính mô tả cho các điểm đó.

    Trước 23/11 web gọi detectAndCompute: tính mô tả cho mọi điểm dò được (khoảng 76 000 trên ảnh 2560 x 1440) rồi bỏ
    3/4. Danh sách đưa compute() có thêm một điểm của tầng phóng to để OpenCV dựng đúng kim tự tháp có tầng phóng to như
    detectAndCompute (nếu không, kim tự tháp dựng từ tầng 0 và mô tả lệch trung bình 1,4/255); mô tả của điểm đó bị bỏ.
    Kết quả giống hệt từng bit cách cũ (21/21 ảnh trên laptop, 4/4 trên Jetson), nhanh hơn 1,4–1,55 lần một luồng
    (docs/10_web_trien_khai/tang_toc_ghep_ban_do_2026-11-22/thu_nghiem/ket_qua.md), nên bộ nhớ đệm cũ (TAG) vẫn dùng được.
    """
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"không đọc được ảnh {path}")
    empty = dict(K=np.zeros((0, 2), np.float32), D=np.zeros((0, 128), np.uint8), R=np.zeros(0, np.float32),
                 shape=img.shape[:2])
    sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=CONTRAST)
    kps = sift.detect(img, None)
    if not kps:
        return empty
    octv = np.array([((k.octave & 255) ^ 128) - 128 for k in kps])  # octave có dấu; -1 là tầng phóng to
    R = np.array([k.response for k in kps], np.float32)
    idx = np.flatnonzero(octv >= 0)
    idx = idx[np.argsort(-R[idx])[:N_FEATURES]]
    if len(idx) == 0:
        return empty
    up = np.flatnonzero(octv < 0)
    sel = [kps[i] for i in idx] + ([kps[int(up[0])]] if len(up) else [])
    kps2, desc = sift.compute(img, sel)
    if desc is None or len(kps2) != len(sel):
        raise RuntimeError("SIFT compute() đổi danh sách điểm")
    n = len(idx)
    K = np.array([k.pt for k in kps2[:n]], np.float32).reshape(-1, 2)
    D = np.clip(np.round(desc[:n]), 0, 255).astype(np.uint8)
    return dict(K=K, D=D, R=R[idx], shape=img.shape[:2])


def extract_light(img_bgr: np.ndarray, scale: float = 0.5, n: int = 15000, contrast: float = 0.005) -> dict:
    """SIFT nhẹ cho trang thời gian thực: chỉ để đặt khung mới nối tiếp khung trước trong lúc phát luồng.
    Hết luồng, bản đồ cuối được giải lại bằng đặc trưng đầy đủ của `cached`. Toạ độ trả về ở độ phân giải gốc.
    Chọn trên 20 cặp ảnh liền nhau của ruộng 4 mà COLMAP nối được (log/b8_sift_nhe.log): nửa độ phân giải,
    15 000 điểm, ngưỡng 0,005 nối 12/20; 8 000 điểm ngưỡng 0,01 chỉ 5/20."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    kps, desc = cv2.SIFT_create(nfeatures=n, contrastThreshold=contrast).detectAndCompute(small, None)
    if desc is None:
        return dict(K=np.zeros((0, 2), np.float32), D=np.zeros((0, 128), np.uint8), R=np.zeros(0, np.float32), shape=g.shape)
    K = np.array([k.pt for k in kps], np.float32) / scale
    return dict(K=K, D=np.clip(np.round(desc), 0, 255).astype(np.uint8),
                R=np.array([k.response for k in kps], np.float32), shape=g.shape)


def cache_path(path: Path, cache_dir: Path) -> Path:
    return cache_dir / f"{file_hash(path)}_{TAG}.npz"


def _load(f: Path) -> dict:
    z = np.load(f)
    return dict(K=z["K"], D=z["D"], R=z["R"], shape=tuple(z["shape"]))


def _save(d: dict, f: Path) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, K=d["K"], D=d["D"], R=d["R"], shape=np.array(d["shape"]))
    tmp.replace(f)


def cached(path: Path, cache_dir: Path) -> dict:
    f = cache_path(path, cache_dir)
    if f.exists():
        return _load(f)
    d = extract(path)
    _save(d, f)
    return d


GB_PER_WORKER = 1.0  # RAM một luồng giữ khi trích SIFT một ảnh 2560x1440 (Pi 19/11, Jetson 21/11: 0,8-1 GB)


def release_memory() -> None:
    """Trả cho hệ điều hành phần bộ nhớ glibc đã nhả nhưng còn giữ (Linux). Sau phân đoạn, tiến trình web trên Jetson
    giữ 3,1–3,4 GB dù phần lớn đã nhả, làm số luồng SIFT tính theo RAM trống chỉ còn 2 (22/11)."""
    import sys

    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001
        pass


def ram_free_gb() -> float | None:
    """RAM còn trống của máy (GB, như psutil available), None nếu không đọc được."""
    try:
        import psutil

        return round(psutil.virtual_memory().available / 2 ** 30, 2)
    except Exception:  # noqa: BLE001
        return None


def sift_workers(max_workers: int = 6, reserve_gb: float = 1.5) -> int:
    """Số luồng trích SIFT theo RAM còn trống lúc gọi, giữ lại reserve_gb cho phần còn lại của máy chủ.
    22/11: Jetson hết RAM khi 6 luồng cùng trích sau khi phân đoạn 851 ảnh."""
    release_memory()
    try:
        import psutil

        avail = psutil.virtual_memory().available / 2 ** 30
    except Exception:  # noqa: BLE001
        return max_workers
    return int(max(1, min(max_workers, (avail - reserve_gb) // GB_PER_WORKER)))


class FeatureStore:
    """Đặc trưng SIFT của một lần bay đọc từ bộ nhớ đệm trên đĩa khi cần (`store[i]`), RAM chỉ giữ `keep` ảnh dùng gần
    đây. Dùng thay danh sách đặc trưng trong RAM ở bước dựng dần (mapping/incremental.py), nên RAM không tăng theo số
    ảnh. `pairs.match_pairs` nhận được nó như một danh sách."""

    def __init__(self, paths: list[Path], cache_dir: Path, keep: int = 48):
        self.paths = [Path(p) for p in paths]
        self.cache_dir = cache_dir
        self.keep = keep
        self._file: dict[int, Path] = {}
        self._lru: OrderedDict[int, dict] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.paths)

    def append(self, path: Path) -> int:
        self.paths.append(Path(path))
        return len(self.paths) - 1

    def __getitem__(self, i: int) -> dict:
        with self._lock:
            f = self._lru.get(i)
            if f is not None:
                self._lru.move_to_end(i)
                return f
            fp = self._file.get(i)
        if fp is None:
            fp = cache_path(self.paths[i], self.cache_dir)
            with self._lock:
                self._file[i] = fp
        if fp.exists():
            f = _load(fp)
        else:
            f = extract(self.paths[i])
            _save(f, fp)
        with self._lock:
            self._lru[i] = f
            self._lru.move_to_end(i)
            while len(self._lru) > self.keep:
                self._lru.popitem(last=False)
        return f

    def extract(self, idxs: list[int], workers: int | None = None, progress: Callable[[int, int], None] | None = None,
                on_feat: Callable[[int, dict], None] | None = None) -> None:
        """Trích (hoặc thấy đã có) đặc trưng của các ảnh idxs trong bộ nhớ đệm trên đĩa; không giữ lại trong RAM."""
        workers = workers or sift_workers()
        done = 0

        def job(i):
            fp = cache_path(self.paths[i], self.cache_dir)
            with self._lock:
                self._file[i] = fp
            if fp.exists():
                return i, (dict(K=np.load(fp)["K"]) if on_feat else None)
            f = extract(self.paths[i])
            _save(f, fp)
            return i, (dict(K=f["K"]) if on_feat else None)

        with ThreadPoolExecutor(workers) as ex:
            for fu in as_completed([ex.submit(job, i) for i in idxs]):
                i, f = fu.result()
                done += 1
                if on_feat:
                    on_feat(i, f)
                if progress:
                    progress(done, len(idxs))


def extract_many(paths: list[Path], cache_dir: Path, workers: int = 6,
                 progress: Callable[[int, int], None] | None = None, on_feat=None) -> list[dict]:
    """OpenCV nhả GIL khi trích SIFT nên luồng chạy song song được (không cần tiến trình con)."""
    out: list[dict | None] = [None] * len(paths)
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(cached, p, cache_dir): i for i, p in enumerate(paths)}
        for fu in as_completed(futs):
            out[futs[fu]] = fu.result()
            done += 1
            if on_feat:
                on_feat(futs[fu], out[futs[fu]])
            if progress:
                progress(done, len(paths))
    return out  # type: ignore[return-value]
