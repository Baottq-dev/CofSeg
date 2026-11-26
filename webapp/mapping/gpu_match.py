"""Tìm 2 láng giềng gần nhất CHÍNH XÁC của mô tả RootSIFT trên GPU (torch), thay cho FLANN gần đúng ở bước kiểm cặp.

RootSIFT có chuẩn L2 bằng 1 nên d^2 = 2 - 2 <a, b>. Nhân ma trận ở fp16 theo khối CHUNK hàng; lấy 3 ứng viên bằng ba lần
max (mỗi lần che giá trị vừa lấy; trên GPU của Orin, max nhanh hơn topk khoảng 8 lần), rồi tính lại khoảng cách fp32 cho
3 ứng viên, nên ratio test như tìm chính xác fp32.

Đo 22–23/11 (docs/10_web_trien_khai/tang_toc_ghep_ban_do_2026-11-22/thu_nghiem/ket_qua.md):
- láng giềng thứ nhất và kết quả ratio test trùng 100% với tìm chính xác fp32 trên CPU;
- so với FLANN: bộ cặp COLMAP nối thêm cặp thật ở 4/4 ruộng, 0/150 cặp sai, cùng một kết quả mọi lần chạy; ruộng 5 còn
  20 mảnh so với 23–24;
- một cặp 20 000 x 20 000: Jetson Orin NX khoảng 99 ms (FLANN 4 luồng khoảng 190 ms), laptop RTX 4060 khoảng 30 ms;
- torch chiếm thêm khoảng 0,9 GB RAM trên Jetson khi bật CUDA; release() trả phần bộ nhớ đệm của torch sau mỗi lần dựng.
"""

from __future__ import annotations

import threading

import numpy as np

CHUNK = 4096
_LOCK = threading.Lock()      # một phép nhân mỗi lúc: GPU chạy tuần tự, khối 4096 x 20 000 fp16 khoảng 164 MB
_OK: bool | None = None


def available() -> bool:
    """Có dùng GPU được không (config.MATCHER: "auto"/"gpu" dùng khi torch có CUDA; "flann" thì không)."""
    global _OK
    from .. import config as C

    if C.MATCHER == "flann":
        return False
    if _OK is None:
        try:
            import torch

            _OK = bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            _OK = False
    return _OK


class GpuIndex:
    """Mô tả RootSIFT của một ảnh nằm sẵn trên GPU: fp16 để nhân, fp32 để tính lại khoảng cách."""

    def __init__(self, D: np.ndarray):
        import torch

        self.torch = torch
        x = torch.from_numpy(np.ascontiguousarray(D, np.float32)).cuda()
        self.A32 = x
        self.A16 = x.half()
        self.n = int(x.shape[0])

    def nn2(self, Q: np.ndarray):
        """(chỉ số láng giềng 1, khoảng cách 1, khoảng cách 2) của mỗi hàng Q (RootSIFT) trong ảnh này, khoảng cách L2."""
        torch = self.torch
        k = min(3, self.n)
        with _LOCK, torch.inference_mode():
            q32 = torch.from_numpy(np.ascontiguousarray(Q, np.float32)).cuda()
            q16 = q32.half()
            out_i, out_d = [], []
            for s in range(0, len(Q), CHUNK):
                sim = q16[s:s + CHUNK] @ self.A16.T
                rows = torch.arange(sim.shape[0], device=sim.device)
                cs = []
                for _ in range(k):
                    _, ix = sim.max(1)
                    cs.append(ix)
                    sim[rows, ix] = -4.0
                cand = torch.stack(cs, 1)
                a = self.A32[cand]
                d2 = (2.0 - 2.0 * torch.einsum("ckd,cd->ck", a, q32[s:s + CHUNK])).clamp_min(0)
                d2s, o = d2.sort(dim=1)
                out_i.append(torch.gather(cand, 1, o[:, :1]))
                out_d.append(d2s[:, :2].sqrt() if k >= 2 else torch.cat([d2s.sqrt(), torch.full_like(d2s, 9.0)], 1))
            i = torch.cat(out_i).cpu().numpy()[:, 0]
            d = torch.cat(out_d).cpu().numpy()
        return i, d[:, 0], d[:, 1]


def release() -> None:
    """Trả bộ nhớ đệm của torch trên GPU (Jetson: RAM dùng chung với CPU) sau khi dựng xong một lần bay."""
    if not _OK:
        return
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
