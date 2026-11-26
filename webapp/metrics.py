"""Số đo tài nguyên mỗi giây và trung vị/p95 độ trễ.

- CPU, RAM: psutil.
- GPU rời NVIDIA: nvidia-smi (tải, bộ nhớ, nhiệt độ, tên).
- Jetson (nvidia-smi của JetPack 6 chỉ ra [N/A]): tải GPU đọc từ /sys/.../17000000.gpu/load; GPU dùng chung RAM.
- Nhiệt độ CPU và GPU trên Linux: vùng nhiệt /sys/class/thermal (Jetson: cpu-thermal, gpu-thermal; Pi: cpu-thermal;
  PC: x86_pkg_temp). Windows không cho đọc nhiệt độ CPU nếu không có quyền quản trị, nên ô đó để trống.
"""

from __future__ import annotations

import collections
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import psutil

HIST: "collections.deque[dict]" = collections.deque(maxlen=300)
_SMI = shutil.which("nvidia-smi")
THERMAL = Path("/sys/class/thermal")
CPU_ZONES = ("cpu-thermal", "cpu_thermal", "cpu-therm", "x86_pkg_temp")
GPU_ZONES = ("gpu-thermal", "gpu_thermal", "gpu-therm")
_JETSON_LOAD = next((p for p in ("/sys/devices/platform/bus@0/17000000.gpu/load",
                                 "/sys/devices/platform/17000000.gpu/load", "/sys/devices/gpu.0/load")
                     if os.path.exists(p)), None)
_zones: dict[str, Path] | None = None


def _gpu() -> dict:
    if not _SMI:
        return {}
    try:
        out = subprocess.run([_SMI, "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,name",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip().splitlines()[0]
        u, mu, mt, tc, name = [x.strip() for x in out.split(",", 4)]
        d = dict(gpu_util=float(u), gpu_mem_mb=float(mu), gpu_mem_total_mb=float(mt), gpu_name=name)
        try:
            d["gpu_temp_c"] = float(tc)
        except ValueError:
            pass
        return d
    except Exception:
        return {}


def _jetson_gpu() -> dict:
    """Jetson: tải GPU 0–1000 (phần nghìn) ở /sys; tên máy từ device tree. Bộ nhớ GPU là RAM dùng chung.
    JetPack 6 có nvidia-smi nhưng tải, bộ nhớ, nhiệt độ đều ra [N/A], nên _gpu() trả rỗng và dùng hàm này."""
    if not _JETSON_LOAD:
        return {}
    try:
        d = dict(gpu_util=int(Path(_JETSON_LOAD).read_text().strip()) / 10, gpu_shared_ram=True)
    except (OSError, ValueError):
        return {}
    try:
        d["gpu_name"] = Path("/proc/device-tree/model").read_text().strip("\x00\n ")
    except OSError:
        d["gpu_name"] = "Jetson GPU"
    return d


def _zone_c(names: tuple[str, ...]) -> float | None:
    """Nhiệt độ (°C) của vùng nhiệt đầu tiên có tên trong `names`; None nếu máy không có vùng đó."""
    global _zones
    if _zones is None:
        _zones = {}
        for z in sorted(THERMAL.glob("thermal_zone*")):
            try:
                _zones.setdefault((z / "type").read_text().strip().lower(), z / "temp")
            except OSError:
                continue
    for n in names:
        if n in _zones:
            try:
                return round(int(_zones[n].read_text().strip()) / 1000, 1)
            except (OSError, ValueError):
                return None
    return None


def temps() -> dict:
    d = {}
    c = _zone_c(CPU_ZONES)
    if c is not None:
        d["cpu_temp_c"] = c
    g = _zone_c(GPU_ZONES)
    if g is not None:
        d["gpu_temp_c"] = g
    return d


def _loop() -> None:
    proc = psutil.Process()
    psutil.cpu_percent(None)
    while True:
        vm = psutil.virtual_memory()
        d = dict(t=time.time(), cpu=psutil.cpu_percent(None), ram_used_gb=round(vm.used / 2 ** 30, 2),
                 ram_total_gb=round(vm.total / 2 ** 30, 1), proc_rss_gb=round(proc.memory_info().rss / 2 ** 30, 2))
        d.update(_gpu())
        if "gpu_util" not in d:
            d.update(_jetson_gpu())
        for k, v in temps().items():
            d.setdefault(k, v)  # GPU rời: giữ nhiệt độ của nvidia-smi
        HIST.append(d)
        time.sleep(1.0)


def start() -> None:
    threading.Thread(target=_loop, daemon=True, name="metrics").start()


def stats(rows: list[dict], keys: list[str]) -> dict:
    out = {}
    for k in keys:
        v = [r[k] for r in rows if k in r and r[k] is not None]
        if v:
            out[k] = dict(p50=round(float(np.median(v)), 1), p95=round(float(np.percentile(v, 95)), 1), n=len(v))
    return out
