"""Thông tin thiết bị và lấy mẫu tài nguyên trong lúc đo, chung cho laptop, Raspberry Pi và Jetson.

Nguồn số theo loại máy:
- Linux (Pi, Jetson): /proc/self/status, /proc/meminfo, /sys/class/thermal, /sys/devices/system/cpu/*/cpufreq.
- Jetson: thêm `tegrastats` (tải GPU, tần số GPU, công suất vào cả bo VDD_IN); RAM dùng chung CPU và GPU.
- Raspberry Pi: thêm cờ hãm xung từ `vcgencmd get_throttled`.
- Máy có GPU NVIDIA rời (laptop): psutil và NVML (tải GPU, bộ nhớ GPU, công suất GPU, tần số SM).

Không ghi tên máy, tên người dùng hay địa chỉ mạng vào kết quả.
"""

from __future__ import annotations

import glob
import os
import platform
import re
import subprocess
import threading
import time
from pathlib import Path


def _read(p: str) -> str | None:
    try:
        return Path(p).read_text().strip("\x00\n ")
    except Exception:
        return None


def _sh(cmd: list[str], timeout: float = 5) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ""


def _kv_mb(text: str | None, key: str) -> float | None:
    for line in (text or "").splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1024
    return None


IS_LINUX = platform.system() == "Linux"
IS_JETSON = IS_LINUX and Path("/etc/nv_tegra_release").exists()
IS_PI = IS_LINUX and "Raspberry Pi" in (_read("/proc/device-tree/model") or "")


def throttled() -> str | None:
    """Cờ hãm xung của Raspberry Pi (0x0 = chưa từng hãm); None trên máy khác."""
    return _sh(["vcgencmd", "get_throttled"]).replace("throttled=", "") or None if IS_PI else None


def temp_c() -> float | None:
    """Nhiệt độ cao nhất trong các vùng nhiệt (Linux)."""
    vals = []
    for p in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        v = _read(p)
        if v and v.lstrip("-").isdigit() and int(v) > 0:
            vals.append(int(v) / 1000)
    return max(vals) if vals else None


def cpu_mhz() -> tuple[float | None, float | None]:
    """Tần số thấp nhất và cao nhất giữa các lõi đang chạy (Linux)."""
    vals = []
    for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"):
        v = _read(p)
        if v and v.isdigit():
            vals.append(int(v) / 1000)
    return (min(vals), max(vals)) if vals else (None, None)


def jetson_gpu_mhz() -> float | None:
    for p in glob.glob("/sys/class/devfreq/*/cur_freq"):
        if "gpu" in Path(p).parent.name or "gv11b" in (_read(str(Path(p).parent / "device/uevent")) or ""):
            v = _read(p)
            if v and v.isdigit():
                return int(v) / 1e6
    return None


def jetson_power_mode() -> str | None:
    """Chế độ công suất hiện tại, đọc không cần sudo (vd 'MAXN (0)')."""
    st = _read("/var/lib/nvpmodel/status")  # dạng "pmode:0000 fmode:..."
    m = re.search(r"pmode:(\d+)", st or "")
    if not m:
        return None
    mid = int(m.group(1))
    conf = _read("/etc/nvpmodel.conf") or ""
    name = re.search(rf"POWER_MODEL ID={mid} NAME=(\S+)", conf)
    return f"{name.group(1) if name else '?'} ({mid})"


def device_info() -> dict:
    """Phần cứng, hệ điều hành, bản dựng Python và phiên bản thư viện. Không có tên máy."""
    info = dict(
        device=_read("/proc/device-tree/model") or platform.processor() or platform.machine(),
        os=platform.platform(terse=True), machine=platform.machine(), cpu_count=os.cpu_count(),
        python=platform.python_version(), python_impl=platform.python_implementation(),
        python_build=" ".join(platform.python_build()), python_compiler=platform.python_compiler(),
    )
    if IS_LINUX:
        cpuinfo = _read("/proc/cpuinfo") or ""
        names = re.findall(r"model name\s*:\s*(.+)", cpuinfo)
        if not names:  # ARM: lấy mã lõi từ lscpu
            names = re.findall(r"Model name:\s*(.+)", _sh(["env", "LC_ALL=C", "lscpu"]))
        info["cpu"] = names[0].strip() if names else None
        info["mem_total_mb"] = _kv_mb(_read("/proc/meminfo"), "MemTotal")
        info["swaps"] = _read("/proc/swaps")
    else:
        try:
            import psutil

            info["mem_total_mb"] = psutil.virtual_memory().total / 1024 ** 2
        except ImportError:
            pass
    if IS_JETSON:
        info["l4t"] = (_read("/etc/nv_tegra_release") or "").splitlines()[0]
        info["power_mode"] = jetson_power_mode()
    if IS_PI:
        info["throttled"] = throttled()
    for mod, attr in (("numpy", "__version__"), ("cv2", "__version__"), ("torch", "__version__"),
                      ("torchvision", "__version__"), ("onnxruntime", "__version__"), ("ultralytics", "__version__"),
                      ("tensorrt", "__version__")):
        try:
            info[mod] = getattr(__import__(mod), attr)
        except Exception:
            info[mod] = None
    try:
        import onnxruntime as ort

        info["ort_providers"] = ort.get_available_providers()
    except Exception:
        pass
    try:
        import torch

        info["torch_cuda"] = torch.cuda.is_available()
        if info["torch_cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
            info["cudnn"] = torch.backends.cudnn.version()
    except Exception:
        pass
    return info


class _Tegrastats(threading.Thread):
    """Chạy `tegrastats` và giữ mẫu mới nhất: tải GPU (%), tần số GPU, công suất vào cả bo (W)."""

    RE_GPU = re.compile(r"GR3D_FREQ (\d+)%(?:@\[?(\d+)\]?)?")
    RE_VIN = re.compile(r"VDD_IN (\d+)mW")

    def __init__(self, interval_ms: int):
        super().__init__(daemon=True)
        self.latest: dict = {}
        self.proc = subprocess.Popen(["tegrastats", "--interval", str(interval_ms)], stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True)

    def run(self) -> None:
        for line in self.proc.stdout:  # type: ignore[union-attr]
            d = {}
            if m := self.RE_GPU.search(line):
                d["gpu_util"] = float(m.group(1))
                if m.group(2):
                    d["gpu_mhz"] = float(m.group(2))
            if m := self.RE_VIN.search(line):
                d["power_w"] = int(m.group(1)) / 1000
            self.latest = d

    def stop(self) -> None:
        self.proc.terminate()


class _NVML:
    """GPU NVIDIA rời qua NVML: tải, bộ nhớ dùng của cả GPU, công suất, nhiệt độ, tần số SM."""

    def __init__(self):
        import pynvml

        pynvml.nvmlInit()
        self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)

    def read(self) -> dict:
        nv, h = self.nv, self.h
        d = dict(gpu_util=float(nv.nvmlDeviceGetUtilizationRates(h).gpu),
                 gpu_mem_mb=nv.nvmlDeviceGetMemoryInfo(h).used / 1024 ** 2,
                 gpu_mhz=float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
                 gpu_temp_c=float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)))
        try:
            d["power_w"] = nv.nvmlDeviceGetPowerUsage(h) / 1000
        except Exception:
            pass
        return d


class Monitor(threading.Thread):
    """Lấy mẫu mỗi `interval` giây; `window(t0, t1)` gộp các mẫu trong một khoảng thời gian.

    Mỗi mẫu: RAM của tiến trình (rss_mb), bộ nhớ đang dùng của cả máy (sys_used_mb = tổng - còn dùng được),
    swap của máy và của tiến trình, thời gian CPU của tiến trình, nhiệt độ, tần số CPU, và nếu có: tải GPU,
    tần số GPU, bộ nhớ GPU (GPU rời), công suất (Jetson: cả bo; GPU rời: chỉ GPU).
    """

    def __init__(self, interval: float = 0.5, csv_path: Path | None = None):
        super().__init__(daemon=True)
        self.interval, self.csv = interval, csv_path
        self.samples: list[dict] = []
        self.stop_ev = threading.Event()
        self.label = ""
        self.teg = _Tegrastats(int(interval * 1000)) if IS_JETSON else None
        self.nvml = None
        if not IS_JETSON:
            try:
                self.nvml = _NVML()
            except Exception:
                self.nvml = None
        self.power_scope = "board" if IS_JETSON else ("gpu" if self.nvml else None)
        try:
            import psutil

            self.ps = psutil.Process()
            self.psutil = psutil
        except ImportError:
            self.ps = self.psutil = None

    def sample(self) -> dict:
        t = os.times()
        d = dict(t=time.time(), label=self.label, cpu_s=t.user + t.system)
        if IS_LINUX:
            st, mi = _read("/proc/self/status"), _read("/proc/meminfo")
            tot, av = _kv_mb(mi, "MemTotal"), _kv_mb(mi, "MemAvailable")
            s_tot, s_free = _kv_mb(mi, "SwapTotal"), _kv_mb(mi, "SwapFree")
            d.update(rss_mb=_kv_mb(st, "VmRSS"), proc_swap_mb=_kv_mb(st, "VmSwap"),
                     sys_used_mb=(tot - av) if tot is not None and av is not None else None,
                     swap_used_mb=(s_tot - s_free) if s_tot is not None and s_free is not None else None,
                     temp_c=temp_c())
            d["cpu_mhz_min"], d["cpu_mhz_max"] = cpu_mhz()
        elif self.ps is not None:
            vm = self.psutil.virtual_memory()
            d.update(rss_mb=self.ps.memory_info().rss / 1024 ** 2, sys_used_mb=(vm.total - vm.available) / 1024 ** 2)
        if self.teg is not None:
            d.update(self.teg.latest)
            d.setdefault("gpu_mhz", jetson_gpu_mhz())
        if self.nvml is not None:
            try:
                d.update(self.nvml.read())
            except Exception:
                pass
        return d

    def run(self) -> None:
        if self.teg is not None:
            self.teg.start()
        keys = None
        while not self.stop_ev.is_set():
            s = self.sample()
            self.samples.append(s)
            if self.csv is not None:
                if keys is None:
                    keys = list(s)
                    # tegrastats / NVML có thể chưa trả số ở mẫu đầu: vẫn giữ cột để các mẫu sau ghi được (22/11)
                    if self.teg is not None or self.nvml is not None:
                        keys += [k for k in ("gpu_util", "gpu_mhz", "power_w") if k not in keys]
                    self.csv.write_text(",".join(keys) + "\n", encoding="utf-8")
                with open(self.csv, "a", encoding="utf-8") as f:
                    f.write(",".join("" if s.get(k) is None else (f"{s[k]:.3f}" if isinstance(s[k], float) else str(s[k]))
                                     for k in keys) + "\n")
            self.stop_ev.wait(self.interval)

    def stop(self) -> None:
        self.stop_ev.set()
        self.join(timeout=5)
        if self.teg is not None:
            self.teg.stop()

    def window(self, spans: list[tuple[float, float]], n_items: int | None = None) -> dict:
        """Gộp các mẫu nằm trong các khoảng `spans`. Mức nền lấy ở mẫu ngay trước khoảng đầu tiên.

        Năng lượng = công suất trung bình x tổng thời gian các khoảng; chia cho n_items ra J mỗi ảnh.
        """
        if not spans:
            return {}
        inside = [s for s in self.samples if any(a <= s["t"] <= b for a, b in spans)]
        before = [s for s in self.samples if s["t"] < spans[0][0]]
        base = before[-1] if before else (inside[0] if inside else {})
        dur = sum(b - a for a, b in spans)

        def vals(k):
            return [s[k] for s in inside if s.get(k) is not None]

        def agg(k, f):
            v = vals(k)
            return f(v) if v else None

        out = dict(n_samples=len(inside), duration_s=dur)
        for k in ("rss_mb", "sys_used_mb", "swap_used_mb", "proc_swap_mb", "gpu_mem_mb", "temp_c", "gpu_temp_c"):
            out[k + "_peak"] = agg(k, max)
        for k in ("sys_used_mb", "swap_used_mb", "gpu_mem_mb"):
            if base.get(k) is not None and out.get(k + "_peak") is not None:
                out[k + "_delta"] = out[k + "_peak"] - base[k]
        for k in ("cpu_mhz_min", "gpu_mhz"):
            out[k.replace("_min", "") + "_lowest"] = agg(k, min)
        for k in ("cpu_mhz_max", "gpu_mhz"):
            out[k.replace("_max", "") + "_highest"] = agg(k, max)
        out["gpu_util_mean"] = agg("gpu_util", lambda v: sum(v) / len(v))
        p = vals("power_w")
        if p:
            out["power_w_mean"] = sum(p) / len(p)
            out["energy_j"] = out["power_w_mean"] * dur
            out["power_scope"] = self.power_scope
            if n_items:
                out["energy_j_per_item"] = out["energy_j"] / n_items
        cs = [s["cpu_s"] for s in inside]
        if len(cs) >= 2 and dur > 0:
            out["cpu_util_pct"] = 100 * (cs[-1] - cs[0]) / (inside[-1]["t"] - inside[0]["t"]) / (os.cpu_count() or 1)
        return out


def peak_rss_lifetime_mb() -> float | None:
    """RAM đỉnh của tiến trình từ lúc chạy (Linux: VmHWM; Windows: peak working set)."""
    if IS_LINUX:
        return _kv_mb(_read("/proc/self/status"), "VmHWM")
    try:
        import psutil

        return psutil.Process().memory_info().peak_wset / 1024 ** 2
    except Exception:
        return None


def wait_cool(limit_c: float, timeout_s: float) -> float:
    """Chờ nhiệt độ xuống dưới limit_c (Linux); trả về số giây đã chờ."""
    t0 = time.time()
    while True:
        t = temp_c()
        if t is None or t < limit_c or time.time() - t0 > timeout_s:
            return time.time() - t0
        print(f"  chờ nguội: {t:.1f} °C", flush=True)
        time.sleep(15)
