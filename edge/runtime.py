"""Chọn cách chạy mạng cho cùng một file ONNX: ONNX Runtime (CPU hoặc CUDA) hoặc TensorRT FP32/FP16.

TensorRT chạy qua bộ TensorRT của ONNX Runtime, nên file mô hình, bộ dự đoán của Ultralytics và mọi bước hậu xử lý
giữ nguyên. Chỉ danh sách provider của phiên ONNX Runtime đổi. Engine được lưu trong thư mục cache, nên chỉ dựng
một lần cho mỗi file ONNX, mỗi độ chính xác và mỗi cỡ ảnh vào.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

RUNTIMES = ("ort", "trt32", "trt16")


def _add_tensorrt_dlls() -> None:
    """Windows: TensorRT cài từ pip nằm trong gói tensorrt_libs; ONNX Runtime cần thấy thư mục DLL đó."""
    if sys.platform != "win32":
        return
    try:
        import tensorrt_libs

        d = Path(tensorrt_libs.__file__).parent
        os.add_dll_directory(str(d))
        os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
    except ImportError:
        pass


def use(runtime: str, cache_dir: Path, workspace_gb: float = 2.0) -> None:
    """Gắn cách chạy vào onnxruntime trước khi Ultralytics tạo phiên. 'ort' không đổi gì."""
    if runtime not in RUNTIMES:
        raise ValueError(f"runtime phải là một trong {RUNTIMES}")
    if runtime == "ort":
        return
    _add_tensorrt_dlls()
    import torch  # noqa: F401  nạp DLL CUDA và cuDNN của torch trước, như web

    import onnxruntime as ort

    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        raise SystemExit("ONNX Runtime này không có TensorrtExecutionProvider")
    fp16 = runtime == "trt16"
    cache = Path(cache_dir) / runtime
    cache.mkdir(parents=True, exist_ok=True)
    trt_opts = dict(device_id=0, trt_fp16_enable=fp16, trt_engine_cache_enable=True,
                    trt_engine_cache_path=str(cache), trt_timing_cache_enable=True,
                    trt_timing_cache_path=str(cache), trt_max_workspace_size=int(workspace_gb * 1024 ** 3))
    providers = [("TensorrtExecutionProvider", trt_opts), ("CUDAExecutionProvider", {"device_id": 0}),
                 "CPUExecutionProvider"]
    base = ort.InferenceSession

    class TensorRTSession(base):  # type: ignore[misc, valid-type]
        def __init__(self, path, sess_options=None, **kw):
            kw.pop("providers", None)
            super().__init__(path, sess_options, providers=providers, **kw)

    ort.InferenceSession = TensorRTSession  # Ultralytics gọi onnxruntime.InferenceSession lúc nạp mô hình


def engine_files(cache_dir: Path, runtime: str) -> list[Path]:
    return sorted((Path(cache_dir) / runtime).glob("*.engine")) if runtime != "ort" else []
