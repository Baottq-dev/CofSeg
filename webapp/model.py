"""Mô hình tán của web (Chương V, AI Model Integration).

Phần còn lại của web chỉ gọi mô hình qua `CrownModel.predict(ảnh) -> [Crown]` (polygon ở toạ độ ảnh tải
lên, điểm). File ONNX chạy bằng ONNX Runtime qua bộ dự đoán của Ultralytics, nên co ảnh về cạnh dài
1024 px, NMS 0,7 trên nhánh một-nhiều và phóng mặt nạ về độ phân giải ảnh (retina_masks) đi đúng một
đoạn code với bộ chấm của benchmark. Chạy trên thiết bị biên chỉ cần thay runtime sau giao diện này.

Ngưỡng điểm của mỗi file lấy từ danh mục (catalogue.json): chọn trước trên split val của fold, ở F1
lớn nhất; không bao giờ chọn trên ruộng đang dựng bản đồ.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("YOLO_OFFLINE", "True")

MODELS_DIR = Path(__file__).resolve().parent / "models"
IMGSZ, IOU, MAX_DET = 1024, 0.7, 100
KIND_LABEL = {"final": "Final model", "yolo26n": "YOLO26n-seg", "base": "Base model (YOLO26s-seg)"}


@dataclass
class Crown:
    poly: np.ndarray  # N x 2, toạ độ ảnh
    score: float


def catalogue() -> dict:
    p = MODELS_DIR / "catalogue.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"models": []}


def entry(kind: str, fold: int) -> dict:
    for m in catalogue()["models"]:
        if m["kind"] == kind and m["fold"] == fold:
            return m
    raise KeyError(f"không có mô hình {kind} fold {fold} trong danh mục")


def fold_for_field(field: int | None) -> int:
    """Ruộng k của bộ dữ liệu dùng fold k (chưa thấy ruộng k khi train); ruộng ngoài bộ dữ liệu dùng fold 6."""
    return field if field in (1, 2, 3, 4, 5, 6) else 6


def _mask_polygon(m: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    x0, y0 = xs.min(), ys.min()
    sub = m[y0: ys.max() + 1, x0: xs.max() + 1].astype(np.uint8)
    cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    if len(c) < 3:
        return None
    return c + np.array([x0, y0], np.float32)


def model_label(kind: str, fold: int) -> str:
    return f"{KIND_LABEL.get(kind, kind)}, fold {fold}"


class CrownModel:
    def __init__(self, kind: str = "final", fold: int = 6, device: str | None = None, conf: float | None = None,
                 allow_unchecked: bool = False):
        from ultralytics import YOLO

        self.info = entry(kind, fold) if conf is None else dict(kind=kind, fold=fold, onnx=f"{kind}_f{fold}.onnx",
                                                                score_threshold=conf, usable=True)
        if not self.info.get("usable") and not allow_unchecked:
            raise RuntimeError(f"{kind} fold {fold} is not usable yet: its ONNX file has not passed the mAP check "
                               f"or its score threshold is not from the validation split ({self.info.get('threshold_source')})")
        self.kind, self.fold = kind, fold
        self.path = MODELS_DIR / self.info["onnx"]
        self.conf = float(self.info["score_threshold"])
        self.device = device if device is not None else ("0" if _has_cuda() else "cpu")
        self.yolo = YOLO(str(self.path), task="segment")
        self.provider = None
        self.timings: dict[str, float] = {}

    @property
    def label(self) -> str:
        return model_label(self.kind, self.fold)

    def warmup(self) -> None:
        self.predict(np.zeros((1440, 2560, 3), np.uint8))
        try:
            sess = self.yolo.predictor.model.backend.session  # type: ignore[union-attr]
            self.provider = sess.get_providers()[0]
        except Exception:
            try:
                self.provider = self.yolo.predictor.model.session.get_providers()[0]  # type: ignore[union-attr]
            except Exception:
                self.provider = "?"

    def predict(self, img_bgr: np.ndarray) -> list[Crown]:
        t0 = time.perf_counter()
        res = self.yolo.predict(img_bgr, imgsz=IMGSZ, conf=self.conf, iou=IOU, max_det=MAX_DET,
                                retina_masks=True, device=self.device, verbose=False)[0]
        t1 = time.perf_counter()
        out = []
        if res.masks is not None:
            data = res.masks.data  # N x H x W ở độ phân giải ảnh, còn trên GPU
            H, W = data.shape[1:]
            scores = res.boxes.conf.cpu().numpy()
            boxes = res.boxes.xyxy.cpu().numpy()
            for i, s in enumerate(scores):
                # chỉ chuyển cửa sổ quanh hộp về CPU, không chuyển cả khung 2560x1440 của từng tán
                x0, y0, x1, y1 = boxes[i]
                x0, y0 = max(0, int(x0) - 4), max(0, int(y0) - 4)
                x1, y1 = min(W, int(np.ceil(x1)) + 4), min(H, int(np.ceil(y1)) + 4)
                if x1 <= x0 or y1 <= y0:
                    continue
                win = (data[i, y0:y1, x0:x1] > 0.5).cpu().numpy()
                poly = _mask_polygon(win)
                if poly is not None:
                    out.append(Crown(poly=poly + np.array([x0, y0], np.float32), score=float(s)))
        t2 = time.perf_counter()
        sp = res.speed or {}
        self.timings = dict(preprocess_ms=sp.get("preprocess", 0.0), model_ms=sp.get("inference", 0.0),
                            nms_ms=sp.get("postprocess", 0.0), predict_total_ms=(t1 - t0) * 1000,
                            mask_post_ms=(t2 - t1) * 1000)
        return out


def _has_cuda() -> bool:
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False
