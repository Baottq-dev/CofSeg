"""Mô hình giả cho test phân đoạn trong tiến trình con (segproc.py): nạp nhanh, không cần ONNX."""

from __future__ import annotations

import os

import numpy as np

from webapp.model import Crown


class FakeModel:
    def __init__(self, kind: str, fold: int):
        self.kind, self.fold = kind, fold
        self.provider = "fake"
        self.label = f"fake, fold {fold}"
        self.timings: dict[str, float] = {}

    def warmup(self) -> None:
        pass

    def predict(self, img):
        h, w = img.shape[:2]
        k = int(img[0, 0, 0]) % 3 + 1          # số tán theo ảnh, để mỗi ảnh khác nhau
        self.timings = dict(preprocess_ms=1.0, model_ms=2.0, nms_ms=0.5)
        return [Crown(poly=np.array([[x, 10 + i], [x + 30, 10], [x + 30, 40], [x, 40]], np.float32), score=0.9)
                for i, x in enumerate(range(10, min(w - 40, 10 + 50 * k), 50))]


class BrokenModel(FakeModel):
    def predict(self, img):
        raise ValueError("model exploded on purpose")


class CrashModel(FakeModel):
    def predict(self, img):
        os._exit(3)                              # tiến trình con chết đột ngột (như bị hệ điều hành giết vì hết RAM)
