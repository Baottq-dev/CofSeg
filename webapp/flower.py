"""Mô-đun mật độ hoa (O3) của web: không dùng mô hình học. Bộ ước lượng nằm sau một giao diện nhỏ
(`FlowerEstimator.counts(ảnh, polygon) -> (pixel hoa, pixel tán)`), để một cách đã kiểm chứng có
thể thay ngưỡng màu mà không sửa phần còn lại (Chương V).

- HSV (mặc định): ngưỡng cố định S < 50, V > 180 như AgriLabel Studio.
- Otsu (tuỳ chọn): Otsu theo từng tán trên kênh "white" của AgriLabel, có cổng màu S < 50 theo
  pixel và luật "quá ít pixel sáng" nên tán không hoa không bị tô.
Tính ở độ phân giải ảnh tải lên, không co về 1024 px.
"""

from __future__ import annotations

from . import flower_core as fc

THRESHOLDS = fc.THRESHOLDS
LEVEL_NAMES = ("no flowers", "few flowers", "many flowers", "very many flowers")


def level(ratio: float) -> int:
    return fc.level(ratio)[0]


class FlowerEstimator:
    name = "base"

    def counts(self, img_bgr, poly) -> tuple[int, int]:  # pragma: no cover - giao diện
        raise NotImplementedError


class HSVEstimator(FlowerEstimator):
    name = "hsv"

    def __init__(self, sat_max: int = 50, val_min: int = 180):
        self.sat_max, self.val_min = sat_max, val_min

    def counts(self, img_bgr, poly):
        return fc.hsv_counts(img_bgr, poly, self.sat_max, self.val_min)


class OtsuEstimator(FlowerEstimator):
    name = "otsu"

    def __init__(self, channel: str = "white", s_max: int = 50):
        self.kw = dict(channel=channel, s_max=s_max)

    def counts(self, img_bgr, poly):
        o = fc.otsu_blob(img_bgr, poly, **self.kw)
        if o is None:
            return 0, 0
        return int(o["flower_pixels"]), int(o["total_pixels"])


ESTIMATORS = {"hsv": HSVEstimator, "otsu": OtsuEstimator}


def get(name: str) -> FlowerEstimator:
    if name not in ESTIMATORS:
        raise ValueError(f"bộ ước lượng không có: {name}")
    return ESTIMATORS[name]()
