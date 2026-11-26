"""Tải về: PNG của bản đồ (đa giác từng tán tô theo mức hoa), CSV các cây, GeoJSON đa giác từng tán.
Toạ độ là đơn vị của mặt bằng tương đối, không phải mét đã kiểm và không phải toạ độ địa lý; không xuất độ dài hay
diện tích."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import cv2
import numpy as np

# BGR theo bốn mức hoa: thang cố định, chung cho mọi bản đồ
LEVEL_BGR = [(140, 140, 140), (120, 210, 250), (60, 160, 245), (40, 60, 215)]
LEVEL_HEX = ["#8c8c8c", "#fad278", "#f5a03c", "#d73c28"]
LEVEL_NAMES = ["no flowers (<2%)", "few flowers (2-10%)", "many flowers (10-30%)", "very many flowers (>=30%)"]


def _level(c):
    return 0 if c < 0.02 else 1 if c < 0.10 else 2 if c < 0.30 else 3


def load(d: Path, name: str):
    return json.loads((d / name).read_text(encoding="utf-8"))


def png(d: Path) -> bytes:
    pl = load(d, "placement.json")
    px = pl["px_m"]
    img = cv2.imread(str(d / "mosaic.jpg"))
    over = img.copy()
    crowns = load(d, "crowns.json")
    polys = [(np.round(np.asarray(c["poly"]) / px).astype(np.int32), c["level"]) for c in crowns]
    for p, lv in polys:
        cv2.fillPoly(over, [p], LEVEL_BGR[lv])
    img = cv2.addWeighted(over, 0.5, img, 0.5, 0)
    for p, _ in polys:
        cv2.polylines(img, [p], True, (255, 255, 255), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def csv_trees(d: Path) -> bytes:
    trees = load(d, "trees.json")
    s = io.StringIO()
    w = csv.writer(s)
    w.writerow(["tree_id", "x", "y", "flower_coverage", "flowering_level", "level_name", "n_images", "images"])
    for t in trees:
        w.writerow([t["id"], t["x"], t["y"], t["coverage"], t["level"], LEVEL_NAMES[t["level"]], t["n_images"],
                    " ".join(t.get("image_labels", t["images"]))])
    return s.getvalue().encode("utf-8")


def geojson(d: Path) -> bytes:
    trees = {t["id"]: t for t in load(d, "trees.json")}
    feats = []
    for c in load(d, "crowns.json"):
        ring = [[x, -y] for x, y in c["poly"]]
        ring.append(ring[0])
        t = trees.get(c["id"], {})
        feats.append(dict(type="Feature", geometry=dict(type="Polygon", coordinates=[ring]),
                          properties=dict(kind="crown", id=c["id"], flower_coverage=c["coverage"],
                                          flowering_level=c["level"], n_images=c["n_images"],
                                          centre_x=t.get("x"), centre_y=t.get("y"))))
    fc = dict(type="FeatureCollection",
              crs_note="Coordinates of a relative plan stitched from the images (x to the right, y upwards). "
                       "Not calibrated distances and not geographic coordinates.",
              features=feats)
    return json.dumps(fc).encode("utf-8")
