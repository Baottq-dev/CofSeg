"""Kiểm các phần tính toán thuần của edge/: thống kê, chọn ảnh, IoU và ghép tán, tương đương, luật bản đồ."""

from __future__ import annotations

import numpy as np

from edge import bench_infer as BI
from edge import bench_map as BM
from edge import compare as C


def _sq(x, y, s):
    return [[x, y], [x + s, y], [x + s, y + s], [x, y + s]]


def test_stats_fps_from_mean():
    rows = [dict(model_ms=10.0, total_ms=100.0, n_crowns=3), dict(model_ms=30.0, total_ms=300.0, n_crowns=5)]
    s = BI.summarize(rows)
    assert s["model_ms"]["mean"] == 20.0 and s["fps_model"] == 50.0
    assert s["total_ms"]["median"] == 200.0 and s["fps_total"] == 5.0


def test_pick_images_evenly_spaced(tmp_path):
    for k in BI.FIELDS:
        d = tmp_path / f"data/export/field/f{k}/images/test"
        d.mkdir(parents=True)
        for i in range(10):
            (d / f"img_{i:02d}.jpg").write_bytes(b"")
    sel = BI.pick_images(tmp_path, 4)
    assert [p.name for p in sel[1]] == ["img_00.jpg", "img_03.jpg", "img_06.jpg", "img_09.jpg"]


def test_iou_identical_disjoint_half():
    a = np.array(_sq(0, 0, 100), np.float32)
    assert C.iou(a, a) == 1.0
    assert C.iou(a, np.array(_sq(500, 500, 100), np.float32)) == 0.0
    assert abs(C.iou(a, np.array(_sq(50, 0, 100), np.float32)) - 1 / 3) < 0.02


def test_match_is_one_to_one():
    ref = [[0.9, _sq(0, 0, 100)], [0.8, _sq(300, 0, 100)]]
    run = [[0.9, _sq(2, 0, 100)]]
    assert len(C.match_image(ref, run)) == 1


def test_equivalence_rule():
    polys = {"a.jpg": [[0.9, _sq(0, 0, 100)], [0.8, _sq(300, 0, 100)]]}
    r = C.compare(polys, polys)
    assert r["equivalent"] and r["matched_of_ref"] == 1.0 and r["iou_mean"] == 1.0
    r2 = C.compare(polys, {"a.jpg": [[0.9, _sq(0, 0, 100)]]})
    assert not r2["equivalent"] and r2["images_count_differs"] == 1


def test_map_rule_bounds():
    ok = dict(largest_piece=106, pieces=1, n_trees=740, pe_median_m=0.40)
    assert BM.check("f4", ok, 25 * 60)["passed"]
    bad = dict(ok, pieces=5, n_trees=820)
    r = BM.check("f4", bad, 70 * 60)
    assert not r["passed"] and len(r["reasons"]) == 3
