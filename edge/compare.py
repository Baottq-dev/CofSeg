"""Kiểm tương đương đầu ra: cùng mô hình, cùng ảnh, chạy ở máy, bộ phiên bản hoặc cách chạy khác thì ra cùng tán không.

So đa giác tán (polys_<mô hình>_<cỡ>.json do bench_infer ghi) của từng lượt với lượt mốc:
- ghép tán theo IoU mặt nạ (vẽ đa giác ở độ phân giải gốc), tham lam theo IoU giảm dần, cặp phải có IoU >= 0,5;
- báo tỉ lệ tán ghép được theo cả hai chiều, IoU trung bình của cặp đã ghép, số ảnh có số tán lệch.
Luật đặt trước: tương đương khi ghép được >= 99% số tán theo cả hai chiều và IoU trung bình >= 0,99.

    python -m edge.compare --ref runs/edge/laptop_gpu_web runs/edge/laptop_cpu runs/edge/jetson_gpu_ort ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

MATCH_IOU, RULE_MATCH, RULE_IOU = 0.5, 0.99, 0.99


def _box(poly: np.ndarray) -> tuple[int, int, int, int]:
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int)
    return x0, y0, x1 + 1, y1 + 1


def iou(pa: np.ndarray, pb: np.ndarray) -> float:
    ax0, ay0, ax1, ay1 = _box(pa)
    bx0, by0, bx1, by1 = _box(pb)
    if ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0:
        return 0.0
    x0, y0 = min(ax0, bx0), min(ay0, by0)
    w, h = max(ax1, bx1) - x0, max(ay1, by1) - y0
    ma, mb = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    cv2.fillPoly(ma, [np.round(pa - [x0, y0]).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(pb - [x0, y0]).astype(np.int32)], 1)
    inter = int(np.count_nonzero(ma & mb))
    union = int(np.count_nonzero(ma | mb))
    return inter / union if union else 0.0


def match_image(ref: list, run: list) -> list[float]:
    """IoU của các cặp tán đã ghép (tham lam theo IoU giảm dần, ngưỡng MATCH_IOU)."""
    A = [np.asarray(p, np.float32) for _, p in ref]
    B = [np.asarray(p, np.float32) for _, p in run]
    cand = sorted(((iou(a, b), i, j) for i, a in enumerate(A) for j, b in enumerate(B)), reverse=True)
    used_a, used_b, out = set(), set(), []
    for v, i, j in cand:
        if v < MATCH_IOU:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            out.append(v)
    return out


def compare(ref_polys: dict, run_polys: dict) -> dict:
    n_ref = n_run = n_diff = 0
    ious: list[float] = []
    for name, ref in ref_polys.items():
        run = run_polys.get(name)
        if run is None:
            continue
        n_ref, n_run = n_ref + len(ref), n_run + len(run)
        n_diff += len(ref) != len(run)
        ious += match_image(ref, run)
    m = len(ious)
    res = dict(images=len(set(ref_polys) & set(run_polys)), crowns_ref=n_ref, crowns_run=n_run, matched=m,
               matched_of_ref=m / n_ref if n_ref else None, matched_of_run=m / n_run if n_run else None,
               iou_mean=float(np.mean(ious)) if ious else None, images_count_differs=n_diff)
    res["equivalent"] = bool(n_ref and n_run and min(m / n_ref, m / n_run) >= RULE_MATCH
                             and res["iou_mean"] is not None and res["iou_mean"] >= RULE_IOU)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", type=Path, required=True, help="thư mục lượt mốc (runs/edge/<label>)")
    ap.add_argument("runs", type=Path, nargs="+", help="các thư mục lượt cần so")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--out", type=Path, default=None, help="ghi JSON kết quả")
    a = ap.parse_args()
    rows = []
    for run in a.runs:
        for f in sorted(run.glob(f"polys_*_{a.size}.json")):
            kind = f.stem.split("_")[1]
            ref_f = a.ref / f.name
            if not ref_f.exists():
                print(f"bỏ qua {f}: lượt mốc không có {f.name}")
                continue
            r = compare(json.loads(ref_f.read_text(encoding="utf-8")), json.loads(f.read_text(encoding="utf-8")))
            rows.append(dict(run=run.name, kind=kind, **r))
    print(f"\nMốc: {a.ref.name}, cỡ {a.size}. Tương đương khi ghép >= {RULE_MATCH:.0%} hai chiều và IoU >= {RULE_IOU}\n")
    print("| Lượt | Mô hình | Ảnh | Tán mốc / lượt | Ghép (của mốc / của lượt) | IoU TB | Ảnh lệch số tán | Tương đương |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['run']} | {r['kind']} | {r['images']} | {r['crowns_ref']} / {r['crowns_run']} | "
              f"{r['matched_of_ref']:.2%} / {r['matched_of_run']:.2%} | {r['iou_mean']:.4f} | "
              f"{r['images_count_differs']} | {'có' if r['equivalent'] else 'không'} |")
    if a.out:
        a.out.write_text(json.dumps(dict(ref=str(a.ref), size=a.size, rows=rows), ensure_ascii=False, indent=1),
                         encoding="utf-8")


if __name__ == "__main__":
    main()
