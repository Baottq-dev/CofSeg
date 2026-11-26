"""Chấm mAP của file ONNX khi chạy bằng TensorRT FP32 hoặc FP16, bằng đúng bộ chấm của phép kiểm ONNX (15/11).

Bộ chấm (distill/evaluate.py cho mô hình cuối, benchmark/yolo/evaluate.py cho YOLO26s-seg và YOLO26n-seg) nạp file
ONNX qua Ultralytics; mỗi lượt chấm chạy trong một tiến trình con đã gắn TensorRT vào ONNX Runtime (edge.runtime),
nên phép chấm, ngưỡng và cách tính mAP giữ nguyên, chỉ cách chạy mạng đổi.

    python -m edge.score_trt --runtime trt16
    python -m edge.score_trt --runtime trt32 --kinds final --folds 4,6
    python -m edge.score_trt --table          # bảng ONNX FP32 (15/11) | TensorRT FP32 | TensorRT FP16

Kết quả chấm ở runs/edge_score/eval/<thời gian>_<tên>-onnx-<runtime>_field-f<k>_test_i1024/metrics.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCORERS = {
    "final": ("distill/evaluate.py", "distill/configs/eval/tro-025-kd-ag1.yaml", "tro-seg-kd-w0.25-ag1"),
    "base": ("benchmark/yolo/evaluate.py", "benchmark/yolo/configs/eval/yolo26s.yaml", "yolo26s-seg"),
    "yolo26n": ("benchmark/yolo/evaluate.py", "benchmark/yolo/configs/eval/yolo26n.yaml", "yolo26n-seg"),
}
ONNX_RUNS = "runs/webapp_onnx/eval"  # phép kiểm ONNX FP32 ngày 15/11
RUNS = "runs/edge_score"


def child(runtime: str, argv: list[str]) -> None:
    """Tiến trình con: gắn TensorRT rồi chạy bộ chấm như chạy thẳng script."""
    sys.path.insert(0, str(ROOT))
    os.environ["YOLO_AUTOINSTALL"] = "False"
    os.environ["YOLO_OFFLINE"] = "True"
    from edge import runtime as RT

    RT.use(runtime, Path(os.environ.get("EDGE_TRT_CACHE", ROOT / "runs/edge/trt_cache")))
    sys.argv = argv
    runpy.run_path(argv[0], run_name="__main__")


def metrics(pattern: str) -> dict | None:
    hits = sorted(glob.glob(str(ROOT / pattern)))
    if not hits:
        return None
    m = json.loads((Path(hits[-1]) / "metrics.json").read_text(encoding="utf-8"))
    c = m["coco"]["mask"]
    out = dict(ap=float(c["AP"]) * 100, ap50=float(c["AP50"]) * 100, ap75=float(c["AP75"]) * 100)
    pr = m.get("summary", {}).get("pr_best_f1") or {}
    if pr:
        out.update(p=pr.get("precision"), r=pr.get("recall"))
    return out


def table(kinds: list[str], folds: list[int]) -> None:
    cols = [("ONNX FP32 (15/11)", ONNX_RUNS, "-onnx"), ("TensorRT FP32", f"{RUNS}/eval", "-onnx-trt32"),
            ("TensorRT FP16", f"{RUNS}/eval", "-onnx-trt16")]
    print("mask mAP@0.5:0.95 theo ruộng thử (seed 0)\n")
    print("| Mô hình | Cách chạy | " + " | ".join(f"R{k}" for k in folds) + " | TB |")
    print("|---|---|" + "---|" * (len(folds) + 1))
    for kind in kinds:
        name = SCORERS[kind][2]
        for label, base, suf in cols:
            vals = [metrics(f"{base}/*_{name}{suf}_field-f{k}_test_i1024") for k in folds]
            cells = [f"{v['ap']:.2f}" if v else "–" for v in vals]
            got = [v["ap"] for v in vals if v]
            mean = f"{sum(got) / len(got):.2f}" if len(got) == len(folds) else "–"
            print(f"| {kind} | {label} | " + " | ".join(cells) + f" | {mean} |")


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3:])
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runtime", choices=("trt32", "trt16"))
    ap.add_argument("--kinds", default="final,yolo26n,base")
    ap.add_argument("--folds", default="1,2,3,4,5,6")
    ap.add_argument("--table", action="store_true", help="chỉ in bảng so sánh từ kết quả đã có")
    a = ap.parse_args()
    kinds = [k.strip() for k in a.kinds.split(",") if k.strip()]
    folds = [int(k) for k in a.folds.split(",") if k.strip()]
    if a.table:
        table(kinds, folds)
        return
    if not a.runtime:
        sys.exit("cần --runtime trt32 hoặc trt16 (hoặc --table)")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    log_dir = ROOT / RUNS / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        scorer, config, name = SCORERS[kind]
        for k in folds:
            args = [sys.executable, "-m", "edge.score_trt", "--child", a.runtime, scorer, "--config", config,
                    "--weights", f"webapp/models/{kind}_f{k}.onnx", "--data", f"data/export/field/f{k}",
                    "--split", "test", "--runs", RUNS, "--name", f"{name}-onnx-{a.runtime}", "--device", "0"]
            with open(log_dir / f"{kind}_f{k}_{a.runtime}.log", "w", encoding="utf-8") as f:
                rc = subprocess.call(args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
            m = metrics(f"{RUNS}/eval/*_{name}-onnx-{a.runtime}_field-f{k}_test_i1024")
            print(f"{kind} f{k} {a.runtime}: rc={rc}, mAP {m['ap']:.2f}" if m else f"{kind} f{k}: rc={rc}, chưa có số",
                  flush=True)


if __name__ == "__main__":
    main()
