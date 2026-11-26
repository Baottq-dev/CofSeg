"""Quy trình mô hình của web (Chương V, mục Scalability and Maintenance): xuất ONNX, chấm lại, ghi danh mục.

Ba loại mô hình x 6 fold, seed 0:
  final  - mô hình cuối (trò 0,25 + chắt lọc ba thầy + AG1), runs/distill_seed0
  base   - mô hình gốc YOLO26s-seg, runs/train_2 (chấm runs/eval_2)
  yolo26n- YOLO26n-seg, runs/cu130_runs_seed0

Chạy từ gốc repo:
  1. env cofseg (torch của lúc train), CPU:   python -m webapp.tools.export_models export
  2. env CoffeeSegApp (ONNX Runtime GPU):     python -m webapp.tools.export_models score
  3. env nào cũng được:                         python -m webapp.tools.export_models catalogue

Bước 1 chép best.pt vào webapp/models/_tmp/ rồi xuất ở đó, nên không ghi gì vào runs/.
Xuất với `nms` mặc định (None): nhánh một-nhiều, NMS 0,7 chạy ngoài đồ thị như lúc chấm benchmark.
Bước 2 chấm file ONNX trên ruộng thử của fold bằng đúng bộ chấm, ghi vào runs/webapp_onnx/eval/.
Bước 3 so mAP@0.5:0.95 với bản PyTorch; bản nào tụt quá MARGIN thì đánh dấu không dùng.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "webapp" / "models"
MARGIN = 0.5  # điểm mAP@0.5:0.95, chốt trong kế hoạch trước khi chấm

KINDS = {
    "final": dict(
        label="Final model (student 0.25 + KD + AG1)",
        train="runs/distill_seed0/train/*_tro-seg-kd-w0.25-ag1_field-f{k}_i1024b16e100",
        eval="runs/distill_seed0/eval/*_tro-seg-kd-w0.25-ag1_field-f{k}_test_i1024",
        val="runs/distill_seed0/eval/*_tro-seg-kd-w0.25-ag1_field-f{k}_val_i1024",
        scorer="distill/evaluate.py",
        config="distill/configs/eval/tro-025-kd-ag1.yaml",
    ),
    "base": dict(
        label="Base model YOLO26s-seg",
        train="runs/train_2/*_yolo26s-seg_field-f{k}_i1024b16e100",
        eval="runs/eval_2/*_yolo26s-seg_field-f{k}_test_i1024",
        val="runs/webapp_val/eval/*_yolo26s-seg_field-f{k}_val_i1024",
        scorer="benchmark/yolo/evaluate.py",
        config="benchmark/yolo/configs/eval/yolo26s.yaml",
    ),
    "yolo26n": dict(
        label="YOLO26n-seg",
        train="runs/cu130_runs_seed0/train/*_yolo26n-seg_field-f{k}_i1024b16e100",
        eval="runs/cu130_runs_seed0/eval/*_yolo26n-seg_field-f{k}_test_i1024",
        val="runs/webapp_val/eval/*_yolo26n-seg_field-f{k}_val_i1024",
        scorer="benchmark/yolo/evaluate.py",
        config="benchmark/yolo/configs/eval/yolo26n.yaml",
    ),
}
FOLDS = range(1, 7)


def one(pattern: str) -> Path:
    hits = sorted(glob.glob(str(ROOT / pattern)))
    if not hits:
        raise SystemExit(f"không thấy {pattern}")
    return Path(hits[-1])  # lượt mới nhất nếu có nhiều


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def onnx_path(kind: str, k: int) -> Path:
    return MODELS / f"{kind}_f{k}.onnx"


def cost(pt: Path) -> tuple[int, float]:
    """Tham số sau fuse và GFLOPs = 2 x MACs (thop) ở đầu vào 1x3x576x1024, đúng cách đo của báo cáo
    (docs/5_cai_tien/11_nghien_cuu_q1/11_ket_qua_dot5/scripts/thu_ket_qua.py, hàm chi_phi)."""
    import copy

    import thop
    import torch

    c = torch.load(pt, map_location="cpu", weights_only=False)
    m = copy.deepcopy(c.get("ema") or c.get("model")).float().eval().fuse()
    n = sum(x.numel() for x in m.parameters())
    with torch.no_grad():
        macs = thop.profile(m, inputs=(torch.zeros(1, 3, 576, 1024),), verbose=False)[0]
    return n, 2 * macs / 1e9


def cmd_export(kinds: list[str]) -> None:
    sys.path.insert(0, str(ROOT))
    import distill  # noqa: F401
    import distill.student  # noqa: F401  lớp của trò phải nạp được trước khi đọc checkpoint
    from ultralytics import YOLO

    tmp = MODELS / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    fi = MODELS / "export_info.json"
    info = json.loads(fi.read_text(encoding="utf-8")) if fi.exists() else {}
    for kind in kinds:
        for k in FOLDS:
            run = one(KINDS[kind]["train"].format(k=k))
            src = run / "weights" / "best.pt"
            pt = tmp / f"{kind}_f{k}.pt"
            shutil.copy2(src, pt)
            params, gfl = cost(pt)
            m = YOLO(str(pt))
            out = m.export(format="onnx", imgsz=1024, dynamic=True, simplify=True, device="cpu", batch=1)
            dst = onnx_path(kind, k)
            shutil.move(out, dst)
            pt.unlink()
            env = json.loads((run / "env.json").read_text(encoding="utf-8"))
            info[f"{kind}_f{k}"] = dict(
                kind=kind, fold=k, train_run=str(run.relative_to(ROOT)).replace("\\", "/"),
                train_date=env.get("time"), train_commit=env.get("git_commit"),
                params=params, gflops=round(gfl, 2), cost_method="fused, thop 2 x MACs at 1x3x576x1024 (as in the report)",
                onnx=dst.name, onnx_sha256=sha256(dst), pt_sha256=sha256(src),
                exported=dt.datetime.now().isoformat(timespec="seconds"),
            )
            print(f"{kind}_f{k}: {params/1e6:.2f} M params, {gfl:.2f} GFLOPs -> {dst.name}", flush=True)
            (MODELS / "export_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    tmp.rmdir()


def cmd_score(kinds: list[str]) -> None:
    py = sys.executable
    env = dict(os.environ, PYTHONIOENCODING="utf-8", YOLO_AUTOINSTALL="False")
    log = ROOT / "docs/10_web_trien_khai/ket_qua/log"
    log.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        spec = KINDS[kind]
        for k in FOLDS:
            name = Path(spec["config"]).stem
            name = {"tro-025-kd-ag1": "tro-seg-kd-w0.25-ag1", "yolo26s": "yolo26s-seg", "yolo26n": "yolo26n-seg"}[name] + "-onnx"
            args = [py, spec["scorer"], "--config", spec["config"], "--weights", str(onnx_path(kind, k)),
                    "--data", f"data/export/field/f{k}", "--split", "test", "--runs", "runs/webapp_onnx",
                    "--name", name, "--device", "0"]
            with open(log / f"b1_onnx_{kind}_f{k}.log", "w", encoding="utf-8") as f:
                rc = subprocess.call(args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
            print(f"{kind}_f{k}: rc={rc}", flush=True)


def _metrics(d: Path) -> dict:
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    return m


def _ap(m: dict) -> tuple[float, float]:
    """mask mAP@0.5:0.95 và mAP@75 (thang 0-100) từ khối `coco` của metrics.json (cùng số với coco_metrics.json)."""
    c = m["coco"]["mask"]
    return float(c["AP"]) * 100, float(c["AP75"]) * 100


def cmd_catalogue() -> None:
    info = json.loads((MODELS / "export_info.json").read_text(encoding="utf-8"))
    cat = {"margin_map": MARGIN, "created": dt.datetime.now().isoformat(timespec="seconds"), "models": []}
    rows = ["| Mô hình | Fold | mAP@0.5:0.95 PyTorch | ONNX | Chênh | mAP@75 PyTorch | ONNX | Ngưỡng điểm (val, F1 lớn nhất) | Dùng |",
            "|---|---|---|---|---|---|---|---|---|"]
    for key, it in info.items():
        kind, k = it["kind"], it["fold"]
        spec = KINDS[kind]
        pt_ap, pt_75 = _ap(_metrics(one(spec["eval"].format(k=k))))
        name = {"final": "tro-seg-kd-w0.25-ag1", "base": "yolo26s-seg", "yolo26n": "yolo26n-seg"}[kind] + "-onnx"
        try:
            ox = one(f"runs/webapp_onnx/eval/*_{name}_field-f{k}_test_i1024")
            ox_ap, ox_75 = _ap(_metrics(ox))
        except (SystemExit, FileNotFoundError, KeyError):
            ox, ox_ap, ox_75 = None, float("nan"), float("nan")  # chưa chấm bản ONNX: chưa dùng được
        try:
            vm = _metrics(one(spec["val"].format(k=k)))
            thr, thr_src = float(vm["summary"]["pr_best_f1"]["conf"]), "val split, max F1"
        except SystemExit:
            # chưa chấm split val: tạm dùng ngưỡng của ruộng thử và đánh dấu không dùng được để dựng bản đồ
            tm = _metrics(one(spec["eval"].format(k=k)))
            thr, thr_src = float(tm["summary"]["pr_best_f1"]["conf"]), "test field (provisional, not usable)"
        ok = bool(ox is not None and (pt_ap - ox_ap) <= MARGIN and thr_src.startswith("val"))
        cat["models"].append(dict(it, label=spec["label"], map_pt=round(pt_ap, 2), map_onnx=None if ox is None else round(ox_ap, 2),
                                  map75_pt=round(pt_75, 2), map75_onnx=None if ox is None else round(ox_75, 2), score_threshold=round(thr, 4),
                                  threshold_source=thr_src,
                                  onnx_eval=str(ox.relative_to(ROOT)).replace("\\", "/") if ox else None,
                                  onnx_checked=ox is not None, usable=ok))
        rows.append(f"| {spec['label']} | {k} | {pt_ap:.2f} | {ox_ap:.2f} | {ox_ap - pt_ap:+.2f} | {pt_75:.2f} | {ox_75:.2f} | {thr:.4f} | {'có' if ok else ('KHÔNG' if ox else 'chưa chấm')} |")
    (MODELS / "catalogue.json").write_text(json.dumps(cat, indent=1, ensure_ascii=False), encoding="utf-8")
    out = ROOT / "docs/10_web_trien_khai/ket_qua/onnx_kiem_map.md"
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["export", "score", "catalogue"])
    ap.add_argument("--kinds", default="final,base,yolo26n")
    ap.add_argument("--folds", default="1,2,3,4,5,6")
    a = ap.parse_args()
    FOLDS = [int(x) for x in a.folds.split(",")]
    ks = a.kinds.split(",")
    {"export": lambda: cmd_export(ks), "score": lambda: cmd_score(ks), "catalogue": cmd_catalogue}[a.step]()
