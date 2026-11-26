"""Đo tốc độ, FPS, bộ nhớ, tải và điện của ba mô hình tán theo đúng các bước của web.

Mỗi cấu hình (mô hình x cỡ ảnh): với từng ruộng k, nạp mô hình fold k, chạy một lượt trên ảnh đen (lượt lạnh;
với TensorRT là lúc dựng hoặc nạp engine), --warmup lượt khởi động, rồi mỗi ảnh một lượt: đọc ảnh 2560x1440,
tiền xử lý, mạng, NMS + phóng mặt nạ, lấy đa giác tán, độ phủ hoa HSV. Ảnh: --per-field ảnh mỗi ruộng, chia đều
theo tên file (thứ tự chụp), 20 ảnh mỗi ruộng là bộ 120 ảnh đã đo trên Raspberry Pi ngày 18/11.

Chạy từ gốc repo (hoặc gốc gói chép sang thiết bị, cùng bố cục):
    python -m edge.bench_infer --label jetson_gpu_ort --device gpu --runtime ort
    python -m edge.bench_infer --label jetson_trt16_build --device gpu --runtime trt16 --sizes 1024 --engines-only
    python -m edge.bench_infer --label jetson_gpu_trt16 --device gpu --runtime trt16 --sizes 1024
    python -m edge.bench_infer --label jetson_cpu --device cpu
    python -m edge.bench_infer --label jetson_sustain --device gpu --kinds final --sizes 1024 --sustain-min 10 --skip-configs

Kết quả: runs/edge/<label>/result.json (ghi dần sau mỗi cấu hình), polys_<mô hình>_<cỡ>.json (đa giác tán để
kiểm tương đương, chỉ ở cỡ trong --save-polys), monitor.csv (mẫu tài nguyên mỗi 0,5 s).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Đặt trước mọi lần nạp Ultralytics: không để nó tự gọi pip hay tải gì về.
os.environ["YOLO_AUTOINSTALL"] = "False"
os.environ["YOLO_OFFLINE"] = "True"

from edge import runtime as RT  # noqa: E402
from edge import sysmon as SM  # noqa: E402

FIELDS = range(1, 7)
KINDS = ("final", "yolo26n", "base")
STEPS = ["read_ms", "preprocess_ms", "model_ms", "nms_ms", "mask_post_ms", "flower_ms", "total_ms"]
STEP_LABEL = dict(read_ms="Đọc ảnh", preprocess_ms="Tiền xử lý", model_ms="Mạng", nms_ms="NMS + phóng mặt nạ",
                  mask_post_ms="Lấy đa giác", flower_ms="Độ phủ hoa", total_ms="Cả lượt")


def pick_images(root: Path, per_field: int) -> dict[int, list[Path]]:
    """Mỗi ruộng: per_field ảnh cách đều theo thứ tự tên file, như phép đo trên Pi."""
    out = {}
    for k in FIELDS:
        allimg = sorted((root / f"data/export/field/f{k}/images/test").glob("*.jpg"))
        if not allimg:
            sys.exit(f"thiếu ảnh ruộng {k} trong {root}/data/export/field/f{k}/images/test")
        if per_field >= len(allimg):
            out[k] = allimg
        else:
            idx = [round(i * (len(allimg) - 1) / (per_field - 1)) if per_field > 1 else 0 for i in range(per_field)]
            out[k] = [allimg[i] for i in idx]
    return out


def stats(xs: list[float]) -> dict:
    s = sorted(xs)

    def q(p):
        return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]

    return dict(n=len(s), mean=statistics.fmean(s), std=statistics.pstdev(s) if len(s) > 1 else 0.0,
                median=statistics.median(s), p95=q(0.95), p99=q(0.99), min=s[0], max=s[-1])


def summarize(rows: list[dict]) -> dict:
    out = {k: stats([r[k] for r in rows]) for k in STEPS + ["n_crowns"] if any(k in r for r in rows)}
    out["fps_model"] = 1000 / out["model_ms"]["mean"]
    out["fps_total"] = 1000 / out["total_ms"]["mean"]
    return out


def validity(win: dict, before: dict, after: dict) -> dict:
    """Luật hợp lệ đặt trước: xung không tụt (Jetson), cờ hãm xung 0x0 (Pi), swap của máy không tăng."""
    reasons = []
    if SM.IS_JETSON:
        for k in ("cpu_mhz", "gpu_mhz"):
            lo, hi = win.get(k + "_lowest"), win.get(k + "_highest")
            if lo is not None and hi and lo < 0.98 * hi:
                reasons.append(f"{k} tụt {hi:.0f} -> {lo:.0f}")
    if SM.IS_PI and (before.get("throttled") != "0x0" or after.get("throttled") != "0x0"):
        reasons.append(f"hãm xung {before.get('throttled')} -> {after.get('throttled')}")
    if (win.get("swap_used_mb_delta") or 0) > 1:
        reasons.append(f"swap tăng {win['swap_used_mb_delta']:.0f} MB")
    return dict(valid=not reasons, reasons=reasons)


def state() -> dict:
    return dict(temp_c=SM.temp_c(), throttled=SM.throttled(), power_mode=SM.jetson_power_mode() if SM.IS_JETSON else None)


def run_config(kind: str, size: int, sel: dict, a, mon: SM.Monitor, base_sys: float | None, out_dir: Path) -> dict:
    import cv2

    import webapp.model as WM
    from webapp import flower as FL

    waited = SM.wait_cool(a.cool, a.cool_timeout)
    WM.IMGSZ = size  # CrownModel.predict đọc IMGSZ của module lúc gọi
    est = FL.HSVEstimator()
    dev = "0" if a.device == "gpu" else "cpu"
    cuda = a.device == "gpu"
    if cuda:
        import torch

        torch.cuda.reset_peak_memory_stats()
    before = state()
    mon.label = f"{kind}_{size}"
    t_cfg0 = time.time()
    rows, img_spans, per_field_load, polys = [], [], {}, {}
    for k in FIELDS:
        t = time.perf_counter()
        m = WM.CrownModel(kind, k, device=dev, allow_unchecked=True)  # ruộng k dùng fold k
        t_load = time.perf_counter() - t
        t = time.perf_counter()
        m.warmup()  # lượt lạnh trên ảnh đen 2560x1440; TensorRT dựng hoặc nạp engine ở đây
        t_first = time.perf_counter() - t
        import torch

        per_field_load[k] = dict(load_s=t_load, first_s=t_first, provider=m.provider, conf=m.conf,
                                 onnx_mb=m.path.stat().st_size / 1024 ** 2, torch_threads=torch.get_num_threads())
        img = cv2.imread(str(sel[k][0]))
        for _ in range(a.warmup):
            m.predict(img)
        t_span0 = time.time()
        for i, p in enumerate(sel[k]):
            t0 = time.perf_counter()
            img = cv2.imread(str(p))
            t_read = (time.perf_counter() - t0) * 1000
            crowns = m.predict(img)
            t1 = time.perf_counter()
            for c in crowns:
                est.counts(img, c.poly)
            t2 = time.perf_counter()
            rows.append(dict(field=k, image=p.name, read_ms=t_read, flower_ms=(t2 - t1) * 1000,
                             total_ms=(t2 - t0) * 1000, n_crowns=len(crowns), **m.timings))
            if size in a.save_polys:
                polys[p.name] = [[round(c.score, 4), c.poly.round(1).tolist()] for c in crowns]
            if a.verbose:
                print(f"  {kind} {size}px R{k} {i + 1}/{len(sel[k])}: {rows[-1]['total_ms']:.0f} ms "
                      f"(mạng {m.timings.get('model_ms', 0):.0f}), {len(crowns)} tán", flush=True)
        img_spans.append((t_span0, time.time()))
        del m
        gc.collect()
    t_cfg1 = time.time()
    after = state()
    time.sleep(mon.interval * 2)  # để mẫu cuối của cấu hình vào bộ lấy mẫu
    n = len(rows)
    win_all = mon.window([(t_cfg0, t_cfg1)])
    win_img = mon.window(img_spans, n_items=n)
    mem = dict(rss_mb_peak=win_all.get("rss_mb_peak"), rss_mb_peak_lifetime=SM.peak_rss_lifetime_mb(),
               sys_used_mb_peak=win_all.get("sys_used_mb_peak"),
               sys_used_mb_above_start=(win_all["sys_used_mb_peak"] - base_sys)
               if base_sys is not None and win_all.get("sys_used_mb_peak") is not None else None,
               gpu_mem_mb_peak=win_all.get("gpu_mem_mb_peak"), gpu_mem_mb_delta=win_all.get("gpu_mem_mb_delta"),
               swap_used_mb_delta=win_all.get("swap_used_mb_delta"), proc_swap_mb_peak=win_all.get("proc_swap_mb_peak"))
    if cuda:
        import torch

        mem["torch_cuda_mb_peak"] = torch.cuda.max_memory_allocated() / 1024 ** 2
    load = dict(per_field=per_field_load, load_s=stats([v["load_s"] for v in per_field_load.values()]),
                first_s=stats([v["first_s"] for v in per_field_load.values()]))
    engines = RT.engine_files(a.trt_cache, a.runtime)
    if engines:
        load["engines"] = dict(n=len(engines), mb=[round(e.stat().st_size / 1024 ** 2, 1) for e in engines])
    if polys:
        (out_dir / f"polys_{kind}_{size}.json").write_text(json.dumps(polys), encoding="utf-8")
    pf = {k: dict(**{s: stats([r[s] for r in rows if r["field"] == k]) for s in ("model_ms", "total_ms", "n_crowns")})
          for k in FIELDS}
    return dict(kind=kind, size=size, runtime=a.runtime, device=a.device, n_images=n, cool_wait_s=waited,
                before=before, after=after, load=load, summary=summarize(rows), per_field=pf, memory=mem,
                load_and_power=dict(all=win_all, images=win_img), validity=validity(win_all, before, after), rows=rows)


def build_engines(kinds: list[str], sizes: list[int], a, mon: SM.Monitor) -> list[dict]:
    """Lượt riêng chỉ dựng engine TensorRT (nạp mô hình + một lượt trên ảnh đen) và ghi thời gian, RAM lúc dựng.

    Tách khỏi lượt đo vì lúc dựng, bộ dựng TensorRT giữ nhiều RAM (khoảng 5 GB trên laptop). Lượt đo chạy sau,
    trong một tiến trình mới, nạp engine từ cache.
    """
    import webapp.model as WM

    out = []
    for kind in kinds:
        for size in sizes:
            WM.IMGSZ = size
            for k in FIELDS:
                mon.label = f"build_{kind}_{size}_f{k}"
                t0 = time.time()
                m = WM.CrownModel(kind, k, device="0", allow_unchecked=True)
                m.warmup()
                t1 = time.time()
                time.sleep(mon.interval * 2)
                w = mon.window([(t0, t1)])
                out.append(dict(kind=kind, size=size, field=k, build_s=t1 - t0, provider=m.provider,
                                rss_mb_peak=w.get("rss_mb_peak"), sys_used_mb_peak=w.get("sys_used_mb_peak"),
                                swap_used_mb_peak=w.get("swap_used_mb_peak")))
                print(f"  engine {kind} {size}px fold {k}: {t1 - t0:.0f} s, RAM tiến trình đỉnh "
                      f"{w.get('rss_mb_peak') or 0:.0f} MB", flush=True)
                del m
                gc.collect()
    return out


def run_sustain(minutes: float, sel: dict, a, mon: SM.Monitor) -> dict:
    """Mô hình cuối, fold 4, 1024, chạy vòng trên 20 ảnh của ruộng 4 trong `minutes` phút; số theo từng phút."""
    import cv2

    import webapp.model as WM
    from webapp import flower as FL

    SM.wait_cool(a.cool, a.cool_timeout)
    WM.IMGSZ = 1024
    est = FL.HSVEstimator()
    m = WM.CrownModel("final", 4, device="0" if a.device == "gpu" else "cpu", allow_unchecked=True)
    m.warmup()
    imgs = [cv2.imread(str(p)) for p in sel[4]]
    mon.label = "sustain"
    t_end = time.time() + minutes * 60
    per_min, i = [], 0
    while time.time() < t_end:
        t_m0, n_m, ms = time.time(), 0, []
        while time.time() < min(t_m0 + 60, t_end):
            t0 = time.perf_counter()
            img = imgs[i % len(imgs)]
            for c in m.predict(img):
                est.counts(img, c.poly)
            ms.append((time.perf_counter() - t0) * 1000)
            i, n_m = i + 1, n_m + 1
        w = mon.window([(t_m0, time.time())], n_items=n_m)
        per_min.append(dict(minute=len(per_min) + 1, images=n_m, fps=n_m / (time.time() - t_m0),
                            ms_median=statistics.median(ms), temp_c_peak=w.get("temp_c_peak"),
                            gpu_temp_c_peak=w.get("gpu_temp_c_peak"), cpu_mhz_lowest=w.get("cpu_mhz_lowest"),
                            gpu_mhz_lowest=w.get("gpu_mhz_lowest"), power_w_mean=w.get("power_w_mean")))
        print(f"  phút {per_min[-1]['minute']}: {per_min[-1]['fps']:.2f} FPS, {per_min[-1]['temp_c_peak']} °C", flush=True)
    return dict(kind="final", fold=4, size=1024, minutes=minutes, note="đọc ảnh từ RAM, không tính đọc file",
                per_minute=per_min)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True, help="tên lượt, vd jetson_gpu_ort; kết quả ở runs/edge/<label>/")
    ap.add_argument("--device", choices=("cpu", "gpu"), required=True)
    ap.add_argument("--runtime", choices=RT.RUNTIMES, default="ort", help="ort (mặc định), trt32, trt16")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--sizes", default="1024,896,768,640")
    ap.add_argument("--per-field", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2, help="lượt khởi động mỗi lần nạp mô hình")
    ap.add_argument("--save-polys", default="1024", help="các cỡ ảnh lưu đa giác tán để kiểm tương đương")
    ap.add_argument("--sustain-min", type=float, default=0, help="chạy bền: số phút (mô hình cuối, 1024)")
    ap.add_argument("--skip-configs", action="store_true", help="chỉ chạy bền, bỏ các cấu hình")
    ap.add_argument("--engines-only", action="store_true",
                    help="TensorRT: chỉ dựng engine vào --trt-cache, ghi thời gian và RAM lúc dựng, rồi dừng")
    ap.add_argument("--cool", type=float, default=60.0, help="chờ nhiệt độ dưới mức này trước mỗi cấu hình (Linux)")
    ap.add_argument("--cool-timeout", type=float, default=600.0)
    ap.add_argument("--trt-cache", type=Path, default=ROOT / "runs/edge/trt_cache")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/edge")
    ap.add_argument("--verbose", action="store_true", help="in từng ảnh")
    a = ap.parse_args()
    a.save_polys = {int(s) for s in a.save_polys.split(",") if s.strip()}
    if a.runtime != "ort" and a.device != "gpu":
        sys.exit("TensorRT cần --device gpu")

    RT.use(a.runtime, a.trt_cache)
    out_dir = a.out / a.label
    out_dir.mkdir(parents=True, exist_ok=True)
    sel = pick_images(ROOT, a.per_field)
    kinds = [k.strip() for k in a.kinds.split(",") if k.strip()]
    sizes = [int(s) for s in a.sizes.split(",") if s.strip()]

    mon = SM.Monitor(0.5, out_dir / "monitor.csv")
    mon.start()
    time.sleep(1.5)
    base_sys = mon.samples[-1].get("sys_used_mb") if mon.samples else None
    res = dict(label=a.label, time=time.strftime("%Y-%m-%d %H:%M:%S"),
               args={k: (str(v) if isinstance(v, (Path, set)) else v) for k, v in vars(a).items()},
               device=SM.device_info(), start=state(), sys_used_mb_at_start=base_sys,
               images={k: [p.name for p in v] for k, v in sel.items()}, configs=[])
    print(json.dumps(res["device"], ensure_ascii=False, indent=1), flush=True)
    out = out_dir / "result.json"
    try:
        if a.engines_only:
            if a.runtime == "ort":
                sys.exit("--engines-only chỉ dùng với trt32 hoặc trt16")
            res["engine_build"] = build_engines(kinds, sizes, a, mon)
            a.skip_configs = True
        for kind in ([] if a.skip_configs else kinds):
            for size in sizes:
                print(f"\n== {kind} {size}px, {a.device}/{a.runtime}: {sum(len(v) for v in sel.values())} ảnh", flush=True)
                c = run_config(kind, size, sel, a, mon, base_sys, out_dir)
                res["configs"].append(c)
                s = c["summary"]
                print(f"   mạng {s['model_ms']['median']:.1f} ms ({s['fps_model']:.1f} FPS) | cả lượt "
                      f"{s['total_ms']['median']:.0f} ms ({s['fps_total']:.2f} FPS) | RAM tiến trình đỉnh "
                      f"{c['memory']['rss_mb_peak'] or 0:.0f} MB | hợp lệ: {c['validity']}", flush=True)
                out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        if a.sustain_min > 0:
            print(f"\n== chạy bền {a.sustain_min:g} phút", flush=True)
            res["sustain"] = run_sustain(a.sustain_min, sel, a, mon)
    finally:
        mon.stop()
        res["end"] = state()
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n== Tóm tắt (trung vị / p95 ms; FPS theo trung bình)")
    for c in res["configs"]:
        s, w = c["summary"], c["load_and_power"]["images"]
        pw = f" | {w['power_w_mean']:.1f} W ({w.get('power_scope')}), {w.get('energy_j_per_item', 0):.2f} J/ảnh" \
            if w.get("power_w_mean") else ""
        print(f"{c['kind']:>8} {c['size']:>5} | mạng {s['model_ms']['median']:7.1f} / {s['model_ms']['p95']:7.1f} "
              f"({s['fps_model']:6.1f} FPS) | cả lượt {s['total_ms']['median']:7.0f} / {s['total_ms']['p95']:7.0f} "
              f"({s['fps_total']:5.2f} FPS){pw}")
    print(f"\nĐã ghi {out}")


if __name__ == "__main__":
    main()
