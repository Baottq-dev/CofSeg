"""Dựng trọn bản đồ một lần bay bằng đúng pipeline của web và đo thời gian, bộ nhớ, nhiệt độ, điện.

Gọi webapp.pipeline.run_flight như lệnh `python -m webapp.manage build-flights`: sắp ảnh theo giờ chụp, mô hình
cuối fold của ruộng, độ phủ hoa HSV, SIFT 20 000 điểm, chọn và kiểm cặp, đặt ảnh, gộp cây, các lớp bản đồ.
Không cần máy chủ web, không đụng tài khoản hay cơ sở dữ liệu. Bộ đệm SIFT là thư mục mới, trống, cho mỗi lần chạy
(đo đúng thời gian trích SIFT), và bị xoá ở cuối.

    python -m edge.bench_map --label jetson_map_f6_1 --flight f6 --device gpu
    python -m edge.bench_map --label pi_map_f4 --flight f4 --device cpu --sift-workers 2

Kết quả: runs/edge/<label>/ gồm result.json, monitor.csv (mẫu mỗi giây, ghi dần nên còn số nếu bị dừng vì hết RAM)
và result/ (bản đồ như web). Luật đọc: bản đồ phải nằm trong khoảng của 3 lần dựng trên laptop (19/11), nới thêm.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["YOLO_AUTOINSTALL"] = "False"
os.environ["YOLO_OFFLINE"] = "True"

from edge import sysmon as SM  # noqa: E402

FLIGHTS = {"f4": ("4", "field_4__"), "f6": ("6", "field_6__")}
# Luật đặt trước (kế hoạch 21/11, mục 7): khoảng của 3 lần dựng trên laptop ngày 19/11, nới thêm.
RULE = {
    "f4": dict(largest_piece_min=102, pieces_max=4, trees=(716, 809), pe_median_m=(0.342, 0.453), minutes_max=60),
    "f6": dict(largest_piece_min=31, pieces_max=8, trees=(669, 723), pe_median_m=(0.42, 0.52), minutes_max=None),
}


def check(flight: str, r: dict, total_s: float) -> dict:
    rule, bad = RULE[flight], []
    if r["largest_piece"] < rule["largest_piece_min"]:
        bad.append(f"mảnh lớn nhất {r['largest_piece']} < {rule['largest_piece_min']}")
    if r["pieces"] > rule["pieces_max"]:
        bad.append(f"số mảnh {r['pieces']} > {rule['pieces_max']}")
    if not rule["trees"][0] <= r["n_trees"] <= rule["trees"][1]:
        bad.append(f"số cây {r['n_trees']} ngoài {rule['trees']}")
    if not rule["pe_median_m"][0] <= r["pe_median_m"] <= rule["pe_median_m"][1]:
        bad.append(f"sai số trung vị {r['pe_median_m']:.3f} ngoài {rule['pe_median_m']}")
    if rule["minutes_max"] and total_s / 60 > rule["minutes_max"]:
        bad.append(f"{total_s / 60:.1f} phút > {rule['minutes_max']}")
    return dict(passed=not bad, reasons=bad)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--flight", required=True, choices=sorted(FLIGHTS))
    ap.add_argument("--device", choices=("cpu", "gpu"), required=True, help="nơi chạy mô hình tán; SIFT luôn ở CPU")
    ap.add_argument("--kind", default="final")
    ap.add_argument("--images", type=Path, default=None, help="mặc định data/export/field/f<ruộng>/images/test")
    ap.add_argument("--sift-workers", type=int, default=None, help="số luồng trích SIFT (web mặc định 6)")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/edge")
    a = ap.parse_args()

    field, prefix = FLIGHTS[a.flight]
    src = a.images or ROOT / f"data/export/field/f{field}/images/test"
    paths = [p for p in src.glob("*.jpg") if p.name.startswith(prefix)]
    if not paths:
        sys.exit(f"không có ảnh {prefix}* trong {src}")

    from webapp import pipeline
    from webapp.mapping import features as F
    from webapp.model import CrownModel

    paths = pipeline.order_images(paths)
    run_dir = a.out / a.label
    if (run_dir / "result").exists():
        sys.exit(f"{run_dir} đã có kết quả; đặt --label khác")
    cache = run_dir / "sift_cache"
    cache.mkdir(parents=True, exist_ok=True)
    pipeline.CACHE = cache
    if a.sift_workers:
        orig = F.extract_many
        F.extract_many = lambda ps, cd, workers=a.sift_workers, progress=None: orig(ps, cd, workers=workers,
                                                                                    progress=progress)
    mon = SM.Monitor(1.0, run_dir / "monitor.csv")
    mon.start()
    time.sleep(2)
    res = dict(label=a.label, flight=a.flight, field=field, kind=a.kind, n_images=len(paths), device=a.device,
               sift_workers=a.sift_workers or "mặc định của web (6)", time=time.strftime("%Y-%m-%d %H:%M:%S"),
               device_info=SM.device_info(), start=dict(temp_c=SM.temp_c(), throttled=SM.throttled()),
               sys_used_mb_at_start=mon.samples[-1].get("sys_used_mb"))
    print(json.dumps(res["device_info"], ensure_ascii=False, indent=1), flush=True)
    marks, t0 = [], time.time()

    def say(step, fr, note=""):
        if step == "stitch":  # pipeline báo "stitch" cho cả trích SIFT lẫn tìm, kiểm cặp: tách ra
            step = "stitch:sift" if str(note).startswith("SIFT") else "stitch:match"
        if step != mon.label:
            marks.append(dict(step=step, t=time.time()))
            mon.label = step
            print(f"[{time.time() - t0:7.0f} s] {step} {note}", flush=True)

    mon.label = "load"
    marks.append(dict(step="load", t=time.time()))
    model = CrownModel(a.kind, int(field), device="0" if a.device == "gpu" else "cpu")
    model.warmup()
    res["model"] = dict(label=model.label, file=model.path.name, conf=model.conf, provider=model.provider)
    err, s = None, None
    try:
        s = pipeline.run_flight(paths, run_dir / "result", model, "hsv", say=say)["summary"]
    except Exception as e:  # ghi lại, không nuốt lỗi
        err = f"{type(e).__name__}: {e}"
    t_end = time.time()
    time.sleep(2)
    mon.stop()
    total_s = t_end - t0
    bounds = [m["t"] for m in marks] + [t_end]
    res["steps"] = []
    for i, m in enumerate(marks):
        w = mon.window([(bounds[i], bounds[i + 1])])
        res["steps"].append(dict(step=m["step"], s=bounds[i + 1] - bounds[i], rss_mb_peak=w.get("rss_mb_peak"),
                                 sys_used_mb_peak=w.get("sys_used_mb_peak"), swap_used_mb_peak=w.get("swap_used_mb_peak"),
                                 proc_swap_mb_peak=w.get("proc_swap_mb_peak"), power_w_mean=w.get("power_w_mean"),
                                 temp_c_peak=w.get("temp_c_peak")))
    res.update(total_s=total_s, images_per_min=len(paths) / (total_s / 60), error=err,
               whole=mon.window([(t0, t_end)]), peak_rss_lifetime_mb=SM.peak_rss_lifetime_mb(),
               end=dict(temp_c=SM.temp_c(), throttled=SM.throttled()))
    npz = list(cache.glob("*.npz"))
    res["sift_cache"] = dict(files=len(npz), mb=round(sum(f.stat().st_size for f in npz) / 1024 ** 2, 1))
    shutil.rmtree(cache, ignore_errors=True)
    if s:
        q = s["quality"]
        res["map"] = dict(largest_piece=q["largest_piece"], pieces=q["pieces"], edges=s["edges"],
                          n_trees=s["n_trees"], pe_median_m=q["placement_error"]["all"]["median_m"],
                          pe_p90_m=q["placement_error"]["all"]["p90_m"], coverage_mean=s["coverage_mean"],
                          pairs_tried=s["timings"].get("pairs_tried"), timings=s["timings"])
        res["rule"] = check(a.flight, res["map"], total_s)
    (run_dir / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n== {a.flight}: {total_s:.0f} s ({total_s / 60:.1f} phút), {res['images_per_min']:.1f} ảnh/phút")
    if err:
        print("LỖI:", err)
    for st in res["steps"]:
        print(f"  {st['step']:<14} {st['s']:7.1f} s | RAM tiến trình đỉnh {st['rss_mb_peak'] or 0:6.0f} MB | "
              f"swap máy đỉnh {st['swap_used_mb_peak'] or 0:5.0f} MB")
    if s:
        m = res["map"]
        print(f"  mảnh lớn nhất {m['largest_piece']}, {m['pieces']} mảnh, {m['n_trees']} cây, sai số trung vị "
              f"{m['pe_median_m']:.3f} m, p90 {m['pe_p90_m']:.3f} m | luật: {res['rule']}")
    w = res["whole"]
    if w.get("energy_j"):
        print(f"  điện: {w['power_w_mean']:.1f} W trung bình ({w['power_scope']}), {w['energy_j'] / 3600:.2f} Wh cả lần dựng")
    print(f"Đã ghi {run_dir}")


if __name__ == "__main__":
    main()
