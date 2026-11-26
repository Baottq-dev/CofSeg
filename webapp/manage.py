"""Lệnh quản trị của web (chạy từ gốc repo, env CoffeeSegApp):

  python -m webapp.manage add-user <tên> --role viewer|admin      (gõ mật khẩu khi được hỏi)
  python -m webapp.manage build-flights --owner <tên> [--only f4]  (dựng sẵn 7 lần bay của bộ dữ liệu)
  python -m webapp.manage demo-video                              (video dựng từ ảnh ruộng 4)
  python -m webapp.manage give-flights <từ tên> --to <tên> [--all] (chuyển lần bay dựng sẵn sang tài khoản khác)
  python -m webapp.manage del-user <tên>
  python -m webapp.manage rebuild-maps [--only <id>] [--rematch]              (dựng lại lớp tán + ảnh ghép theo tán từ kết quả đã có)

`build-flights` đi đúng đường xử lý của trang Tải lên (pipeline.run_flight), chỉ khác là ảnh đọc thẳng
từ data/export (không chép), và bản ghi lần bay thuộc tài khoản --owner.
"""

from __future__ import annotations

import argparse
import getpass
import json
import re
import secrets
import time
from pathlib import Path

from . import config as C
from . import db

FLIGHTS = {
    # tên: (ruộng, ngày bay, mẫu thư mục bay trong tên file export)
    "f1_2802": ("1", "2026-02-28", ["field_1__10__3__", "field_1__10__4__"]),
    "f1_0103": ("1", "2026-03-01", ["field_1__10__1__", "field_1__10__2__"]),
    "f2": ("2", "2026-03-01", ["field_2__"]),
    "f3": ("3", "2026-03-01", ["field_3__"]),
    "f4": ("4", "2026-03-01", ["field_4__"]),
    "f5": ("5", "2026-03-02", ["field_5__"]),
    "f6": ("6", "2026-03-02", ["field_6__"]),
}


def add_user(a):
    db.init()
    from . import auth

    pw = a.password or getpass.getpass("Password (at least 8 characters): ")
    auth.add_user(a.username, pw, a.role)
    print(f"user {a.username} ({a.role}) added")


def build_flights(a):
    db.init()
    from . import jobs
    from .pipeline import order_images, run_flight

    u = db.q("select * from users where username=?", (a.owner,), one=True)
    if not u:
        raise SystemExit(f"no user {a.owner}; add it first with add-user")
    only = set(a.only.split(",")) if a.only else set(FLIGHTS)
    log = C.REPO / "docs/10_web_trien_khai/ket_qua/log"
    for key, (field, date, pats) in FLIGHTS.items():
        if key not in only:
            continue
        src = C.REPO / f"data/export/field/f{field}/images/test"
        paths = [p for p in src.glob("*.jpg") if any(p.name.startswith(pt) for pt in pats)]
        paths = order_images(paths)
        fid = f"ds_{key}_" + secrets.token_hex(3)
        old = db.q("select id from flights where progress=?", (f"dataset {key}",))
        for o in old:
            jobs.delete_flight(o["id"])
        db.x("insert into flights (id, owner_id, field, flight_date, n_images, source, status, estimator, created, progress) "
             "values (?,?,?,?,?,?,?,?,?,?)", (fid, u["id"], field, date, len(paths), "dataset", "running", "hsv",
                                              time.time(), f"dataset {key}"))
        d = C.FLIGHTS / fid
        d.mkdir(parents=True, exist_ok=True)
        (d / "images.json").write_text(json.dumps({p.name: str(p) for p in paths}), encoding="utf-8")
        t0 = time.time()
        model = jobs.get_model(a.kind, int(field))
        last = [0.0]

        def say(step, fr, note=""):
            if time.time() - last[0] > 20 or fr >= 1.0:
                last[0] = time.time()
                print(f"  {key} {step} {fr:.0%} {note}", flush=True)

        r = run_flight(paths, d / "result", model, "hsv", say=say)
        s = r["summary"]
        s["timings"]["total_s"] = round(time.time() - t0, 1)
        (d / "result" / "summary.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
        for x in r["per_image"]:
            db.add_timing("image", x, fid)
        db.add_timing("flight", dict(n_images=len(paths), **s["timings"]), fid)
        small = {k: s[k] for k in ("n_trees", "coverage_mean", "level_pct", "cv", "quality")}
        db.x("update flights set status='done', finished=?, summary=?, model=? where id=?",
             (time.time(), json.dumps(small), model.label, fid))
        q = s["quality"]
        line = (f"{key}: {len(paths)} images, largest piece {q['largest_piece']}, {q['pieces']} pieces, "
                f"{s['edges']} pairs, imaged {q['pct_imaged_of_hull']}% of hull, placement error median "
                f"{q['placement_error']['all']['median_m']} m p90 {q['placement_error']['all']['p90_m']} m, "
                f"{s['n_trees']} trees, mean coverage {s['coverage_mean']}, {s['timings']}")
        print(line, flush=True)
        with open(log / "b5_build_flights.log", "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")


def del_user(a):
    db.init()
    u = db.q("select * from users where username=?", (a.username,), one=True)
    if not u:
        raise SystemExit(f"no user {a.username}")
    n = db.q("select count(*) as n from flights where owner_id=?", (u["id"],), one=True)["n"]
    if n:
        raise SystemExit(f"{a.username} still owns {n} flights; move them first with give-flights")
    db.x("delete from sessions where user_id=?", (u["id"],))
    db.x("delete from users where id=?", (u["id"],))
    print(f"user {a.username} deleted")


def give_flights(a):
    """Chuyển các lần bay dựng sẵn (hoặc mọi lần bay) của một tài khoản sang tài khoản khác."""
    db.init()
    src = db.q("select * from users where username=?", (a.src,), one=True)
    dst = db.q("select * from users where username=?", (a.to,), one=True)
    if not src or not dst:
        raise SystemExit("unknown user")
    sql = "update flights set owner_id=? where owner_id=?" + ("" if a.all else " and source='dataset'")
    db.x(sql, (dst["id"], src["id"]))
    print(f"flights of {a.src} moved to {a.to}")


def test_session(a):
    """Chỉ để thử giao diện trên máy: tạo phiên 1 giờ cho một tài khoản, ghi token vào storage/test_session.txt."""
    db.init()
    u = db.q("select * from users where username=?", (a.username,), one=True)
    if not u:
        raise SystemExit("unknown user")
    tok = secrets.token_urlsafe(32)
    db.x("insert into sessions (token, user_id, created, expires) values (?,?,?,?)", (tok, u["id"], time.time(), time.time() + 3600))
    (C.STORAGE / "test_session.txt").write_text(tok, encoding="utf-8")
    print("session written to storage/test_session.txt")


def demo_video(a):
    from .pipeline import order_images
    from .video import make_demo_video

    C.ensure_dirs()
    src = C.REPO / "data/export/field/f4/images/test"
    paths = order_images(list(src.glob("*.jpg")))
    out = make_demo_video(paths, C.DEMO_DIR / "field4_from_photos.mp4", fps=1.0)
    print(out, out.stat().st_size // 2 ** 20, "MB")


def rebuild_maps(a):
    """Dựng lại các lớp bản đồ của các lần bay đã xong (bù thị sai, gộp cây, đa giác tán, ảnh ghép, ô nhiều tầng) từ
    file kết quả và ảnh gốc; không chạy lại phân đoạn hay ghép cặp. Ảnh gốc lấy theo images.json, hoặc thư mục frames/
    với video. Cập nhật luôn bảng tóm tắt trong cơ sở dữ liệu."""
    from . import db
    from .mapping import crowns

    for d in sorted(p for p in C.FLIGHTS.iterdir() if (p / "result" / "placement.json").exists()):
        if a.only and d.name != a.only:
            continue
        names = list(json.loads((d / "result" / "placement.json").read_text(encoding="utf-8"))["M"])
        imgs = json.loads((d / "images.json").read_text(encoding="utf-8")) if (d / "images.json").exists() else {}
        paths = {n: Path(imgs[n]) if n in imgs else d / "frames" / n for n in names}
        missing = [n for n, q in paths.items() if not q.exists()]
        if missing:
            print(f"{d.name}: skipped, {len(missing)} source images missing (e.g. {missing[0]})")
            continue
        t = time.time()
        r = crowns.rebuild(d / "result", paths, rematch=a.rematch, assoc=a.assoc)
        s = json.loads((d / "result" / "summary.json").read_text(encoding="utf-8"))
        db.x("update flights set summary=? where id=?",
             (json.dumps({k: s[k] for k in ("n_trees", "coverage_mean", "level_pct", "cv", "quality")}), d.name))
        print(f"{d.name}: {r['largest']}/{r['images']} images in the largest of {r['pieces']} pieces"
              + (f" ({r['far_edges']} pairs across an altitude change)" if r['far_edges'] is not None else "")
              + f", k {r['k']:.2f}, {r['trees']} trees, mosaic {r['mosaic_px'][0]}x{r['mosaic_px'][1]}, "
              f"{r['tiles']} tiles, {time.time() - t:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add-user")
    p.add_argument("username")
    p.add_argument("--role", choices=["viewer", "admin"], default="viewer")
    p.add_argument("--password", default=None, help="chỉ dùng cho test; bình thường để trống và gõ khi được hỏi")
    p.set_defaults(fn=add_user)
    p = sub.add_parser("test-session")
    p.add_argument("username")
    p.set_defaults(fn=test_session)
    p = sub.add_parser("del-user")
    p.add_argument("username")
    p.set_defaults(fn=del_user)
    p = sub.add_parser("give-flights")
    p.add_argument("src")
    p.add_argument("--to", required=True)
    p.add_argument("--all", action="store_true")
    p.set_defaults(fn=give_flights)
    p = sub.add_parser("build-flights")
    p.add_argument("--owner", required=True)
    p.add_argument("--only", default="")
    p.add_argument("--kind", default="final")
    p.set_defaults(fn=build_flights)
    p = sub.add_parser("demo-video")
    p.set_defaults(fn=demo_video)
    p = sub.add_parser("rebuild-maps")
    p.add_argument("--only", default="")
    p.add_argument("--rematch", action="store_true", help="also re-check every image pair and re-place the images")
    p.add_argument("--assoc", choices=["position", "direct"], default=None,
                   help="how crowns are joined into trees; default: config.ASSOC (direct)")
    p.set_defaults(fn=rebuild_maps)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
