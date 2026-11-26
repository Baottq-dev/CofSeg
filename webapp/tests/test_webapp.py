"""Test của web: kiểm file tải lên, đăng nhập và vai trò, quyền theo chủ lần bay, chặn IP ngoài LAN,
luật gộp cây, công thức ô lưới, bốn mức hoa, sắp ảnh theo giờ chụp DJI.

    python -m pytest webapp/tests -q        (env CoffeeSegApp, từ gốc repo)
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("COFSEG_STORAGE", str(tmp_path / "storage"))
    import importlib

    from webapp import config

    importlib.reload(config)
    from webapp import auth, db, uploads

    for m in (db, auth, uploads):
        importlib.reload(m)
    db.init()
    return dict(config=config, db=db, auth=auth, uploads=uploads, tmp=tmp_path)


def _jpg(p: Path, size=(64, 48)):
    Image.new("RGB", size, (90, 140, 60)).save(p, "JPEG")
    return p


# ---------------- kiểm file
def test_accepts_images_and_random_names(env):
    up, tmp = env["uploads"], env["tmp"]
    a = _jpg(tmp / "a.tmp")
    acc = up.accept([("DJI_20260301163538_0305_D.jpg", a)], tmp / "out")
    assert len(acc.images) == 1
    assert "DJI_20260301163538" not in acc.images[0].name  # tên lưu ngẫu nhiên
    assert acc.sort_name[acc.images[0]] == "DJI_20260301163538_0305"


def test_rejects_fake_extension_and_broken_image(env):
    up, tmp = env["uploads"], env["tmp"]
    fake = tmp / "x.tmp"
    fake.write_bytes(b"MZ\x90\x00 not an image")
    acc = up.accept([("evil.jpg", fake)], tmp / "out")
    assert not acc.images and acc.rejected
    exe = tmp / "y.tmp"
    exe.write_bytes(b"#!/bin/sh")
    acc = up.accept([("run.sh", exe)], tmp / "out2")
    assert not acc.images and "type not accepted" in acc.rejected[0]


def _zip(p: Path, entries: dict[str, bytes]):
    with zipfile.ZipFile(p, "w") as z:
        for n, b in entries.items():
            z.writestr(n, b)
    return p


def _jpg_bytes():
    b = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 200, 10)).save(b, "JPEG")
    return b.getvalue()


def test_zip_slip_rejected(env):
    up, tmp = env["uploads"], env["tmp"]
    z = _zip(tmp / "z.tmp", {"../../evil.jpg": _jpg_bytes()})
    with pytest.raises(up.UploadError, match="unsafe path"):
        up.accept([("f.zip", z)], tmp / "out")
    z = _zip(tmp / "z2.tmp", {"C:/Windows/evil.jpg": _jpg_bytes()})
    with pytest.raises(up.UploadError, match="unsafe path"):
        up.accept([("f.zip", z)], tmp / "out2")
    assert not (tmp / "evil.jpg").exists()


def test_zip_too_many_files(env, monkeypatch):
    up, tmp, C = env["uploads"], env["tmp"], env["config"]
    monkeypatch.setattr(C, "MAX_ZIP_FILES", 3)
    z = _zip(tmp / "z.tmp", {f"{i}.jpg": _jpg_bytes() for i in range(5)})
    with pytest.raises(up.UploadError, match="too many files"):
        up.accept([("f.zip", z)], tmp / "out")


def test_zip_images_extracted_inside(env):
    up, tmp = env["uploads"], env["tmp"]
    z = _zip(tmp / "z.tmp", {"flight/DJI_20260301163538_0305_D.jpg": _jpg_bytes(), "flight/readme.txt": b"hi"})
    acc = up.accept([("f.zip", z)], tmp / "out")
    assert len(acc.images) == 1 and acc.images[0].parent == tmp / "out"
    assert any("not an image" in r for r in acc.rejected)


def test_image_too_many_pixels(env, monkeypatch):
    up, tmp, C = env["uploads"], env["tmp"], env["config"]
    monkeypatch.setattr(C, "MAX_IMAGE_PIXELS", 1000)
    acc = up.accept([("big.jpg", _jpg(tmp / "b.tmp", (100, 100)))], tmp / "out")
    assert not acc.images and "too many pixels" in acc.rejected[0]


# ---------------- tài khoản, vai trò, quyền
def test_password_hashed_with_salt(env):
    auth, db = env["auth"], env["db"]
    auth.add_user("alice", "correct horse", "viewer")
    auth.add_user("bob", "correct horse", "viewer")
    a, b = (db.q("select * from users where username=?", (u,), one=True) for u in ("alice", "bob"))
    assert a["pw_hash"] != b["pw_hash"] and "correct" not in a["pw_hash"]
    assert auth.login("alice", "correct horse") and not auth.login("alice", "wrong")


def _client(env):
    import importlib

    from fastapi.testclient import TestClient

    from webapp import jobs, realtime, server

    importlib.reload(jobs)
    importlib.reload(realtime)
    importlib.reload(server)
    server.app.router.on_startup.clear()
    return TestClient(server.app)


def test_roles_and_flight_access(env):
    auth, db = env["auth"], env["db"]
    auth.add_user("viewer1", "password1", "viewer")
    auth.add_user("viewer2", "password2", "viewer")
    auth.add_user("admin1", "password3", "admin")
    c = _client(env)
    assert c.get("/api/me").status_code == 401
    assert c.post("/api/login", json={"username": "viewer1", "password": "nope"}).status_code == 401
    r = c.post("/api/login", json={"username": "viewer1", "password": "password1"})
    assert r.status_code == 200 and "httponly" in r.headers["set-cookie"].lower()
    assert c.get("/api/system").status_code == 403  # trang Hệ thống chỉ quản trị
    v1 = db.q("select id from users where username='viewer1'", one=True)["id"]
    v2 = db.q("select id from users where username='viewer2'", one=True)["id"]
    db.x("insert into flights (id, owner_id, field, source, status, created) values ('f_v2', ?, '4', 'images', 'done', 0)", (v2,))
    db.x("insert into flights (id, owner_id, field, source, status, created) values ('f_v1', ?, '4', 'images', 'done', 0)", (v1,))
    assert c.get("/api/flights/f_v2").status_code == 404  # lần bay của người khác
    assert [f["id"] for f in c.get("/api/flights").json()] == ["f_v1"]
    c2 = _client(env)
    c2.post("/api/login", json={"username": "admin1", "password": "password3"})
    assert c2.get("/api/flights/f_v2").status_code in (200, 500)  # quản trị xem được (thư mục kết quả rỗng ở test)
    assert len(c2.get("/api/flights").json()) == 2
    # trang Hệ thống của quản trị đọc được số đo thời gian dựng bản đồ (từng lỗi trùng khoá n_images)
    db.add_timing("flight", dict(n_images=106, match_s=1.0, total_s=2.0), "f_v1")
    assert c2.get("/api/system").status_code == 200


def test_temperatures_read_from_thermal_zones(tmp_path, monkeypatch):
    """Nhiệt độ CPU/GPU đọc từ /sys/class/thermal theo tên vùng (Jetson: cpu-thermal, gpu-thermal); máy không có vùng
    nhiệt nào (Windows) thì không có số."""
    from webapp import metrics

    for i, (t, v) in enumerate((("cv0-thermal", "57750"), ("cpu-thermal", "61312"), ("gpu-thermal", "58343"))):
        z = tmp_path / f"thermal_zone{i}"
        z.mkdir()
        (z / "type").write_text(t + "\n")
        (z / "temp").write_text(v + "\n")
    monkeypatch.setattr(metrics, "THERMAL", tmp_path)
    monkeypatch.setattr(metrics, "_zones", None)
    assert metrics.temps() == {"cpu_temp_c": 61.3, "gpu_temp_c": 58.3}
    monkeypatch.setattr(metrics, "THERMAL", tmp_path / "none")
    monkeypatch.setattr(metrics, "_zones", None)
    assert metrics.temps() == {}


def test_interrupted_flights_fail_on_restart_and_can_be_deleted(env):
    """Máy chủ dừng giữa chừng (ví dụ hết RAM): khi khởi động lại, lần bay đang chờ hoặc đang xử lý thành 'failed' kèm
    lý do, lần bay đã xong không đổi, và người dùng xoá được lần bay bị ngắt."""
    auth, db = env["auth"], env["db"]
    auth.add_user("viewer1", "password1", "viewer")
    uid = db.q("select id from users where username='viewer1'", one=True)["id"]
    for fid, st in (("f_run", "running"), ("f_wait", "queued"), ("f_done", "done")):
        db.x("insert into flights (id, owner_id, field, source, status, created) values (?, ?, '6', 'images', ?, 0)",
             (fid, uid, st))
    c = _client(env)
    c.post("/api/login", json={"username": "viewer1", "password": "password1"})
    assert c.delete("/api/flights/f_run").status_code == 409  # trước khi dọn: kẹt, không xoá được
    from webapp import jobs

    assert jobs.recover_interrupted() == 2
    st = {r["id"]: (r["status"], r["error"]) for r in db.q("select id, status, error from flights")}
    assert st["f_run"] == ("failed", jobs.INTERRUPTED) and st["f_wait"] == ("failed", jobs.INTERRUPTED)
    assert st["f_done"] == ("done", None)
    assert c.delete("/api/flights/f_run").status_code == 200
    assert jobs.recover_interrupted() == 0


def test_upload_needs_a_name_and_keeps_it(env, monkeypatch):
    """Tải lên phải có tên; tên được gọn khoảng trắng, cắt ở 80 ký tự và trả về trong danh sách lần bay."""
    auth = env["auth"]
    auth.add_user("viewer1", "password1", "viewer")
    c = _client(env)
    from webapp import jobs

    monkeypatch.setattr(jobs, "submit", lambda *a, **k: None)
    c.post("/api/login", json={"username": "viewer1", "password": "password1"})
    img = _jpg(env["tmp"] / "a.jpg")

    def up(**data):
        with open(img, "rb") as fh:
            return c.post("/api/flights", data=dict(field="4", **data), files=[("files", ("DJI_20260301163538_0305_D.jpg", fh, "image/jpeg"))])

    assert up().status_code == 400 and "name" in up().json()["detail"]
    assert up(name="   ").status_code == 400
    r = up(name="  Field 4,   morning  " + "x" * 100)
    assert r.status_code == 200
    f = [x for x in c.get("/api/flights").json() if x["id"] == r.json()["id"]][0]
    assert f["name"].startswith("Field 4, morning x") and len(f["name"]) == 80


def test_register_creates_viewer_and_signs_in(env):
    """Tự đăng ký: tạo tài khoản viewer (không bao giờ admin), đăng nhập luôn; tên trùng (không phân biệt hoa thường),
    tên hoặc mật khẩu không hợp lệ bị từ chối; quá nhiều lần thử từ một máy thì chặn."""
    auth, db = env["auth"], env["db"]
    auth.add_user("Admin1", "password3", "admin")
    c = _client(env)
    from webapp import auth as A

    A._reg_seen.clear()
    r = c.post("/api/register", json={"username": "grower_1", "password": "longenough1"})
    assert r.status_code == 200 and "httponly" in r.headers["set-cookie"].lower()
    me = c.get("/api/me").json()
    assert me["username"] == "grower_1" and me["role"] == "viewer"
    assert c.post("/api/register", json={"username": "ADMIN1", "password": "longenough1"}).status_code == 409
    assert c.post("/api/register", json={"username": "ab", "password": "longenough1"}).status_code == 400
    assert c.post("/api/register", json={"username": "bad name!", "password": "longenough1"}).status_code == 400
    assert c.post("/api/register", json={"username": "grower_2", "password": "short"}).status_code == 400
    assert c.post("/api/register", json={"username": "grower_3", "password": "grower_3"}).status_code == 400
    u = db.q("select pw_hash, role from users where username='grower_1'", one=True)
    assert u["role"] == "viewer" and "longenough1" not in u["pw_hash"]
    for k in range(10):
        c.post("/api/register", json={"username": f"x{k}", "password": "s"})
    assert c.post("/api/register", json={"username": "grower_9", "password": "longenough9"}).status_code == 429


def test_models_not_served(env):
    c = _client(env)
    assert c.get("/static/../models/catalogue.json").status_code in (403, 404)
    assert c.get("/models/final_f4.onnx").status_code == 404


def test_lan_only(env):
    from webapp import server

    import asyncio

    class Req:
        client = type("c", (), {"host": "8.8.8.8"})()

    async def nxt(_):
        raise AssertionError("should be blocked")

    r = asyncio.run(server.lan_only(Req(), nxt))
    assert r.status_code == 403


# ---------------- bản đồ
def test_merge_rule():
    from webapp.mapping.trees import merge

    def o(img, x, y, cov=0.1):
        return dict(img=img, c=np.array([x, y]), coverage=cov, crown_px=1000.0, cut=False)

    obs = [o("a", 0, 0), o("b", 0.9, 0), o("a", 0.5, 0.1), o("c", 5, 5)]
    trees = merge(obs)
    groups = sorted(sorted(obs[i]["img"] for i in t["idx"]) for t in trees)
    # hai lượt của ảnh a không bao giờ chung một cây; a(0,0) và b(0,9 m) gộp vì cùng < 1 m
    assert all(len(g) == len(set(g)) for g in groups)
    assert len(trees) == 3
    far = merge([o("a", 0, 0), o("b", 1.2, 0)])
    assert len(far) == 2  # cách 1,2 m thì không gộp
    t = merge([o("a", 0, 0, 0.1), o("b", 0.2, 0, 0.3)])[0]
    assert abs(t["coverage"] - 0.2) < 1e-9  # độ phủ của cây = trung bình các lượt


def test_merge_cut_piece_by_overlap():
    """Mảnh tán chạm mép ảnh có tâm lệch hơn 1 m khỏi tâm tán nguyên vẫn gộp vào cây đó khi đa giác chồng đủ;
    mảnh không chồng lên tán nào thì thành cây riêng."""
    from webapp.mapping.trees import merge

    sq = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)  # noqa: E731

    def o(img, poly, cut):
        return dict(img=img, c=poly.mean(0), poly_m=poly, coverage=0.1, crown_px=1000.0, cut=cut)

    full = o("a", sq(0, 0, 2.4, 2.4), False)             # tán nguyên 2,4 m, tâm (1,2; 1,2)
    piece = o("b", sq(1.6, 0, 2.4, 2.4), True)           # mảnh ở mép ảnh b: tâm (2,0; 1,2), cách 0,8 m
    piece2 = o("c", sq(1.8, 0.2, 2.15, 2.2), True)       # mảnh hẹp nằm trọn trong tán
    piece3 = o("d", sq(2.3, 0, 3.5, 2.4), True)          # mảnh lệch sang phải: chồng dưới 1/8 lên mọi lượt khác
    trees = merge([full, piece, piece2, piece3])
    groups = sorted(sorted(t["idx"]) for t in trees)
    assert groups == [[0, 1, 2], [3]]
    far = o("b", sq(1.4, 0, 2.6, 2.4), True)
    far["c"] = np.array([3.0, 1.2])                       # tâm lệch 1,8 m (mảnh bị lệch) nhưng đa giác chồng trọn
    assert len(merge([full, far])) == 1


def test_fragment_under_better_seen_crown_is_absorbed():
    """Cây chỉ gồm mảnh chạm mép mà quá nửa nằm dưới tán nhìn rõ hơn: nhập vào cây che nó nếu khác ảnh, không thì bỏ;
    cây có lượt nguyên thì giữ dù bị che."""
    from webapp.mapping.trees import _tree, absorb_fragments

    def o(img, x, cut, cov):
        return dict(img=img, c=np.array([x, 0.0]), coverage=cov, crown_px=1000.0, cut=cut)

    obs = [o("a", 0, False, 0.1), o("b", 0.5, True, 0.3), o("a", 0.4, True, 0.5), o("c", 0.6, False, 0.2)]
    trees = [_tree(obs, [0]), _tree(obs, [1]), _tree(obs, [2]), _tree(obs, [3])]
    crowns = [dict(kept=1.0, under=None), dict(kept=0.3, under=0), dict(kept=0.2, under=0), dict(kept=0.4, under=0)]
    out, merged, dropped = absorb_fragments(trees, obs, crowns)
    assert (merged, dropped) == (1, 1)                      # mảnh ảnh b nhập vào cây 0; mảnh ảnh a (cùng ảnh) bỏ
    assert sorted(sorted(t["idx"]) for t in out) == [[0, 1], [3]]
    assert abs(out[0]["coverage"] - 0.2) < 1e-9


def test_cut_view_inside_nearby_whole_crown_is_absorbed():
    """Cây chỉ có lượt chạm mép, lệch 0,4 m khỏi tán nguyên của ảnh khác (luật chồng 40% không gộp), nhập vào cây đó
    khi nằm gần trọn trong tán đã nới 0,5 m; mảnh ở xa, mảnh cùng ảnh, mảnh khác mảng thì giữ là cây riêng."""
    from webapp.mapping.trees import _tree, absorb_cut_views

    sq = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)  # noqa: E731

    def o(img, poly, cut, piece=0):
        return dict(img=img, c=poly.mean(0), poly_m=poly, coverage=0.1, crown_px=1000.0, cut=cut, piece=piece)

    obs = [o("a", sq(0, 0, 2.0, 2.0), False),       # tán nguyên
           o("b", sq(1.9, 0.2, 2.4, 1.8), True),     # mảnh lệch ra ngoài 0,4 m, nằm trọn trong vùng nới 0,5 m
           o("c", sq(3.2, 0, 4.0, 2.0), True),       # mảnh cách mép tán 1,2 m: không nằm trong vùng nới
           o("a", sq(1.8, 0.4, 2.2, 1.6), True),     # cùng ảnh với tán nguyên
           o("d", sq(1.9, 0.2, 2.4, 1.8), True, piece=1)]   # khác mảng
    trees = [_tree(obs, [i]) for i in range(len(obs))]
    out, n = absorb_cut_views(trees, obs)
    assert n == 1
    assert sorted(sorted(t["idx"]) for t in out) == [[0, 1], [2], [3], [4]]
    assert [t["n_full"] for t in out if t["idx"] == [2]] == [0]   # vẫn là cây chỉ thấy một phần


def test_merge_direct_uses_pair_transform_not_plan_position():
    """Gộp qua phép đặt trực tiếp: tán ở A đưa sang B bằng S của riêng cặp ảnh; hai tán cạnh nhau không bị gộp nhầm
    dù vị trí trên mặt bằng chung (c) bị đặt lệch đúng một khoảng cây; cặp ảnh không ghép trực tiếp thì không gộp."""
    from webapp.mapping.trees import merge_direct

    sq = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)  # noqa: E731

    def o(img, poly, c):
        return dict(img=img, poly_img=poly, c=np.array(c, float), coverage=0.1, crown_px=1000.0, cut=False)

    obs = [o("A", sq(1100, 500, 1400, 800), [0, 0]), o("A", sq(1500, 500, 1800, 800), [2, 0]),
           o("B", sq(100, 500, 400, 800), [2, 0]),    # cùng tán với lượt 0 (S dời 1000 px), nhưng vị trí chung lệch 2 m
           o("B", sq(500, 500, 800, 800), [4, 0]),    # cùng tán với lượt 1
           o("C", sq(100, 500, 400, 800), [0, 0])]    # ảnh C không có phép đặt trực tiếp với A hay B
    S = np.array([[1.0, 0, -1000.0], [0, 1.0, 0]])
    trees = merge_direct(obs, {("A", "B"): S}, W=2560, H=1440, k=1.0, position_fallback=False)
    assert sorted(sorted(t["idx"]) for t in trees) == [[0, 2], [1, 3], [4]]
    # có luật vị trí dự phòng: ảnh C (không ghép trực tiếp) gộp theo vị trí, nhưng cặp A-B vẫn theo phép đặt trực tiếp
    trees = merge_direct(obs, {("A", "B"): S}, W=2560, H=1440, k=1.0)
    assert sorted(sorted(t["idx"]) for t in trees) == [[0, 2, 4], [1, 3]]


def test_scale_rule_accepts_altitude_change_only_on_strong_evidence(tmp_path):
    """Tỉ lệ 0,8–1,25 nhận như cũ; ngoài khoảng đó (đổi độ cao) chỉ nhận khi đủ điểm khớp và đủ tỉ lệ điểm khớp."""
    import cv2

    from webapp.mapping import features as F
    from webapp.mapping import pairs as P

    assert P.scale_ok(1.0, 15, 100)
    assert not P.scale_ok(0.5, 99, 120)          # ít điểm khớp
    assert not P.scale_ok(0.5, 150, 600)         # điểm khớp dưới 30% số cặp
    assert P.scale_ok(0.5, 150, 300)
    assert not P.scale_ok(5.0, 1000, 1000)       # ngoài 0,25–4
    rng = np.random.default_rng(1)
    big = cv2.GaussianBlur((rng.random((800, 1200)) * 255).astype(np.uint8), (0, 0), 3)
    big = cv2.cvtColor(cv2.equalizeHist(big), cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(tmp_path / "a.png"), big)
    cv2.imwrite(str(tmp_path / "b.png"), cv2.resize(big, (600, 400), interpolation=cv2.INTER_AREA))   # bay cao gấp đôi
    fa, fb = F.extract(tmp_path / "a.png"), F.extract(tmp_path / "b.png")
    info = {}
    r = P.verify(fa, fb, info=info)
    assert r is not None and r["far_scale"] and abs(info["scale"] - 0.5) < 0.02
    assert info["inl"].sum() == r["n"] and len(info["pts"]) == info["raw"]   # đủ mọi cặp điểm cho hình bước ghép


def _two_lane_flight(tmp_path):
    """Một "vườn" vân ngẫu nhiên 1600 x 800, chụp hai làn cùng chiều, ảnh 400 x 300 cách nhau 150 px; làn 2 lệch 200 px
    xuống dưới (chồng 1/3 với làn 1). Ảnh đầu làn 2 không chồng với 4 ảnh cuối làn 1, nên chuỗi ảnh liền nhau đứt ở chỗ
    sang làn: chỉ tìm lại được bằng hình (túi từ thị giác) hoặc bỏ phiếu."""
    import cv2

    rng = np.random.default_rng(3)
    big = cv2.GaussianBlur((rng.random((800, 1600)) * 255).astype(np.uint8), (0, 0), 2.5)
    big = cv2.cvtColor(cv2.equalizeHist(big), cv2.COLOR_GRAY2BGR)
    paths, truth = [], []
    for lane, y in enumerate((0, 200)):
        for x in range(0, 1201, 150):
            p = tmp_path / f"img_{len(paths):03d}.png"
            cv2.imwrite(str(p), big[y:y + 300, x:x + 400])
            paths.append(p)
            truth.append((x, y))
    return paths, np.array(truth, float)


def test_incremental_mapper_bounded_memory_and_places(tmp_path, monkeypatch):
    """Dựng với RAM không tăng theo số ảnh: bỏ phiếu theo khối cho cùng ứng viên như chỉ mục chung; nối được hai làn dù
    chuỗi ảnh liền nhau đứt ở chỗ sang làn; đặt đúng vị trí (sai < 3 px); RAM chỉ giữ `keep` đặc trưng."""
    from webapp.mapping import features as F
    from webapp.mapping import incremental as IM
    from webapp.mapping import pairs as P

    paths, truth = _two_lane_flight(tmp_path)
    cache = tmp_path / "cache"
    feats = F.extract_many(paths, cache)
    # chỉ mục FLANN dựng cây ngẫu nhiên, nên chính cách hiện tại cho tập ứng viên khác nhau giữa hai lần dựng; ở đây chỉ
    # kiểm bỏ phiếu theo khối vẫn tìm ra ảnh khác làn và có xếp hạng cho mọi ảnh, chất lượng so trên 7 lần bay (docs)
    blocked, ranks = P.vote_blocked(feats, 4)
    assert any(j - i > P.WINDOW for i, j in blocked)          # có ứng viên khác làn
    assert set(ranks) == set(range(len(paths)))

    m = IM.IncrementalMapper(400, 300, cache, keep=4, workers=2, block=4)
    for p in paths:
        m.add(p)
    pl = m.place()
    assert pl["mode"] == "incremental" and len(pl["comps"]) == 1 and len(pl["comps"][0]) == len(paths)
    assert pl["tm"]["vote_blocks"] == 5 and pl["tm"]["pairs_by_source"]["votes"] > 0
    assert len(m.store._lru) <= 4
    assert max(abs(e["ib"] - e["ia"]) for e in pl["sol"]["edges"]) > P.WINDOW
    G = pl["sol"]["G"]
    t = np.array([G[n][:, 2] for n in m.names])
    err = np.abs((t - t[0]) - (truth - truth[0])).max()
    assert err < 3.0, err
    assert all(abs(G[n][0, 0] - 1) < 0.01 and abs(G[n][1, 0]) < 0.01 for n in m.names)   # tỉ lệ 1, không xoay

    # thời gian thực: các khung tới dần, step() chỉ kiểm khung liền trước và thêm cặp theo vết phủ
    m2 = IM.IncrementalMapper(400, 300, cache, keep=4, workers=2, block=4)
    for p in paths[:9]:
        m2.add(p)
    m2.step()
    assert m2.n_cand == 9 and m2.tried_by["votes"] == 0
    for p in paths[9:]:
        m2.add(p)
    assert len(m2.place()["comps"]) == 1

    class VM:
        def __init__(self, gb):
            self.available = gb * 2 ** 30
    import psutil

    monkeypatch.setattr(psutil, "virtual_memory", lambda: VM(8))
    assert IM.map_mode(100) == "global" and IM.map_mode(300) == "incremental"
    assert IM.map_mode(300, "global") == "global" and IM.map_mode(10, "incremental") == "incremental"
    assert IM.vote_block(1000) == int((8 * 1024 - IM.RESERVE_MB) // P.INDEX_MB_PER_IMAGE)


def test_parallax_fit_recovers_height_ratio():
    """Tán cao hơn mặt đất hiện xa tâm ảnh hơn theo 1/k; ước lượng k từ các cặp ảnh chồng nhau tìm lại đúng k."""
    from webapp.mapping import parallax as PX
    from webapp.mapping.placement import GSD

    W, H, k_true = 2560, 1440, 0.9
    rng = np.random.default_rng(0)
    ground = rng.uniform([0, 0], [W * GSD * 2.2, H * GSD], size=(400, 2))     # tâm tán thật trên mặt bằng (m)
    M, cents = {}, {}
    for i in range(4):
        M[f"i{i}"] = np.array([[GSD, 0, i * 0.5 * W * GSD], [0, GSD, 0.0]])
        img = (ground - M[f"i{i}"][:, 2]) / GSD                                 # vị trí ảnh nếu không có thị sai
        img = np.array([W / 2, H / 2]) + (img - [W / 2, H / 2]) / k_true      # đỉnh tán đẩy ra xa tâm ảnh
        inside = (img[:, 0] > 50) & (img[:, 0] < W - 50) & (img[:, 1] > 50) & (img[:, 1] < H - 50)
        cents[f"i{i}"] = img[inside]
    r = PX.fit(list(M), M, cents, W, H)
    assert abs(r["k"] - k_true) <= 0.011 and r["median_after"] < r["median_before"]
    q = PX.to_plan(M["i1"], cents["i1"][:3], r["k"], W, H)
    d = np.linalg.norm(ground[:, None] - q[None], axis=2).min(0)
    assert (d < 0.05).all()                                                    # về đúng chỗ trên mặt bằng


def test_crown_representative_and_compositing(tmp_path):
    """Lượt đại diện = lượt không chạm mép và gần tâm ảnh nhất; ảnh ghép lấy trọn tán từ ảnh của lượt đó;
    đa giác hiển thị là phần tán chiếm trên ảnh ghép."""
    import cv2

    from webapp.mapping import crowns as CR
    from webapp.mapping.layers import DS, mosaic_and_cover
    from webapp.mapping.placement import GSD

    W, H = 640, 320
    sq = lambda x, y, r=40: np.array([[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]], float)  # noqa: E731
    # hai ảnh chồng nhau, ảnh b dịch 150 px sang phải trên mặt bằng; cùng một tán ở x mặt bằng = 470
    M = {"a": np.array([[GSD, 0, 0.0], [0, GSD, 0.0]]), "b": np.array([[GSD, 0, 150 * GSD], [0, GSD, 0.0]])}
    obs = [dict(img="a", poly_img=sq(470, 160), cut=False), dict(img="b", poly_img=sq(320, 160), cut=False)]
    assert CR.representative([0, 1], obs, W, H) == 1          # ở ảnh b tán gần tâm hơn
    obs[1]["cut"] = True
    assert CR.representative([0, 1], obs, W, H) == 0          # lượt chạm mép bị bỏ qua nếu có lượt khác
    obs[1]["cut"] = False
    paths = {}
    for n, col in (("a", (0, 0, 255)), ("b", (255, 0, 0))):
        im = np.full((H, W, 3), col, np.uint8)
        paths[n] = tmp_path / f"{n}.png"
        cv2.imwrite(str(paths[n]), im)
    size_m = ((W + 150) * GSD, H * GSD)
    canvas, cnt, px, owner = mosaic_and_cover(["a", "b"], M, paths, W, H, size_m, obs=obs, reps=[1])
    m = np.zeros(owner.shape, np.uint8)
    cv2.fillPoly(m, [np.round((sq(470, 160)) * GSD / px).astype(np.int32)], 1)
    inside = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)
    assert (owner[inside] == 0).all()                         # điểm của tán thuộc cây 0
    assert (canvas[inside][:, 0] > 200).all()                 # và lấy từ ảnh b (xanh dương)
    ring = cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(bool) & ~m.astype(bool)
    assert (canvas[ring][:, 0] > 200).mean() > 0.9            # viền quanh tán cũng lấy từ ảnh b
    trees = [dict(idx=[0, 1], coverage=0.12, n_images=2)]
    c = CR.crown_layer(trees, obs, M, W, H)[0]
    assert c["img"] == "b" and c["level"] == 2 and c["kept"] == 1.0
    assert np.allclose(np.asarray(c["poly"]), sq(470, 160) * GSD, atol=1e-3)   # đúng đa giác của mô hình
    assert DS == 8


def test_crown_overlap_goes_to_crown_seen_nearer_centre():
    """Hai tán đại diện chồng nhau: phần chồng thuộc tán nhìn gần tâm ảnh hơn; đa giác hiển thị không chồng nhau."""
    import cv2

    from webapp.mapping import crowns as CR
    from webapp.mapping.placement import GSD

    W, H = 640, 320
    sq = lambda x, y, r=40: np.array([[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]], float)  # noqa: E731
    M = {"a": np.array([[GSD, 0, 0.0], [0, GSD, 0.0]]), "b": np.array([[GSD, 0, 0.0], [0, GSD, 0.0]])}
    obs = [dict(img="a", poly_img=sq(330, 160), cut=False),   # gần tâm ảnh a
           dict(img="b", poly_img=sq(390, 160), cut=False)]   # xa tâm ảnh b hơn, chồng 20 px lên tán trên
    trees = [dict(idx=[0], coverage=0.0, n_images=1), dict(idx=[1], coverage=0.0, n_images=1)]
    c0, c1 = CR.crown_layer(trees, obs, M, W, H)
    assert c0["kept"] == 1.0 and abs(c1["kept"] - 0.75) < 0.02
    a0 = cv2.contourArea(np.asarray(c0["poly"], np.float32))
    a1 = cv2.contourArea(np.asarray(c1["poly"], np.float32))
    assert abs(a1 / a0 - 0.75) < 0.02


def test_levels():
    from webapp.flower import level

    assert [level(x) for x in (0.0, 0.019, 0.02, 0.099, 0.10, 0.299, 0.30, 0.9)] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_order_by_capture_time():
    from webapp.pipeline import order_images

    ps = [Path("x/DJI_20260301163552_0307_D.jpg"), Path("x/DJI_20260301163538_0305_D.jpg"), Path("x/other.jpg")]
    assert [p.name for p in order_images(ps)] == ["DJI_20260301163538_0305_D.jpg", "DJI_20260301163552_0307_D.jpg", "other.jpg"]


def test_otsu_no_flower_crown_stays_low():
    import cv2

    from webapp.flower import HSVEstimator, OtsuEstimator

    rng = np.random.default_rng(0)
    img = np.zeros((200, 200, 3), np.uint8)
    img[..., 1] = rng.integers(80, 200, (200, 200))  # lá xanh, nắng/bóng
    img[..., 0] = 40
    img[..., 2] = 50
    poly = np.array([[20, 20], [180, 20], [180, 180], [20, 180]], np.float32)
    for est in (HSVEstimator(), OtsuEstimator()):
        f, t = est.counts(img, poly)
        assert t > 0 and f / t < 0.02, est.name


def test_upright_4k_video_accepted_and_resized(env, tmp_path):
    """Video 4K quay dọc (2160×3840) qua phép kiểm; khung đọc ra có cạnh dài 2560 px và vẫn dọc."""
    import cv2

    from webapp import video

    vp = tmp_path / "upright.mp4"
    vw = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 1, (2160, 3840))
    for k in range(2):
        vw.write(np.full((3840, 2160, 3), 60 + 40 * k, np.uint8))
    vw.release()
    info = env["uploads"].check_video(vp)
    assert (info["width"], info["height"]) == (2160, 3840)
    frames = [fr for _, _, fr in video.iter_video(vp, "fps", 1.0)]
    assert frames and all(fr.shape[:2] == (2560, 1440) for fr in frames)
    big = tmp_path / "too_big.mp4"
    vw = cv2.VideoWriter(str(big), cv2.VideoWriter_fourcc(*"mp4v"), 1, (4608, 2160))
    vw.write(np.zeros((2160, 4608, 3), np.uint8))
    vw.release()
    with pytest.raises(env["uploads"].UploadError):
        env["uploads"].check_video(big)


def test_tiles_from_original_images(tmp_path):
    """Ảnh ghép nhiều tầng: ô tầng cao nhất lấy tán trọn từ ảnh của lượt đại diện; có đủ các tầng tới 0;
    ô ngoài vùng chụp không ghi."""
    import cv2

    from webapp.mapping.placement import GSD
    from webapp.mapping.tiles import TILE, Z_MAX, build_tiles

    W, H = 640, 320
    sq = lambda x, y, r=40: np.array([[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]], float)  # noqa: E731
    M = {"a": np.array([[GSD, 0, 0.0], [0, GSD, 0.0]]), "b": np.array([[GSD, 0, 150 * GSD], [0, GSD, 0.0]])}
    obs = [dict(img="a", poly_img=sq(470, 160), cut=False), dict(img="b", poly_img=sq(320, 160), cut=False)]
    paths = {}
    for n, col in (("a", (0, 0, 255)), ("b", (255, 0, 0))):
        paths[n] = tmp_path / f"{n}.png"
        cv2.imwrite(str(paths[n]), np.full((H, W, 3), col, np.uint8))
    meta = build_tiles(tmp_path, ["a", "b"], M, paths, W, H, ((W + 150) * GSD, H * GSD), obs, [1])
    assert meta["z_max"] == Z_MAX and (tmp_path / "tiles" / "0" / "0" / "0.jpg").exists()
    ppu = 2 ** Z_MAX
    cx, cy = 470 * GSD * ppu, 160 * GSD * ppu                       # tâm tán trên tầng cao nhất
    tx, ty = int(cx // TILE), int(cy // TILE)
    tile = cv2.imread(str(tmp_path / "tiles" / str(Z_MAX) / str(tx) / f"{ty}.jpg"))
    px = tile[int(cy - ty * TILE), int(cx - tx * TILE)]
    assert px[0] > 200 and px[2] < 60                               # tán lấy từ ảnh b (xanh dương), không từ ảnh a
    far = (int((W + 150) * GSD * ppu // TILE) + 3, 0)
    assert not (tmp_path / "tiles" / str(Z_MAX) / str(far[0]) / f"{far[1]}.jpg").exists()


def test_live_progress_state(env):
    """Hình từng bước cho khung Processing: mỗi bước giữ hình riêng, nên các bước đã qua vẫn xem lại được."""
    from webapp.mapping.placement import GSD
    from webapp.preview import LiveFlight

    lf = LiveFlight()
    img = np.full((1440, 2560, 3), 90, np.uint8)
    rows = [dict(poly=np.array([[100, 100], [300, 100], [300, 300], [100, 300]], np.float32), crown_px=40000, flower_px=4000)]
    lf.event("input", i=1, n=2, name="a.jpg", img=img[::4, ::4])
    lf.event("image", i=1, n=2, name="a.jpg", img=img, rows=rows, ms=250.0)
    lf.event("pairs", stage=2, done=5, total=9)
    M = {"a.jpg": np.array([[GSD, 0, 0.0], [0, GSD, 0.0]])}
    lf.event("placed", M=M, comps=[["a.jpg"]], W=2560, H=1440, size_m=(15.0, 8.4), edges=0)
    lf.event("trees", trees=[dict(c=[1.0, 1.0], n_images=2, coverage=0.1)], obs=3, k=0.93)
    st = lf.state()
    assert st["segment"]["v"] == 1 and st["check"]["v"] == 1 and st["match"]["v"] == 0
    assert dict((k[0], k[1]) for k in st["segment"]["kpis"])["crowns found"] == 1
    for step in ("check", "segment", "place", "merge"):
        b = lf.jpeg(step)
        assert b[:2] == b"\xff\xd8"                                   # ảnh JPEG
    assert lf.jpeg("match") is None                                    # chưa có hình thì không trả gì
    pts = np.array([[10, 10, 5, 5], [20, 20, 10, 10], [30, 40, 90, 90]], np.float32)
    lf.event("pair", stage=1, a="a.jpg", b="b.jpg", ok=False, joined=0,
             info=dict(raw=3, inliers=20, scale=0.52, reason="scale", pts=pts, inl=np.array([True, True, False])))
    st = lf.state()["match"]
    assert st["v"] == 1 and "not joined: scale 0.52" in st["cap"]
    lf.event("pair", stage=1, a="a.jpg", b="c.jpg", ok=False, joined=0, info=dict(raw=4, inliers=3, reason="few matching points"))
    assert lf.state()["match"]["v"] == 1                               # cặp gần như không chung gì: không đổi hình
    lf.finish()
    assert lf.jpeg("segment")[:2] == b"\xff\xd8" and not lf.thumbs   # xong việc: giữ hình, bỏ dữ liệu thô

def _texture(h=360, w=640, seed=0):
    import cv2

    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.integers(0, 255, (h, w)).astype(np.uint8), (0, 0), 1.5)
    return cv2.merge([g, cv2.GaussianBlur(g, (0, 0), 2), 255 - g])


def test_sift_descriptors_only_for_kept_points_same_as_before(tmp_path, monkeypatch):
    """23/11: extract chỉ tính mô tả cho điểm giữ lại; kết quả phải giống hệt từng bit cách detectAndCompute cũ."""
    import cv2

    from webapp.mapping import features as F

    p = tmp_path / "t.png"
    cv2.imwrite(str(p), _texture())
    monkeypatch.setattr(F, "N_FEATURES", 1500)
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    kps, desc = cv2.SIFT_create(nfeatures=0, contrastThreshold=F.CONTRAST).detectAndCompute(g, None)
    octv = np.array([((k.octave & 255) ^ 128) - 128 for k in kps])
    R = np.array([k.response for k in kps], np.float32)
    idx = np.flatnonzero(octv >= 0)
    idx = idx[np.argsort(-R[idx])[:F.N_FEATURES]]
    assert (octv < 0).any() and len(idx) == 1500
    new = F.extract(p)
    assert np.array_equal(new["K"], np.array([kps[i].pt for i in idx], np.float32))
    assert np.array_equal(new["D"], np.clip(np.round(desc[idx]), 0, 255).astype(np.uint8))
    assert np.array_equal(new["R"], R[idx])


def test_gpu_nearest_neighbours_exact():
    """Khớp trên GPU (3 lần max rồi tính lại fp32) cho đúng láng giềng gần nhất và ratio test như tìm chính xác."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("không có CUDA")
    from webapp.mapping import gpu_match as GM
    from webapp.mapping.pairs import rootsift

    rng = np.random.default_rng(1)
    A = rootsift(rng.integers(0, 120, (5000, 128)).astype(np.uint8))
    Q = rootsift(rng.integers(0, 120, (4500, 128)).astype(np.uint8))
    Q[:200] = A[:200] * 0.98 + 0.02 * Q[:200]                     # có láng giềng thật rất gần
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    i1, d1, d2 = GM.GpuIndex(A).nn2(Q)
    D = np.maximum(2 - 2 * Q @ A.T, 0)
    o = np.argsort(D, 1)[:, :2]
    ref = np.sqrt(np.take_along_axis(D, o, 1))
    ok = ref[:, 0] < 0.8 * ref[:, 1]
    assert ((d1 < 0.8 * d2) == ok).all() and ok[:200].all()       # ratio test như tìm chính xác
    assert (i1[ok] == o[ok, 0]).all()                             # điểm qua ratio test có đúng láng giềng
    assert np.allclose(d1[ok], ref[ok, 0], atol=1e-4) and np.allclose(d2[ok], ref[ok, 1], atol=1e-4)
    # hàng không qua: vài láng giềng cách nhau dưới sai số fp16 (~5e-4) nên thứ tự có thể khác; ratio vẫn trùng (ở trên)
    assert np.allclose(d1, ref[:, 0], atol=2e-3)


def test_merge_step_reuses_pairs_tried_during_matching(monkeypatch):
    """Bước gộp không kiểm lại cặp bước match đã kiểm (kể cả cặp bị loại), chỉ kiểm cặp chưa thử."""
    from webapp.mapping import build as BD
    from webapp.mapping import pairs as P
    from webapp.mapping.placement import GSD

    W, H = 640, 360
    M = {n: np.array([[GSD, 0, i * 100 * GSD], [0, GSD, 0.0]]) for i, n in enumerate("abc")}
    piece = {n: 0 for n in M}
    S_ab = np.array([[1.0, 0, -100], [0, 1.0, 0]])
    called = []
    monkeypatch.setattr(P, "verify", lambda fa, fb, *a, **k: called.append(1) or dict(S=np.eye(2, 3)))
    monkeypatch.setattr("webapp.mapping.features.cached", lambda p, c: dict(K=np.zeros((0, 2)), D=np.zeros((0, 128))))
    tried = {("a", "b"): S_ab, ("a", "c"): None}
    out = BD.direct_pairs(list(M), {n: f"{n}.jpg" for n in M}, M, piece, W, H, tried=tried)
    assert np.allclose(out[("a", "b")], S_ab)          # lấy lại kết quả đã có
    assert ("a", "c") not in out                         # cặp đã bị loại không kiểm lại
    assert ("b", "c") in out and len(called) == 1        # chỉ cặp chưa thử mới kiểm


def test_tiles_top_level_identical_to_previous_builder(tmp_path):
    """23/11: ô bản đồ dựng song song, tầng thấp từ RAM: tầng cao nhất giống hệt từng byte bản cũ, cùng danh sách ô."""
    import cv2

    from webapp.mapping.placement import GSD
    from webapp.mapping.tiles import Z_MAX, build_tiles
    from webapp.tests._tiles_cu_2026_11_22 import build_tiles as build_tiles_cu

    W, H = 640, 360
    names = ["a", "b", "c"]
    M = {n: np.array([[GSD * np.cos(r), -GSD * np.sin(r), dx * GSD], [GSD * np.sin(r), GSD * np.cos(r), dy * GSD]])
         for n, (r, dx, dy) in zip(names, [(0.0, 0, 0), (0.05, 300, 40), (-0.04, 120, 260)])}
    paths = {}
    for i, n in enumerate(names):
        paths[n] = tmp_path / f"{n}.png"
        cv2.imwrite(str(paths[n]), _texture(H, W, seed=i))
    sq = lambda x, y, r=50: np.array([[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]], float)  # noqa: E731
    obs = [dict(img="a", poly_img=sq(400, 180)), dict(img="b", poly_img=sq(150, 150)), dict(img="c", poly_img=sq(300, 100)),
           dict(img="a", poly_img=sq(200, 250))]
    size = ((W + 320) * GSD, (H + 280) * GSD)
    (tmp_path / "cu").mkdir()
    (tmp_path / "moi").mkdir()
    build_tiles_cu(tmp_path / "cu", names, M, paths, W, H, size, obs, [0, 1, 2], k=0.95)
    build_tiles(tmp_path / "moi", names, M, paths, W, H, size, obs, [0, 1, 2], k=0.95)
    files = lambda d: sorted(p.relative_to(d).as_posix() for p in (d / "tiles").rglob("*.jpg"))  # noqa: E731
    assert files(tmp_path / "cu") == files(tmp_path / "moi")
    top = [f for f in files(tmp_path / "cu") if f.startswith(f"tiles/{Z_MAX}/")]
    assert top and all((tmp_path / "cu" / f).read_bytes() == (tmp_path / "moi" / f).read_bytes() for f in top)


def test_mosaic_identical_to_previous_builder(tmp_path):
    """23/11: ảnh ghép 1/8 ghép trong khung ảnh phủ tới và đọc ảnh song song: giống hệt từng phần tử bản cũ."""
    import cv2

    from webapp.mapping.layers import mosaic_and_cover
    from webapp.mapping.placement import GSD
    from webapp.tests._layers_cu_2026_11_23 import mosaic_and_cover as mosaic_cu

    W, H = 640, 360
    names = ["a", "b", "c", "d"]
    M = {n: np.array([[GSD * np.cos(r), -GSD * np.sin(r), dx * GSD], [GSD * np.sin(r), GSD * np.cos(r), dy * GSD]])
         for n, (r, dx, dy) in zip(names, [(0.0, 0, 0), (0.05, 300, 40), (-0.04, 120, 260), (0.3, 700, 300)])}
    paths = {}
    for i, n in enumerate(names):
        paths[n] = tmp_path / f"{n}.png"
        cv2.imwrite(str(paths[n]), _texture(H, W, seed=i))
    sq = lambda x, y, r=50: np.array([[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]], float)  # noqa: E731
    obs = [dict(img="a", poly_img=sq(400, 180)), dict(img="b", poly_img=sq(150, 150)), dict(img="c", poly_img=sq(300, 100)),
           dict(img="a", poly_img=sq(200, 250)), dict(img="d", poly_img=sq(620, 340, 40)), dict(img="b", poly_img=sq(160, 160))]
    size = ((W + 800) * GSD, (H + 700) * GSD)
    for reps in ([0, 1, 2, 4], None):
        cu = mosaic_cu(names, M, paths, W, H, size, obs=obs if reps else None, reps=reps, k=0.95)
        moi = mosaic_and_cover(names, M, paths, W, H, size, obs=obs if reps else None, reps=reps, k=0.95)
        assert all(np.array_equal(x, y) for x, y in zip(cu, moi))
        assert (cu[3] >= 0).any() == bool(reps)


def _seg_images(tmp_path, n=3):
    import cv2

    ps = []
    for i in range(n):
        img = _texture(120, 200, seed=i)
        img[0, 0, 0] = i
        ps.append(tmp_path / f"s{i}.jpg")
        cv2.imwrite(str(ps[-1]), img)
    return ps


def test_child_segmentation_same_result_and_streams_each_image(tmp_path):
    """23/11: phân đoạn trong tiến trình con cho đúng kết quả như trong tiến trình, khung Processing nhận từng ảnh."""
    from webapp import flower as FL
    from webapp.pipeline import segment_and_flower
    from webapp.segproc import ChildSegmenter
    from webapp.tests._seg_fake import FakeModel

    paths = _seg_images(tmp_path)
    ref = segment_and_flower(FakeModel("final", 6), FL.get("hsv"), paths, lambda *a: None, [])
    said, shown, per = [], [], []
    seg = ChildSegmenter("final", 6, factory="webapp.tests._seg_fake:FakeModel")
    obs = seg.segment_flight(paths, "hsv", lambda *a: said.append(a), per, lambda kind, **k: shown.append((kind, k)))
    assert obs.keys() == ref.keys() and sum(map(len, obs.values())) == sum(map(len, ref.values())) > 0
    for n in ref:
        for a, b in zip(obs[n], ref[n]):
            assert np.array_equal(a["poly"], b["poly"]) and (a["crown_px"], a["flower_px"]) == (b["crown_px"], b["flower_px"])
    assert [k["i"] for kind, k in shown] == [1, 2, 3] and all(k["img"].shape == (120, 200, 3) for _, k in shown)
    assert said[-1][:2] == ("segment", 1.0) and len(per) == 3 and seg.provider == "fake" and seg.load_s is not None
    assert seg.label == "Final model, fold 6"


def test_child_segmentation_error_becomes_flight_error(tmp_path):
    from webapp.segproc import ChildSegmenter

    seg = ChildSegmenter("final", 6, factory="webapp.tests._seg_fake:BrokenModel")
    with pytest.raises(RuntimeError, match="model exploded on purpose"):
        seg.segment_flight(_seg_images(tmp_path), "hsv", lambda *a: None, [], None)


def test_child_segmentation_crash_reported_not_hung(tmp_path):
    from webapp.segproc import ChildSegmenter

    seg = ChildSegmenter("final", 6, factory="webapp.tests._seg_fake:CrashModel")
    with pytest.raises(RuntimeError, match=r"ended unexpectedly \(exit code 3\)"):
        seg.segment_flight(_seg_images(tmp_path), "hsv", lambda *a: None, [], None)


def test_segment_process_mode(monkeypatch):
    from webapp import config as C
    from webapp import segproc

    for mode, want in (("child", True), ("inline", False)):
        monkeypatch.setattr(C, "SEGMENT_PROCESS", mode)
        assert segproc.use_child() is want
    monkeypatch.setattr(C, "SEGMENT_PROCESS", "auto")
    assert segproc.use_child() is Path("/etc/nv_tegra_release").exists()



def test_flight_in_children_same_map_and_pictures(tmp_path, monkeypatch):
    """23/11: lần bay chạy trong hai tiến trình con (phân đoạn, rồi phần ghép bản đồ) cho đúng bản đồ như trong tiến trình
    web, khung Processing có hình của mọi bước, thời gian phân đoạn là của tiến trình con 1."""
    from webapp import pipeline as P
    from webapp.segproc import run_flight_in_children
    from webapp.tests._seg_fake import FakeModel

    paths = _two_lane_flight(tmp_path)[0][:5]     # một làn: mọi cặp nằm trong 4 ảnh liền sau, không phụ thuộc bỏ phiếu
    monkeypatch.setenv("COFSEG_STORAGE", str(tmp_path / "storage"))   # bộ đệm SIFT của tiến trình con nằm ở đây
    monkeypatch.setattr(P, "CACHE", tmp_path / "storage" / "cache" / "sift")
    ref = P.run_flight(paths, tmp_path / "ref", FakeModel("final", 6), "hsv")
    events, said = [], []
    r = run_flight_in_children(paths, tmp_path / "child", "final", 6, "hsv", say=lambda *a: said.append(a[:2]),
                               live=lambda kind, **k: events.append(kind), factory="webapp.tests._seg_fake:FakeModel")
    for f in ("trees.json", "crowns.json", "observations.json"):
        assert (tmp_path / "ref" / f).read_bytes() == (tmp_path / "child" / f).read_bytes(), f
    assert r["summary"]["n_trees"] == ref["summary"]["n_trees"] > 0 and len(r["per_image"]) == 5
    assert {"image", "features", "placed", "trees", "map"} <= set(events)
    assert ("segment", 1.0) in said and ("layers", 1.0) in said
    assert r["summary"]["timings"]["segment_flower_s"] > 0 and r["summary"]["timings"]["model_load_s"] is not None


# ---------------- nhánh stream (docs/10_web_trien_khai/stream_thoi_gian_thuc_2026-11-23/)
def test_tracker_keyframes_on_shift_and_restarts_after_loss():
    """Bám điểm: khung khoá mới khi khung dịch khoảng 35%; phép đặt từ điểm bám đúng độ dịch (toạ độ khung 2560 px);
    khung trơn (mất bám) làm đoạn sau bắt đầu lại, khung khoá đầu đoạn mới có brk."""
    from webapp import stream as ST

    big = _texture(360, 3000, seed=5)
    tr = ST.Tracker()
    out = []
    for i in range(120):
        r = tr.feed(big[:, 6 * i:6 * i + 640])
        if r is not None:
            out.append((i, r))
    assert out[0] == (0, dict(track=None, brk=False))
    gaps = np.diff([i for i, _ in out])
    assert len(out) >= 3 and all(30 <= g <= 42 for g in gaps), gaps          # dịch 6 px/khung: 35% của 640 px sau ~37 khung
    for (i0, _), (i1, r) in zip(out, out[1:]):
        e = r["track"]
        assert e is not None and e["n"] >= 20 and not r["brk"] and e["corr"].shape[1] == 4
        assert abs(e["S"][0, 2] + 6 * (i1 - i0) * tr.f) < 2 * tr.f and abs(e["S"][1, 2]) < 2 * tr.f
    assert tr.feed(np.full((360, 640, 3), 128, np.uint8)) is None and tr.n_lost == 1
    r = tr.feed(big[:, 2000:2640])
    assert r == dict(track=None, brk=True)


def _stream_obs(paths):
    from webapp import flower as FL
    from webapp.pipeline import segment_and_flower
    from webapp.tests._seg_fake import FakeModel

    return segment_and_flower(FakeModel("final", 6), FL.get("hsv"), paths, lambda *a: None, [])


def _gsd():
    from webapp.mapping.placement import GSD

    return GSD


def test_stream_session_map_like_upload(tmp_path, monkeypatch):
    """Phiên stream trên hai làn ảnh (chuỗi ảnh liền nhau đứt ở chỗ sang làn): bỏ phiếu dần nối hai làn ngay trong lúc
    phát; bản đồ chốt giống Upload (một mảnh, cùng số cây, vị trí đúng); lượt cuối gần như không còn cặp phải kiểm."""
    from webapp import pipeline as PL
    from webapp import stream as ST
    from webapp.segproc import Precomputed

    paths, truth = _two_lane_flight(tmp_path)
    monkeypatch.setattr(PL, "CACHE", tmp_path / "cache")
    obs = _stream_obs(paths)
    up = PL.run_flight(paths, tmp_path / "upload", Precomputed(obs, [], "fake", None, 0.0), "hsv")["summary"]
    events = []
    sess = ST.Session(ST.ImageReplay(paths, speed=0), tmp_path / "stream", lambda n, img: obs[n], "fake",
                      emit=lambda kind, **k: events.append((kind, k)), mapper_kw=dict(seal=4, resolve=3, workers=2))
    s = sess.run()["summary"]
    assert s["quality"]["pieces"] == up["quality"]["pieces"] == 1
    assert s["n_trees"] == up["n_trees"] > 0
    st = s["stream"]
    assert st["keyframes"] == len(paths) and st["source"] == "images" and not st["stopped"]
    assert s["timings"]["pairs_live"]["votes"] > 0 and s["placement_mode"] == "stream"
    kfs = [k for kind, k in events if kind == "keyframe"]
    assert len(kfs) == len(paths) and kfs[-1]["pieces"] == 1                 # đã nối hai làn trước lượt cuối
    assert sum(s["timings"]["pairs_end"].values()) <= 2
    M = json.loads((tmp_path / "stream" / "result" / "placement.json").read_text())["M"]
    t = np.array([np.asarray(M[p.name])[:, 2] for p in paths]) / _gsd()
    err = np.abs((t - t[0]) - (truth - truth[0])).max()
    assert err < 3.0, err
    assert (tmp_path / "stream" / "result" / "stream_log.json").exists() and (tmp_path / "stream" / "images.json").exists()
    assert kfs[-1]["jpeg"][:2] == b"\xff\xd8" and Path(kfs[-1]["thumb"]).exists() and len(kfs[-1]["M"]) == len(paths)


def test_stream_background_seal_same_map_at_any_speed(tmp_path, monkeypatch):
    """Đóng khối chạy nền, gộp ở khung cố định: luồng nền chậm (luồng chính phải đợi) hay luồng chính chậm (luồng nền xong
    sớm) đều cho cùng cặp đã kiểm và cùng bản đồ, và giống Upload."""
    import time

    from webapp import pipeline as PL
    from webapp import stream as ST
    from webapp.mapping import stream_map as SM
    from webapp.segproc import Precomputed

    paths = _two_lane_flight(tmp_path)[0]
    monkeypatch.setattr(PL, "CACHE", tmp_path / "cache")
    obs = _stream_obs(paths)
    up = PL.run_flight(paths, tmp_path / "upload", Precomputed(obs, [], "fake", None, 0.0), "hsv")["summary"]
    compute = SM.StreamMapper._seal_compute
    runs = {}
    for tag, bg_s, main_s in (("bg_slow", 1.0, 0.0), ("main_slow", 0.0, 0.4)):
        def slow(self, job, workers, _s=bg_s):
            time.sleep(_s)
            return compute(self, job, workers)

        monkeypatch.setattr(SM.StreamMapper, "_seal_compute", slow)

        def seg(n, img, _s=main_s):
            time.sleep(_s)
            return obs[n]

        sess = ST.Session(ST.ImageReplay(paths, speed=0), tmp_path / tag, seg, "fake",
                          mapper_kw=dict(seal=4, resolve=3, delay=2, workers=2))
        r = sess.run()
        runs[tag] = (r["summary"], r["log"])
    (a, la), (b, lb) = runs["bg_slow"], runs["main_slow"]
    for x in ("pairs_tried", "pairs_live", "pairs_end"):
        assert a["timings"][x] == b["timings"][x], x
    for f in ("trees.json", "crowns.json", "placement.json"):
        assert (tmp_path / "bg_slow" / "result" / f).read_bytes() == (tmp_path / "main_slow" / "result" / f).read_bytes(), f
    assert a["quality"]["pieces"] == up["quality"]["pieces"] == 1 and a["n_trees"] == up["n_trees"]
    applied = [x["k"] for x in la if x.get("applied")]
    assert applied == [x["k"] for x in lb if x.get("applied")] == [k + 2 for k in (3, 7, 11, 15) if k + 2 < len(paths)]
    assert a["timings"]["seal_wait_s"] > 0.5 and b["timings"]["seal_wait_s"] < 0.3
    assert a["timings"]["seal_delay"] == 2


def test_match_pairs_concurrent_restores_opencv_threads(tmp_path):
    """Hai lượt kiểm cặp chạy cùng lúc (luồng chính và đóng khối nền): xong cả hai thì OpenCV trở lại số luồng cũ."""
    import threading

    import cv2

    from webapp.mapping import features as F
    from webapp.mapping import pairs as P

    paths = _two_lane_flight(tmp_path)[0][:6]
    feats = F.extract_many(paths, tmp_path / "cache")
    names = [p.name for p in paths]
    before = cv2.getNumThreads()
    cv2.setNumThreads(3)
    try:
        go = threading.Barrier(2)

        def run(cand):
            go.wait()
            for _ in range(3):
                P.match_pairs(names, feats, cand, workers=2)

        ths = [threading.Thread(target=run, args=(c,)) for c in ([(0, 1), (1, 2), (2, 3)], [(3, 4), (4, 5), (0, 2)])]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        assert cv2.getNumThreads() == 3
    finally:
        cv2.setNumThreads(before)


def test_stream_stop_keeps_what_was_flown(tmp_path, monkeypatch):
    """Bấm dừng giữa luồng: nguồn ngừng, khung đã tới vẫn được xử lý, lần bay dựng từ phần đã bay."""
    from webapp import pipeline as PL
    from webapp import stream as ST

    paths = _two_lane_flight(tmp_path)[0]
    monkeypatch.setattr(PL, "CACHE", tmp_path / "cache")
    obs = _stream_obs(paths)
    n = [0]

    def emit(kind, **k):
        if kind == "keyframe":
            n[0] += 1

    sess = ST.Session(ST.ImageReplay(paths, speed=50.0), tmp_path / "s", lambda nm, img: obs[nm], "fake", emit=emit,
                      should_stop=lambda: n[0] >= 4)
    s = sess.run()["summary"]
    assert s["stream"]["stopped"] and 4 <= s["stream"]["keyframes"] < len(paths)
    assert len(json.loads((tmp_path / "s" / "result" / "placement.json").read_text())["M"]) == s["stream"]["keyframes"]


def test_stream_in_child_same_map_and_stops(tmp_path, monkeypatch):
    """Jetson: phiên stream trong tiến trình con cho đúng bản đồ như trong tiến trình web; bấm dừng tới được con."""
    import threading

    from webapp import pipeline as PL
    from webapp import stream as ST
    from webapp.segproc import run_stream_in_child
    from webapp.tests._seg_fake import FakeModel

    paths = _two_lane_flight(tmp_path)[0][:5]     # một làn: mọi cặp nằm trong 4 ảnh liền sau, không phụ thuộc bỏ phiếu
    monkeypatch.setenv("COFSEG_STORAGE", str(tmp_path / "storage"))
    monkeypatch.setattr(PL, "CACHE", tmp_path / "storage" / "cache" / "sift")
    ST.Session(ST.ImageReplay(paths, speed=0), tmp_path / "ref", ST.model_segmenter(FakeModel("final", 6)), "fake").run()
    events = []
    job = dict(source=dict(kind="images", paths=[str(p) for p in paths], speed=0), out=str(tmp_path / "child"),
               kind="final", fold=6, estimator="hsv", factory="webapp.tests._seg_fake:FakeModel")
    r = run_stream_in_child(job, lambda kind, **k: events.append(kind), threading.Event())
    for f in ("trees.json", "crowns.json", "observations.json"):
        assert (tmp_path / "ref" / "result" / f).read_bytes() == (tmp_path / "child" / "result" / f).read_bytes(), f
    assert r["n"] == 5 and events.count("keyframe") == 5 and events[-1] == "phase"
    # dừng: giờ chụp cách nhau 1 s, phát nhanh gấp đôi; dừng ngay sau khung khoá đầu
    named = []
    for i, p in enumerate(paths):
        q = tmp_path / f"DJI_20260301075{300 + i:03d}_{i:04d}_D.png"
        q.write_bytes(p.read_bytes())
        named.append(q)
    stop = threading.Event()

    def emit(kind, **k):
        if kind == "keyframe":
            stop.set()

    job = dict(job, source=dict(kind="images", paths=[str(p) for p in named], speed=2.0), out=str(tmp_path / "stopped"))
    r = run_stream_in_child(job, emit, stop)
    assert r["summary"]["stream"]["stopped"] and r["n"] < 5


def test_stream_api_start_state_stop(env, tmp_path, monkeypatch):
    """API của chế độ Stream: ảnh tải lên phát như luồng, trạng thái trực tiếp, khung có tán, ảnh nhỏ, lần bay lưu như
    Upload (nguồn "stream"); thiếu tệp hay tốc độ lạ thì báo lỗi; nguồn bộ dữ liệu liệt kê được; người khác không xem
    được phiên."""
    import time as _t

    from webapp import pipeline as PL
    from webapp.tests._seg_fake import FakeModel

    env["auth"].add_user("op1", "password1", "viewer")
    c = _client(env)
    from webapp import realtime

    monkeypatch.setattr(realtime, "get_model", lambda kind, fold: FakeModel(kind, fold))
    monkeypatch.setattr(PL, "CACHE", tmp_path / "cache")
    c.post("/api/login", json={"username": "op1", "password": "password1"})
    paths = _two_lane_flight(tmp_path)[0][:5]
    files = [("files", (p.name, p.read_bytes(), "image/png")) for p in paths]
    assert c.post("/api/stream/start", data=dict(field="4", name="s1", speed="0")).status_code == 400
    assert c.post("/api/stream/start", data=dict(field="4", name="s1", speed="3"), files=files).status_code == 400
    r = c.post("/api/stream/start", data=dict(field="4", name="my stream", speed="0"), files=files)
    assert r.status_code == 200, r.text
    fid = r.json()["id"]
    t0 = _t.time()
    while c.get("/api/stream/state").json().get("running") and _t.time() - t0 < 120:
        _t.sleep(0.2)
    st = c.get("/api/stream/state").json()
    assert st["phase"] == "done" and st["final"] == fid and st["n_keyframes"] == 5 and len(st["M"]) == 5
    assert st["trees"] and len(st["keyframes"]) == 5 and "M" not in c.get(f"/api/stream/state?version={st['version']}").json()
    assert c.get("/api/stream/frame.jpg").content[:2] == b"\xff\xd8"
    assert c.get("/api/stream/thumb/0.jpg").status_code == 200 and c.get("/api/stream/thumb/99.jpg").status_code == 404
    f = c.get(f"/api/flights/{fid}").json()
    assert f["status"] == "done" and f["source"] == "stream" and f["n_images"] == 5 and f["name"] == "my stream"
    assert f["summary"]["stream"]["keyframes"] == 5
    assert [s["kind"] for s in c.get("/api/stream/sources").json()] == ["dataset"] * 6
    env["auth"].add_user("op2", "password2", "viewer")
    c2 = _client(env)
    c2.post("/api/login", json={"username": "op2", "password": "password2"})
    assert c2.get("/api/stream/state").json() == dict(running=False, idle=True)
