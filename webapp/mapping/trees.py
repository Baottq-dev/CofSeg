"""Gộp các lượt thấy cùng một cây thành một cây; hai lượt của cùng một ảnh không bao giờ gộp.

Hai bước:
  1. Lượt nguyên (không chạm mép ảnh) của các ảnh khác nhau có tâm cách nhau dưới 1 m là một cây (luật Chương V),
     gộp tham lam từ cặp gần nhất. Tâm đã bù thị sai (parallax.py).
  2. Lượt chạm mép ảnh chỉ thấy một phần tán, tâm của nó lệch về phía trong ảnh nên không so bằng tâm được: lượt này
     gộp vào cây có đa giác chồng lên nó ít nhất IOS_MIN (phần giao / đa giác nhỏ hơn, trên mặt bằng), từ cặp chồng
     nhiều nhất. Không có bước này, mảnh tán ở mép ảnh thành một "cây" riêng nằm đè lên cây thật.
  3. (build.finish, sau crown_layer) mảnh chỉ có lượt chạm mép mà vẫn chưa gộp được nhưng nằm gần trọn trong tán của
     một cây nhìn trọn bên cạnh (đã nới khoảng lệch đặt ảnh) được nhập vào cây đó: absorb_cut_views.
Độ phủ của cây là trung bình độ phủ các lượt; mỗi cây giữ danh sách lượt để mở lại ảnh gốc.

Một lượt (observation) là dict: img, k (số thứ tự trong ảnh), c (tâm, mặt bằng), poly_img (polygon ở toạ độ ảnh),
poly_m (polygon trên mặt bằng), cut (chạm mép ảnh), crown_px, flower_px, coverage, score.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict

import cv2
import numpy as np

MERGE_M = 1.0
IOS_MIN = 0.4
NEAR_M = 2.5          # chỉ so đa giác của hai lượt có tâm cách nhau dưới khoảng này
IOS_RES = 0.02


def merge(obs: list[dict], merge_m: float = MERGE_M, ios_min: float = IOS_MIN, full_overlap: bool = True,
          pre_links=(), skip_pairs=frozenset(), use_position: bool = True, partner=None) -> list[dict]:
    """pre_links: các cặp lượt (i, j) gộp trước mọi cặp theo vị trí (merge_direct). skip_pairs: các cặp ảnh {A, B} mà luật
    vị trí bỏ qua (đã có phép đặt trực tiếp quyết định). use_position=False: chỉ gộp theo pre_links.
    partner: {(lượt, ảnh): lượt} tán mà phép đặt trực tiếp chỉ ra ở ảnh kia; cặp theo vị trí trái với nó bị bỏ."""
    if not obs:
        return []
    C = np.array([o["c"] for o in obs], float)
    full = [not o.get("cut", False) for o in obs]
    has_poly = all("poly_m" in o for o in obs)
    if has_poly:
        lo = [np.asarray(o["poly_m"]).min(0) for o in obs]
        hi = [np.asarray(o["poly_m"]).max(0) for o in obs]
    cell = max(merge_m, NEAR_M if has_poly else merge_m)
    grid = defaultdict(list)
    for i, c in enumerate(C):
        grid[(int(np.floor(c[0] / cell)), int(np.floor(c[1] / cell)))].append(i)
    by_dist, by_overlap = [], []
    for (gx, gy), lst in (grid.items() if use_position else ()):
        near = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in grid.get((gx + dx, gy + dy), [])]
        for i in lst:
            for j in near:
                if j <= i or obs[i]["img"] == obs[j]["img"]:
                    continue
                if skip_pairs and frozenset((obs[i]["img"], obs[j]["img"])) in skip_pairs:
                    continue
                if partner and (partner.get((i, obs[j]["img"]), j) != j or partner.get((j, obs[i]["img"]), i) != i):
                    continue
                d = float(np.hypot(*(C[i] - C[j])))
                if full[i] and full[j] and d < merge_m:
                    by_dist.append((d, i, j))
                elif (full_overlap or not (full[i] and full[j])) and has_poly and d < NEAR_M and not ((lo[i] > hi[j]).any() or (lo[j] > hi[i]).any()):
                    s = _ios(np.asarray(obs[i]["poly_m"], float), np.asarray(obs[j]["poly_m"], float), IOS_RES)
                    if s >= ios_min:
                        by_overlap.append((-s, i, j))
    parent = list(range(len(obs)))
    imgs = [{o["img"]} for o in obs]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, i, j in [(0, a, b) for a, b in pre_links] + sorted(by_dist) + sorted(by_overlap):
        ri, rj = find(i), find(j)
        if ri == rj or imgs[ri] & imgs[rj]:
            continue
        parent[ri] = rj
        imgs[rj] |= imgs[ri]
    groups = defaultdict(list)
    for i in range(len(obs)):
        groups[find(i)].append(i)
    return [_tree(obs, idx) for idx in groups.values()]


def contradicts(idx_a, idx_b, obs, partner) -> bool:
    """Gộp hai nhóm lượt có trái với phép đặt trực tiếp không: một lượt của nhóm này, đưa sang ảnh của nhóm kia, rơi
    vào một tán khác (partner do merge_direct ghi)."""
    if not partner:
        return False
    for a in idx_a:
        for b in idx_b:
            if partner.get((a, obs[b]["img"]), b) != b or partner.get((b, obs[a]["img"]), a) != a:
                return True
    return False


def absorb_fragments(trees: list[dict], obs: list[dict], crowns: list[dict], kept_max: float = 0.5,
                     partner=None) -> tuple[list[dict], int, int]:
    """Cây chỉ gồm lượt chạm mép ảnh mà quá nửa đa giác nằm dưới tán của cây nhìn rõ hơn (kept < kept_max) là mảnh của
    cây bên cạnh, không phải cây riêng: nhập các lượt của nó vào cây che nó nhiều nhất (crowns[i]['under']) nếu hai cây
    không có chung ảnh; không nhập được thì bỏ (các lượt vẫn còn trong observations.json, chỉ không thuộc cây nào).
    Trả (cây mới, số mảnh đã nhập, số mảnh đã bỏ)."""
    frag = {i for i, (t, c) in enumerate(zip(trees, crowns))
            if c["kept"] < kept_max and all(obs[k]["cut"] for k in t["idx"])}
    if not frag:
        return trees, 0, 0
    imgs = [{obs[k]["img"] for k in t["idx"]} for t in trees]
    extra = defaultdict(list)
    merged = dropped = 0
    for i in sorted(frag, key=lambda i: crowns[i]["kept"]):
        u = crowns[i]["under"]
        if u is not None and u not in frag and not (imgs[i] & imgs[u]) and \
                not contradicts(trees[i]["idx"], trees[u]["idx"] + extra[u], obs, partner):
            extra[u] += trees[i]["idx"]
            imgs[u] |= imgs[i]
            merged += 1
        else:
            dropped += 1
    out = [(_tree(obs, t["idx"] + extra[i]) if extra[i] else t) for i, t in enumerate(trees) if i not in frag]
    return out, merged, dropped


CUT_GATE_M = 2.0      # mảnh cắt chỉ gộp vào cây nhìn trọn có tâm cách dưới khoảng này
CUT_TOL_M = 0.5       # nới đa giác của cây nhìn trọn thêm khoảng lệch đặt ảnh (sai số đặt ảnh p90 0,3–0,8 m)
CUT_INSIDE_MIN = 0.6  # phần đa giác của mảnh phải nằm trong vùng đã nới


def absorb_cut_views(trees: list[dict], obs: list[dict], gate_m: float = CUT_GATE_M, tol_m: float = CUT_TOL_M,
                     inside_min: float = CUT_INSIDE_MIN, res: float = 0.05, partner=None) -> tuple[list[dict], int]:
    """Cây chỉ có lượt chạm mép ảnh (n_full = 0) thường là mảnh của một cây mà ảnh khác thấy trọn: hai ảnh lệch nhau
    0,3–0,8 m và tâm của mảnh lệch về phía phần nhìn thấy, nên luật chồng IOS_MIN không gộp được. Mảnh được nhập vào cây
    nhìn trọn cùng mảng, tâm cách dưới gate_m, không chung ảnh, khi ít nhất inside_min đa giác của mảnh nằm trong hợp
    các đa giác nguyên của cây đó nới thêm tol_m. Mảnh không gộp được giữ là cây riêng.
    Trả (cây mới, số mảnh đã nhập)."""
    if not trees:
        return trees, 0
    C = np.array([t["c"] for t in trees], float)
    full = [t["n_full"] > 0 for t in trees]
    imgs = [{obs[k]["img"] for k in t["idx"]} for t in trees]
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(tol_m / res) + 1,) * 2)
    pad = tol_m + res * 2
    cand = []
    for i, t in enumerate(trees):
        if full[i]:
            continue
        frag = [np.asarray(obs[k]["poly_m"], float) for k in t["idx"]]
        for j in np.where(np.linalg.norm(C - C[i], axis=1) < gate_m)[0]:
            j = int(j)
            if not full[j] or trees[j]["piece"] != t["piece"] or imgs[i] & imgs[j]:
                continue
            whole = [np.asarray(obs[k]["poly_m"], float) for k in trees[j]["idx"] if not obs[k]["cut"]]
            lo = np.min([p.min(0) for p in frag + whole], axis=0) - pad
            hi = np.max([p.max(0) for p in frag + whole], axis=0) + pad
            sz = np.ceil((hi - lo) / res).astype(int) + 2
            mf, mw = np.zeros((sz[1], sz[0]), np.uint8), np.zeros((sz[1], sz[0]), np.uint8)
            cv2.fillPoly(mf, [np.round((p - lo) / res).astype(np.int32) for p in frag], 1)
            cv2.fillPoly(mw, [np.round((p - lo) / res).astype(np.int32) for p in whole], 1)
            a = int(mf.sum())
            if a == 0:
                continue
            inside = float((mf & cv2.dilate(mw, kern)).sum()) / a
            if inside >= inside_min:
                cand.append((-inside, i, j))
    extra, gone = defaultdict(list), set()
    for _, i, j in sorted(cand):
        if i in gone or imgs[i] & imgs[j] or contradicts(trees[i]["idx"], trees[j]["idx"] + extra[j], obs, partner):
            continue
        extra[j] += trees[i]["idx"]
        imgs[j] |= imgs[i]
        gone.add(i)
    out = [(_tree(obs, t["idx"] + extra[i]) if extra[i] else t) for i, t in enumerate(trees) if i not in gone]
    return out, len(gone)


DIRECT_IOS_MIN = 0.3  # gộp qua phép đặt trực tiếp: phần giao / đa giác nhỏ hơn, sau khi đưa tán sang ảnh kia
DIRECT_RES = 4        # lưới so đa giác: 1/4 điểm ảnh gốc


def merge_direct(obs: list[dict], pair_S: dict, W: int, H: int, k: float = 1.0, ios_min: float = DIRECT_IOS_MIN,
                 res: int = DIRECT_RES, position_fallback: bool = True, return_partner: bool = False):
    """Gộp lượt thành cây ưu tiên phép đặt trực tiếp của từng cặp ảnh thay cho vị trí trên mặt bằng chung.

    pair_S: {(A, B): S}, S (2 x 3) đưa toạ độ ảnh A sang ảnh B, ghép từ điểm khớp của riêng hai ảnh (pairs.verify).
    Tán ở A được đưa sang B qua S, có bù thị sai: điểm tán kéo về mặt đất theo hệ số k ở ảnh A, đi qua S, rồi đẩy ra
    lại ở ảnh B. Hai lượt a (ở A) và b (ở B) nối nhau khi b là tán chồng nhiều nhất lên ảnh của a ở B, a cũng là tán
    chồng nhiều nhất lên ảnh của b ở A (chiều ngược lại), và phần giao chiếm ít nhất ios_min đa giác nhỏ hơn. Hai ảnh
    không ghép trực tiếp được thì nối qua chuỗi các cặp trực tiếp. position_fallback: sau đó luật vị trí của merge() vẫn
    chạy, nhưng phép đặt trực tiếp có quyền phủ quyết: cặp theo vị trí bị bỏ khi một trong hai tán, đưa sang ảnh kia,
    rơi vào một tán khác (phần giao >= ios_min).
    Hai lượt của cùng một ảnh không bao giờ gộp."""
    if not obs:
        return ([], {}) if return_partner else []
    by_img = defaultdict(list)
    for i, o in enumerate(obs):
        by_img[o["img"]].append(i)
    K = np.vstack([[k, 0.0, (1 - k) * W / 2], [0.0, k, (1 - k) * H / 2], [0, 0, 1]])
    Ki = np.linalg.inv(K)

    gw, gh = W // res + 2, H // res + 2   # khung ảnh trên lưới 1/res

    def crop_mask(poly):
        """Mặt nạ của một đa giác, chỉ trong khung bao của nó (trên lưới 1/res): (x0, y0, mặt nạ, diện tích)."""
        q = np.round(np.asarray(poly, float) / res).astype(np.int32)
        x0, y0 = q.min(0)
        x1, y1 = q.max(0) + 1
        m = np.zeros((max(1, y1 - y0), max(1, x1 - x0)), np.uint8)
        cv2.fillPoly(m, [q - [x0, y0]], 1)
        return int(x0), int(y0), m, int(m.sum())

    def masks(img):
        return {i: crop_mask(obs[i]["poly_img"]) for i in by_img[img]}

    def best_hits(src, T, dst_masks):
        """Mỗi tán ở ảnh nguồn -> (tán chồng nhiều nhất ở ảnh đích, tỉ lệ giao / đa giác nhỏ hơn). Chỉ so trong phần
        giao của hai khung bao (nhanh hơn nhiều so với so cả khung ảnh, 22/11)."""
        out = {}
        for i in src:
            p = np.asarray(obs[i]["poly_img"], float) @ T[:2, :2].T + T[:2, 2]
            ax, ay, ma, a = crop_mask(p)
            ah, aw = ma.shape
            cx0, cy0 = max(ax, 0), max(ay, 0)            # chỉ giữ phần nằm trong khung ảnh đích
            cx1, cy1 = min(ax + aw, gw), min(ay + ah, gh)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            ma = ma[cy0 - ay:cy1 - ay, cx0 - ax:cx1 - ax]
            ax, ay, a = cx0, cy0, int(ma.sum())
            if a == 0:
                continue
            ah, aw = ma.shape
            best, bs = None, 0.0
            for j, (bx, by, mb, b) in dst_masks.items():
                bh, bw = mb.shape
                x0, y0 = max(ax, bx), max(ay, by)
                x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
                if x1 <= x0 or y1 <= y0 or b == 0:
                    continue
                inter = int((ma[y0 - ay:y1 - ay, x0 - ax:x1 - ax] & mb[y0 - by:y1 - by, x0 - bx:x1 - bx]).sum())
                if inter:
                    sc = inter / min(a, b)
                    if sc > bs:
                        best, bs = j, sc
            if best is not None:
                out[i] = (best, bs)
        return out

    links, partner = [], {}
    mcache = OrderedDict()   # mặt nạ tán của vài ảnh gần nhất (RAM nhỏ trên Jetson)
    for (A, B), S in pair_S.items():
        if not by_img[A] or not by_img[B]:
            continue
        S3 = np.vstack([np.asarray(S, float), [0, 0, 1]])
        T = Ki @ S3 @ K                       # tán ở A -> tán ở B
        Tb = np.linalg.inv(T)
        for n in (A, B):
            if n in mcache:
                mcache.move_to_end(n)
            else:
                mcache[n] = masks(n)
        while len(mcache) > 8:
            mcache.popitem(last=False)
        fwd = best_hits(by_img[A], T, mcache[B])
        bwd = best_hits(by_img[B], Tb, mcache[A])
        for src, dst_img, hits in ((by_img[A], B, fwd), (by_img[B], A, bwd)):
            for i, (j, sc) in hits.items():
                if sc >= ios_min:
                    partner[(i, dst_img)] = j
        for a, (b, s) in fwd.items():
            if s >= ios_min and bwd.get(b, (None, 0))[0] == a:
                links.append((-min(s, bwd[b][1]), a, b))
    pre = [(a, b) for _, a, b in sorted(links)]
    trees = merge(obs, pre_links=pre, partner=partner) if position_fallback else merge(obs, pre_links=pre, use_position=False)
    return (trees, partner) if return_partner else trees


def _tree(obs, idx):
    cov = float(np.mean([obs[i]["coverage"] for i in idx]))
    crown = float(np.mean([obs[i]["crown_px"] for i in idx]))
    c = np.mean([obs[i]["c"] for i in idx], axis=0)
    return dict(idx=list(idx), c=c, coverage=cov, crown_px=crown, flower_px=cov * crown,
                n_images=len(idx), n_full=sum(not obs[i]["cut"] for i in idx), piece=obs[idx[0]].get("piece", 0))


# ---- luật của nghiên cứu (phần giao >= 40% tán nhỏ hơn), chỉ để đối chiếu số cây ----

def _ios(pa, pb, res=0.05):
    lo = np.minimum(pa.min(0), pb.min(0))
    hi = np.maximum(pa.max(0), pb.max(0))
    sz = np.ceil((hi - lo) / res).astype(int) + 2
    ma = np.zeros((sz[1], sz[0]), np.uint8)
    mb = np.zeros_like(ma)
    cv2.fillPoly(ma, [np.round((pa - lo) / res).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round((pb - lo) / res).astype(np.int32)], 1)
    sa, sb = int(ma.sum()), int(mb.sum())
    if min(sa, sb) == 0:
        return 0.0
    return float((ma & mb).sum()) / min(sa, sb)


def merge_by_overlap(obs: list[dict], ios_min: float = 0.4) -> int:
    """Số cây theo luật của nghiên cứu bản đồ; cần o['poly_m'] (polygon trên mặt bằng, mét)."""
    C = np.array([o["c"] for o in obs])
    grid = defaultdict(list)
    for i, c in enumerate(C):
        grid[(int(c[0] // 2.0), int(c[1] // 2.0))].append(i)
    cand = []
    for (gx, gy), lst in grid.items():
        near = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in grid.get((gx + dx, gy + dy), [])]
        for i in lst:
            for j in near:
                if j <= i or obs[i]["img"] == obs[j]["img"] or np.linalg.norm(C[i] - C[j]) >= 2.0:
                    continue
                s = _ios(obs[i]["poly_m"], obs[j]["poly_m"])
                if s >= ios_min:
                    cand.append((-s, i, j))
    cand.sort()
    parent = list(range(len(obs)))
    imgs = [{o["img"]} for o in obs]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, i, j in cand:
        ri, rj = find(i), find(j)
        if ri == rj or imgs[ri] & imgs[rj]:
            continue
        parent[ri] = rj
        imgs[rj] |= imgs[ri]
    return len({find(i) for i in range(len(obs))})
