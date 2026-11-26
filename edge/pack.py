"""Gom đúng các file một thiết bị cần vào một thư mục, giữ bố cục của repo, để chép sang bằng một lệnh.

Không bao giờ chép webapp/storage/ (tài khoản, cơ sở dữ liệu, file mật khẩu thử).

    python -m edge.pack --profile pi     F:/goi_pi       # đo suy luận: 120 ảnh, 18 file ONNX, code cần thiết
    python -m edge.pack --profile jetson F:/goi_jetson   # thêm: ảnh ruộng 4 và 6 để dựng bản đồ, trọn webapp/
    python -m edge.pack --profile jetson --scoring F:/goi_jetson   # thêm: ruộng thử của 6 fold + bộ chấm
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIELDS = range(1, 7)
SKIP_DIRS = {"__pycache__", "storage", "tests", ".pytest_cache"}


def _tree(src: Path, suffixes: tuple[str, ...] | None = None) -> list[Path]:
    out = []
    for p in src.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS):
            if suffixes is None or p.suffix in suffixes:
                out.append(p)
    return out


def files_for(profile: str, scoring: bool, per_field: int) -> list[Path]:
    from edge.bench_infer import pick_images

    files = _tree(ROOT / "edge")
    if profile == "pi":
        web = [ROOT / "webapp" / f for f in ("__init__.py", "config.py", "model.py", "flower.py", "flower_core.py",
                                             "pipeline.py")]
        web += _tree(ROOT / "webapp/mapping", (".py",))
    else:  # trọn web để chạy máy chủ trên thiết bị, trừ storage/
        web = [p for p in _tree(ROOT / "webapp") if p.suffix != ".onnx"]
    files += web + [ROOT / "webapp/models/catalogue.json"]
    files += [ROOT / f"webapp/models/{k}_f{f}.onnx" for k in ("final", "yolo26n", "base") for f in FIELDS]
    sel = pick_images(ROOT, per_field)
    files += [p for k in FIELDS for p in sel[k]]
    if profile == "jetson":
        for k in (4, 6):  # dựng trọn bản đồ: mọi ảnh của lần bay
            files += sorted((ROOT / f"data/export/field/f{k}/images/test").glob("*.jpg"))
    if scoring:
        for k in FIELDS:
            d = ROOT / f"data/export/field/f{k}"
            files += [d / "data.yaml", d / "fold.json", d / "annotations/instances_test.json"]
            files += sorted((d / "images/test").glob("*.jpg")) + sorted((d / "labels/test").glob("*.txt"))
        files += _tree(ROOT / "benchmark/yolo/cofseg", (".py",)) + [ROOT / "benchmark/yolo/evaluate.py"]
        files += _tree(ROOT / "benchmark/yolo/configs/eval") + _tree(ROOT / "distill", (".py",))
        files += _tree(ROOT / "distill/configs/eval")
    seen, out = set(), []
    for f in files:
        if f.exists() and f not in seen and "storage" not in f.relative_to(ROOT).parts:
            seen.add(f)
            out.append(f)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--profile", choices=("pi", "jetson"), required=True)
    ap.add_argument("--scoring", action="store_true", help="kèm dữ liệu và bộ chấm mAP (chỉ cần nếu chấm trên máy)")
    ap.add_argument("--per-field", type=int, default=20)
    ap.add_argument("dest", type=Path)
    a = ap.parse_args()
    files = files_for(a.profile, a.scoring, a.per_field)
    total = 0
    for f in files:
        d = a.dest / f.relative_to(ROOT)
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, d)
        total += f.stat().st_size
    print(f"{len(files)} file, {total / 1024 ** 2:.0f} MB -> {a.dest} (không có webapp/storage/)")


if __name__ == "__main__":
    main()
