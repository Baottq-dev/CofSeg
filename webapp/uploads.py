"""Kiểm file tải lên (Chương V, Security).

- Chỉ nhận JPEG/PNG, ZIP, MP4/MOV; ảnh phải mở được bằng Pillow, video phải đọc được từng khung.
- Giới hạn dung lượng mỗi file, tổng lô, số pixel ảnh, độ dài và độ phân giải video.
- ZIP: kiểm đường dẫn (không tuyệt đối, không "..") và số file, tổng dung lượng giải nén, trước khi
  giải; chỉ lấy file ảnh bên trong, không ghi ra ngoài thư mục của lần tải lên.
- Mọi file lưu với tên ngẫu nhiên; tên người gửi chỉ dùng để đọc giờ chụp DJI.
"""

from __future__ import annotations

import secrets
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import cv2
from PIL import Image

from . import config as C
from .pipeline import capture_time

Image.MAX_IMAGE_PIXELS = C.MAX_IMAGE_PIXELS


class UploadError(ValueError):
    pass


@dataclass
class Accepted:
    images: list[Path] = field(default_factory=list)       # đã lưu, tên ngẫu nhiên
    sort_name: dict[Path, str] = field(default_factory=dict)  # tên dùng để đọc giờ chụp
    videos: list[Path] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)


def _rand(ext: str) -> str:
    return secrets.token_hex(12) + ext


def _safe_label(name: str, i: int) -> str:
    """Tên hiển thị không lấy chuỗi người gửi: chỉ giữ dấu giờ DJI nếu có."""
    t = capture_time(name)
    if t:
        return f"DJI_{t[0]:%Y%m%d%H%M%S}_{t[1]:04d}"
    return f"image_{i:04d}"


def check_image(p: Path) -> None:
    if p.stat().st_size > C.MAX_IMAGE_BYTES:
        raise UploadError("image too large")
    try:
        with Image.open(p) as im:
            if im.format not in ("JPEG", "PNG"):
                raise UploadError("not a JPEG or PNG image")
            if im.width * im.height > C.MAX_IMAGE_PIXELS:
                raise UploadError("too many pixels")
            im.verify()
    except UploadError:
        raise
    except Exception as e:  # Pillow: DecompressionBombError, UnidentifiedImageError, ...
        raise UploadError(f"image cannot be opened ({type(e).__name__})") from None


def check_video(p: Path) -> dict:
    if p.stat().st_size > C.MAX_VIDEO_BYTES:
        raise UploadError("video too large")
    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            raise UploadError("video cannot be read (codec not supported or file damaged)")
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, fr = cap.read()
        if not ok or fr is None:
            raise UploadError("video has no readable frame")
        if max(w, h) > C.MAX_VIDEO_W or min(w, h) > C.MAX_VIDEO_H:
            raise UploadError(f"video resolution {w}×{h} is above the limit of {C.MAX_VIDEO_W}×{C.MAX_VIDEO_H} "
                              f"(or {C.MAX_VIDEO_H}×{C.MAX_VIDEO_W} upright)")
        dur = n / fps if fps > 0 else 0.0
        if dur > C.MAX_VIDEO_SECONDS:
            raise UploadError(f"video too long ({dur / 60:.0f} min, limit {C.MAX_VIDEO_SECONDS // 60} min)")
        return dict(width=w, height=h, fps=fps, frames=n, seconds=round(dur, 1))
    finally:
        cap.release()


def extract_zip(zp: Path, dest: Path, acc: Accepted, start: int) -> int:
    try:
        zf = zipfile.ZipFile(zp)
    except zipfile.BadZipFile:
        raise UploadError("ZIP archive cannot be read") from None
    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > C.MAX_ZIP_FILES:
            raise UploadError("too many files in the ZIP archive")
        if sum(i.file_size for i in infos) > C.MAX_ZIP_UNCOMPRESSED:
            raise UploadError("ZIP archive too large when extracted")
        for info in infos:
            pp = PurePosixPath(info.filename.replace("\\", "/"))
            if pp.is_absolute() or ".." in pp.parts or (pp.parts and ":" in pp.parts[0]):
                raise UploadError("ZIP archive contains an unsafe path")
        k = start
        for info in infos:
            name = PurePosixPath(info.filename.replace("\\", "/")).name
            ext = Path(name).suffix.lower()
            if ext not in C.ALLOWED_IMAGE:
                acc.rejected.append(f"{_safe_label(name, k)}: not an image")
                continue
            if info.file_size > C.MAX_IMAGE_BYTES:
                acc.rejected.append(f"{_safe_label(name, k)}: image too large")
                continue
            out = dest / _rand(".jpg" if ext in (".jpg", ".jpeg") else ".png")
            with zf.open(info) as src, open(out, "wb") as dst:  # tên đích do mình đặt, không theo zip
                while True:
                    b = src.read(1 << 20)
                    if not b:
                        break
                    dst.write(b)
            try:
                check_image(out)
            except UploadError as e:
                out.unlink(missing_ok=True)
                acc.rejected.append(f"{_safe_label(name, k)}: {e}")
                continue
            acc.images.append(out)
            acc.sort_name[out] = _safe_label(name, k)
            k += 1
    return k


def accept(files: list[tuple[str, Path]], dest: Path) -> Accepted:
    """files: (tên người gửi, file tạm đã nhận). Trả các file đã kiểm, lưu trong dest với tên ngẫu nhiên."""
    dest.mkdir(parents=True, exist_ok=True)
    acc = Accepted()
    total = sum(p.stat().st_size for _, p in files)
    if total > C.MAX_UPLOAD_BYTES:
        raise UploadError("upload too large")
    k = 0
    for name, tmp in files:
        ext = Path(name).suffix.lower()
        if ext in C.ALLOWED_ZIP:
            k = extract_zip(tmp, dest, acc, k)
            tmp.unlink(missing_ok=True)
        elif ext in C.ALLOWED_IMAGE:
            out = dest / _rand(".jpg" if ext in (".jpg", ".jpeg") else ".png")
            tmp.replace(out)
            try:
                check_image(out)
            except UploadError as e:
                out.unlink(missing_ok=True)
                acc.rejected.append(f"{_safe_label(name, k)}: {e}")
                continue
            acc.images.append(out)
            acc.sort_name[out] = _safe_label(name, k)
            k += 1
        elif ext in C.ALLOWED_VIDEO:
            out = dest / _rand(ext)
            tmp.replace(out)
            try:
                check_video(out)
            except UploadError as e:
                out.unlink(missing_ok=True)
                acc.rejected.append(f"video {len(acc.videos) + 1}: {e}")
                continue
            acc.videos.append(out)
        else:
            tmp.unlink(missing_ok=True)
            acc.rejected.append(f"file {k + 1}: type not accepted")
    if len(acc.images) > C.MAX_IMAGES_PER_FLIGHT:
        raise UploadError("too many images in one flight")
    if acc.images and acc.videos:
        raise UploadError("upload either images or one video, not both")
    if len(acc.videos) > 1:
        raise UploadError("upload one video per flight")
    return acc
