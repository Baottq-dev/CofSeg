"""Cấu hình web: đường dẫn, giới hạn tải lên, cổng. Đổi bằng biến môi trường COFSEG_*."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
STORAGE = Path(os.environ.get("COFSEG_STORAGE", ROOT / "storage"))
FLIGHTS = STORAGE / "flights"
UPLOAD_TMP = STORAGE / "upload_tmp"
DB_PATH = STORAGE / "webapp.db"
MODELS = ROOT / "models"          # ngoài thư mục tĩnh, không phục vụ ra trình duyệt
STATIC = ROOT / "static"
HOST = os.environ.get("COFSEG_HOST", "0.0.0.0")
PORT = int(os.environ.get("COFSEG_PORT", "8800"))

# Giới hạn tải lên (kế hoạch, mục 3)
ALLOWED_IMAGE = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO = {".mp4", ".mov"}
ALLOWED_ZIP = {".zip"}
MAX_IMAGE_BYTES = 40 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_VIDEO_BYTES = 2 * 1024 ** 3
MAX_VIDEO_SECONDS = 30 * 60
MAX_VIDEO_W, MAX_VIDEO_H = 4096, 2160   # cạnh dài, cạnh ngắn: video quay ngang hay dọc đều được
# Khung video đưa về cạnh dài này (giữ hướng ngang/dọc). Thước đo 10 m / 1707 px đặt cho ảnh 2560×1440 của bộ
# dữ liệu, nên khung cỡ khác sẽ sai mét; khung lớn hơn còn làm tăng RAM của phân đoạn và SIFT.
VIDEO_LONG_SIDE = 2560
MAX_UPLOAD_BYTES = 4 * 1024 ** 3
MAX_ZIP_FILES = 2000
MAX_ZIP_UNCOMPRESSED = 4 * 1024 ** 3
MAX_IMAGES_PER_FLIGHT = 2000
# Cách đặt ảnh: "auto" chọn dựng dần theo vị trí (mapping/incremental.py) khi lần bay không vừa RAM với cách hiện tại
# ("global": chỉ mục bỏ phiếu của cả lần bay, khoảng 28 MB mỗi ảnh); ép một cách bằng "global" hoặc "incremental".
MAP_MODE = os.environ.get("COFSEG_MAP_MODE", "auto")
# Cách gộp lượt tán thành cây (mapping/build.finish): "direct" qua phép đặt trực tiếp của từng cặp ảnh, có luật vị trí
# dự phòng (bạn chọn 22/11 sau khi so trên web); "position" là cách cũ, theo vị trí trên mặt bằng chung.
ASSOC = os.environ.get("COFSEG_ASSOC", "direct")
# Tìm láng giềng ở bước kiểm cặp (mapping/pairs.py): "auto" dùng khớp chính xác trên GPU khi torch có CUDA, không thì
# FLANN; "gpu" như auto; "flann" luôn dùng FLANN (cách trước 23/11). GPU nối thêm cặp thật, cho cùng một kết quả mọi lần
# chạy và nhanh hơn (Jetson khoảng 1,9 lần), đổi lại torch chiếm thêm khoảng 0,9 GB RAM trên Jetson.
MATCHER = os.environ.get("COFSEG_MATCHER", "auto")
# Xử lý lần bay (segproc.py): "auto" chạy phân đoạn và phần ghép bản đồ trong hai tiến trình con khi GPU dùng chung RAM
# với CPU (Jetson), để tiến trình web không giữ mô hình lẫn RAM của bước ghép, mỗi lần bay bắt đầu với RAM sạch (ruộng 4
# trên Jetson: SIFT 2 -> 4 luồng, 23/11); "child" luôn tiến trình con; "inline" luôn trong tiến trình web như trước 23/11
# (mô hình nạp sẵn lúc khởi động).
SEGMENT_PROCESS = os.environ.get("COFSEG_SEGMENT_PROCESS", "auto")

SESSION_HOURS = 12
COOKIE = "cofseg_session"
# Chỉ mở trong mạng LAN: IP ngoài các dải này bị chặn
PRIVATE_NETS = ["127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "::1/128", "fe80::/10"]

# Thư mục ảnh cho nguồn "thư mục ảnh" của trang thời gian thực: chỉ các thư mục trong danh sách này
REALTIME_FOLDERS = {f"Field {k} (dataset images)": REPO / f"data/export/field/f{k}/images/test" for k in range(1, 7)}
DEMO_DIR = STORAGE / "demo"


def ensure_dirs() -> None:
    for d in (STORAGE, FLIGHTS, UPLOAD_TMP, DEMO_DIR):
        d.mkdir(parents=True, exist_ok=True)
