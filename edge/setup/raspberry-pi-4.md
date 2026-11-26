# Raspberry Pi 4 (4 GB): cài và đo

Đã kiểm trên: Raspberry Pi 4 Model B Rev 1.5, Debian 13 (trixie) aarch64, RAM 4 GB, zram 2 GB, ổ USB, có quạt. Pi chỉ
chạy CPU (ONNX Runtime CPU), bộ phiên bản CPU (`edge/requirements/cpu.txt`, Python 3.12.16).

## 1. Chép gói (trên máy có repo)

```
python -m edge.pack --profile pi <thư_mục_gói>
scp -r <thư_mục_gói>/. <user>@<pi>:~/coffeeseg/
```

Gói giữ bố cục repo: `edge/`, phần code cần của `webapp/`, 18 file ONNX, 120 ảnh đo. Không có `webapp/storage/`.

## 2. Môi trường

Debian 13 chỉ có Python 3.13; Python 3.12.16 cài vào thư mục người dùng bằng `uv`, không đụng hệ thống.

```
cd ~/coffeeseg
python3 -m venv uvtool && uvtool/bin/pip install uv==0.13.9
export UV_PYTHON_INSTALL_DIR=~/coffeeseg/python UV_CACHE_DIR=~/coffeeseg/uv_cache
uvtool/bin/uv python install 3.12.16
uvtool/bin/uv venv --python 3.12.16 .venv312
uvtool/bin/uv pip install --python .venv312/bin/python --no-deps torch==2.11.0+cpu torchvision==0.26.0+cpu --index-url https://download.pytorch.org/whl/cpu
uvtool/bin/uv pip install --python .venv312/bin/python --no-deps -r edge/requirements/cpu.txt
source .venv312/bin/activate
python -c "import sys, torch, onnxruntime, cv2, numpy, ultralytics; print(sys.version.split()[0], torch.__version__, onnxruntime.__version__, cv2.__version__, numpy.__version__, ultralytics.__version__)"
```

Kết quả đúng: `3.12.16 2.11.0+cpu 1.23.2 5.0.0 2.4.4 8.4.143`.

## 3. Đo

```
python -m edge.bench_infer --label pi_cpu --device cpu --per-field 1 --sizes 1024 --kinds final   # thử nhanh
python -m edge.bench_infer --label pi_cpu --device cpu 2>&1 | tee pi_cpu.log                        # đủ: 3 mô hình x 4 cỡ x 120 ảnh
```

Dựng trọn bản đồ (chỉ khi cần; Pi 4 GB phải hạ SIFT xuống 2 luồng):

```
python -m edge.bench_map --label pi_map_f6 --flight f6 --device cpu --sift-workers 2
```

Kết quả nằm ở `runs/edge/<label>/`; chép thư mục đó về máy có repo.
