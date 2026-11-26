# Jetson Orin NX: cài, đo và chạy web

Đã kiểm trên: Jetson Orin NX 8 GB (Engineering Reference Developer Kit), JetPack 6.2.2 (L4T R36.5.0), Ubuntu 22.04,
CUDA 12.6, cuDNN 9.3, TensorRT 10.3, RAM 7,4 GiB dùng chung CPU và GPU, NVMe.

Hai môi trường, mỗi môi trường một việc:

| Môi trường | Python | Dùng cho |
|---|---|---|
| `.venv` (bộ GPU) | 3.10.12 của hệ thống | GPU: ONNX Runtime CUDA, TensorRT FP32/FP16, dựng bản đồ, máy chủ web |
| `.venv_cpu` (bộ CPU) | 3.12.16 (uv) | So CPU với Raspberry Pi và laptop trên cùng bộ phiên bản |

Trên JetPack 6, chỉ Python 3.10 có torch và ONNX Runtime chạy GPU, nên bộ GPU không đổi sang 3.12 được.

## 1. Chép gói

```
python -m edge.pack --profile jetson <thư_mục_gói>            # thêm --scoring nếu chấm mAP trên Jetson
scp -r <thư_mục_gói>/. <user>@<jetson>:~/coffeeseg/
```

## 2. Bộ GPU

`--system-site-packages` để thấy TensorRT của JetPack. Đặt `PYTHONNOUSERSITE=1`, vì nếu không, gói trong `~/.local` của
tài khoản (vd một bản torch khác) được nạp trước gói của venv.

```
sudo apt update && sudo apt install -y python3-venv python3-pip
cd ~/coffeeseg && export PYTHONNOUSERSITE=1
/usr/bin/python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install --upgrade pip
pip install --no-deps torch==2.8.0 torchvision==0.23.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
pip install --no-deps https://github.com/ultralytics/assets/releases/download/v0.0.0/onnxruntime_gpu-1.23.0-cp310-cp310-linux_aarch64.whl
pip install --no-deps -r edge/requirements/gpu-jetson.txt
pip install -r edge/requirements/web.txt          # chỉ cần cho máy chủ web
python -c "import torch, onnxruntime as ort, tensorrt; print(torch.__version__, torch.cuda.is_available(), ort.__version__, ort.get_available_providers(), tensorrt.__version__)"
```

Kết quả đúng: `2.8.0 True 1.23.0 ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider'] 10.3.0`.

## 3. Bộ CPU

```
cd ~/coffeeseg
python3 -m venv uvtool && uvtool/bin/pip install uv==0.13.9
export UV_PYTHON_INSTALL_DIR=~/coffeeseg/python UV_CACHE_DIR=~/coffeeseg/uv_cache
uvtool/bin/uv python install 3.12.16
uvtool/bin/uv venv --python 3.12.16 .venv_cpu
uvtool/bin/uv pip install --python .venv_cpu/bin/python --no-deps torch==2.11.0+cpu torchvision==0.26.0+cpu --index-url https://download.pytorch.org/whl/cpu
uvtool/bin/uv pip install --python .venv_cpu/bin/python --no-deps -r edge/requirements/cpu.txt
```

## 4. Chế độ công suất

Đo ở MAXN, xung khoá tối đa, giao diện desktop tắt. Chạy qua SSH; lưu trạng thái gốc trước và trả lại sau khi xong:

```
bash edge/setup/jetson_power.sh save
bash edge/setup/jetson_power.sh max
# ... đo, chạy web ...
bash edge/setup/jetson_power.sh restore
```

## 5. Đo

Bộ GPU (`source .venv/bin/activate`):

```
python -m edge.bench_infer --label jetson_gpu_ort --device gpu
python -m edge.bench_infer --label jetson_trt32_build --device gpu --runtime trt32 --sizes 1024 --engines-only
python -m edge.bench_infer --label jetson_gpu_trt32 --device gpu --runtime trt32 --sizes 1024
python -m edge.bench_infer --label jetson_trt16_build --device gpu --runtime trt16 --sizes 1024 --engines-only
python -m edge.bench_infer --label jetson_gpu_trt16 --device gpu --runtime trt16 --sizes 1024
python -m edge.bench_infer --label jetson_cpu_gpuset --device cpu --sizes 1024
python -m edge.bench_infer --label jetson_sustain --device gpu --kinds final --sizes 1024 --sustain-min 10 --skip-configs
python -m edge.bench_map --label jetson_map_f6_1 --flight f6 --device gpu        # lặp _2, _3; rồi f4
```

Bộ CPU (`source .venv_cpu/bin/activate`):

```
python -m edge.bench_infer --label jetson_cpu --device cpu
```

## 6. Máy chủ web

Bộ GPU, từ `~/coffeeseg`:

```
python -m webapp.manage add-user <tên> --role admin      # hỏi mật khẩu
python -m webapp.server                                   # http://<jetson>:8800 trong mạng nội bộ
```

## 7. Trả máy

```
bash edge/setup/jetson_power.sh restore
rm -rf ~/coffeeseg
```
