#!/usr/bin/env bash
# Chạy trọn đợt đo trên Jetson: cài hai môi trường, đo suy luận (ONNX Runtime GPU/CPU, TensorRT FP32/FP16), chạy bền,
# dựng bản đồ ruộng 6 và 4 (mỗi ruộng 3 lần), chấm mAP bằng TensorRT. Mỗi bước xong ghi dấu vào state/run/, chạy lại
# thì bỏ qua bước đã xong. Các lượt đo chờ tới khi máy ở MAXN và xung đã khoá (jetson_clocks); không cần sudo.
# Mọi file, cache và cấu hình nằm trong thư mục gói (~/coffeeseg).
#   cd ~/coffeeseg && nohup setsid bash edge/setup/run_jetson.sh > state/run_jetson.out 2>&1 < /dev/null &
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
ST="$ROOT/state/run"; LOG="$ROOT/logs"
mkdir -p "$ST" "$LOG"
export XDG_CACHE_HOME="$ROOT/.cache" XDG_CONFIG_HOME="$ROOT/.config" XDG_DATA_HOME="$ROOT/.local/share"
export PIP_CACHE_DIR="$ROOT/.cache/pip" UV_CACHE_DIR="$ROOT/.cache/uv" UV_PYTHON_INSTALL_DIR="$ROOT/python"
export UV_PYTHON_BIN_DIR="$ROOT/.local/bin" YOLO_CONFIG_DIR="$ROOT/.config/Ultralytics"
export MPLCONFIGDIR="$ROOT/.config/matplotlib" CUDA_CACHE_PATH="$ROOT/.cache/nv" PYTHONIOENCODING=utf-8
# venv có --system-site-packages thì Python cũng nạp gói trong ~/.local của tài khoản và xếp chúng TRƯỚC gói của venv;
# tắt đi để không lấy nhầm torch hay numpy cài sẵn của người khác.
export PYTHONNOUSERSITE=1
GPU="$ROOT/.venv/bin/python"; CPU="$ROOT/.venv_cpu/bin/python"; UV="$ROOT/uvtool/bin/uv"

say() { echo "$(date '+%F %T') $*" | tee -a "$ST/status.log"; }

locked() {  # MAXN và xung CPU, GPU bị khoá ở mức tối đa
  grep -q "pmode:0000" /var/lib/nvpmodel/status || return 1
  for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do
    [ "$(cat "$c/scaling_min_freq")" = "$(cat "$c/cpuinfo_max_freq")" ] || return 1
  done
  g=/sys/class/devfreq/17000000.gpu
  [ "$(cat $g/min_freq)" = "$(cat $g/max_freq)" ] || return 1
}

wait_locked() {
  until locked; do
    if [ ! -f "$ST/CHO_KHOA_XUNG" ]; then
      touch "$ST/CHO_KHOA_XUNG"; say "CHỜ: chưa ở MAXN với xung khoá; cần chạy: sudo jetson_clocks"
    fi
    sleep 60
  done
  if [ -f "$ST/CHO_KHOA_XUNG" ]; then rm -f "$ST/CHO_KHOA_XUNG"; say "xung đã khoá, chạy tiếp"; fi
}

step() {  # step <tên> <cần khoá xung: 0|1> <lệnh...>
  local name=$1 lock=$2; shift 2
  [ -f "$ST/$name.done" ] && return 0
  [ "$lock" = 1 ] && wait_locked
  say "BẮT ĐẦU $name"
  local t0; t0=$(date +%s)
  if "$@" > "$LOG/$name.log" 2>&1; then
    echo $(( $(date +%s) - t0 )) > "$ST/$name.done"; rm -f "$ST/$name.failed"
    say "XONG $name ($(( $(date +%s) - t0 )) s)"
  else
    local rc=$?; echo "$rc" > "$ST/$name.failed"; say "LỖI $name (rc=$rc), xem logs/$name.log"; return 1
  fi
}

env_gpu() {
  { [ -x "$GPU" ] || /usr/bin/python3 -m venv --system-site-packages "$ROOT/.venv"; } &&
  "$GPU" -m pip install --upgrade pip &&
  "$GPU" -m pip install --no-deps torch==2.8.0 torchvision==0.23.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 &&
  "$GPU" -m pip install --no-deps \
    https://github.com/ultralytics/assets/releases/download/v0.0.0/onnxruntime_gpu-1.23.0-cp310-cp310-linux_aarch64.whl &&
  "$GPU" -m pip install --no-deps -r edge/requirements/gpu-jetson.txt &&
  "$GPU" -m pip install -r edge/requirements/web.txt &&
  "$GPU" - <<'EOF'
import sys, torch, torchvision, onnxruntime as ort, tensorrt, cv2, numpy, ultralytics
assert ".venv" in torch.__file__ and ".venv" in numpy.__file__, (torch.__file__, numpy.__file__)
assert torch.cuda.is_available(), "torch không thấy CUDA"
p = ort.get_available_providers()
assert "TensorrtExecutionProvider" in p and "CUDAExecutionProvider" in p, p
x = torch.rand(256, 256, device="cuda"); assert float((x @ x).sum()) > 0
b = torch.rand(10, 2, device="cuda") * 100
torchvision.ops.nms(torch.cat([b, b + 10], 1), torch.rand(10, device="cuda"), 0.5)
cv2.SIFT_create()
print(sys.version.split()[0], torch.__version__, torch.version.cuda, torchvision.__version__, ort.__version__, p,
      tensorrt.__version__, cv2.__version__, numpy.__version__, ultralytics.__version__)
EOF
}

env_cpu() {
  { [ -x "$UV" ] || { /usr/bin/python3 -m venv "$ROOT/uvtool" && "$ROOT/uvtool/bin/pip" install uv==0.13.9; }; } &&
  "$UV" python install 3.12.16 &&
  { [ -x "$CPU" ] || "$UV" venv --managed-python --python 3.12.16 "$ROOT/.venv_cpu"; } &&
  "$UV" pip install --python "$CPU" --no-deps torch==2.11.0+cpu torchvision==0.26.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu &&
  "$UV" pip install --python "$CPU" --no-deps -r edge/requirements/cpu.txt &&
  "$CPU" -c "import sys, torch, onnxruntime, cv2, numpy, ultralytics; assert sys.version.startswith('3.12.16'); \
print(sys.version.split()[0], torch.__version__, onnxruntime.__version__, cv2.__version__, numpy.__version__, ultralytics.__version__)"
}

BI=(-m edge.bench_infer); BM=(-m edge.bench_map)
step env_gpu 0 env_gpu
step env_cpu 0 env_cpu

if [ -f "$ST/env_gpu.done" ]; then
  step j3_gpu_ort     1 "$GPU" "${BI[@]}" --label jetson_gpu_ort --device gpu
fi
if [ -f "$ST/env_cpu.done" ]; then
  step j1_cpu         1 "$CPU" "${BI[@]}" --label jetson_cpu --device cpu
fi
if [ -f "$ST/env_gpu.done" ]; then
  step j2_cpu_gpuset  1 "$GPU" "${BI[@]}" --label jetson_cpu_gpuset --device cpu --sizes 1024
  for rt in trt32 trt16; do
    step "build_$rt"  1 "$GPU" "${BI[@]}" --label "jetson_${rt}_build" --device gpu --runtime $rt --sizes 1024 --engines-only
    step "j_$rt"      1 "$GPU" "${BI[@]}" --label "jetson_gpu_$rt" --device gpu --runtime $rt --sizes 1024
  done
  step j6_sustain     1 "$GPU" "${BI[@]}" --label jetson_sustain --device gpu --kinds final --sizes 1024 --sustain-min 10 --skip-configs
  for f in f6 f4; do
    for i in 1 2 3; do
      step "map_${f}_$i" 1 "$GPU" "${BM[@]}" --label "jetson_map_${f}_$i" --flight $f --device gpu
    done
  done
  # Chấm mAP: đo thời gian bằng một lượt (mô hình cuối, ruộng 6, 48 ảnh); ước cả 36 lượt quá 6 giờ thì để laptop chấm.
  step score_probe 1 "$GPU" -m edge.score_trt --runtime trt16 --kinds final --folds 6
  if [ -f "$ST/score_probe.done" ]; then
    est=$(( $(cat "$ST/score_probe.done") * 850 * 6 / 48 ))
    if [ "$est" -le 21600 ]; then
      say "chấm trên Jetson: ước $est s"
      step score_trt32 1 "$GPU" -m edge.score_trt --runtime trt32
      step score_trt16 1 "$GPU" -m edge.score_trt --runtime trt16
    else
      touch "$ST/SCORE_ON_LAPTOP"; say "chấm trên laptop: ước $est s quá 6 giờ"
    fi
  fi
fi
say "HẾT DANH SÁCH"
touch "$ST/HET_DANH_SACH"
