# edge/ — triển khai trên thiết bị biên

Chạy CoffeeSeg (phân đoạn tán, độ phủ hoa, dựng bản đồ ruộng, máy chủ web) trên thiết bị biên, và đo tốc độ, bộ nhớ,
điện, độ chính xác theo cùng một cách trên mọi máy. Code ứng dụng nằm ở `webapp/`. Thư mục này chỉ thêm phần cài
đặt, đo và đóng gói, nên không sửa `webapp/`.

| Thiết bị | Phần cứng | Cách chạy mạng | Phạm vi |
|---|---|---|---|
| Raspberry Pi 4 | 4 lõi Cortex-A72, 4 GB | ONNX Runtime CPU | Suy luận; dựng bản đồ với SIFT 2 luồng |
| Jetson Orin NX | 6 lõi Cortex-A78AE, GPU Ampere, 8 GB dùng chung | ONNX Runtime CUDA; TensorRT FP32, FP16 | Suy luận, dựng bản đồ, trọn web |
| Laptop (đối chứng) | RTX 4060 Laptop, 20 luồng CPU | ONNX Runtime CPU, CUDA; TensorRT FP32, FP16 | Mốc so sánh |

Mọi máy dùng cùng 18 file ONNX FP32 (3 mô hình × 6 fold) trong `webapp/models/`. TensorRT chạy qua bộ TensorRT của ONNX
Runtime trên chính các file đó.

Các file ONNX không vào git. Tạo chúng bằng `python -m webapp.tools.export_models export`, rồi `score` và `catalogue`
(xem mục *Mô hình và cách cập nhật* ở [`webapp/README.md`](../webapp/README.md)). Sau đó `python -m edge.pack --profile pi
<thư mục>` hoặc `--profile jetson` gom code, mô hình và ảnh đo vào một thư mục để chép sang thiết bị.

## Cấu trúc

| File | Nội dung |
|---|---|
| `bench_infer.py` | Đo suy luận theo đúng các bước của web, trên 120 ảnh (20 mỗi ruộng): thời gian từng bước, FPS, bộ nhớ, tải CPU/GPU, điện, nhiệt độ và xung, chạy bền; lưu đa giác tán để kiểm tương đương |
| `bench_map.py` | Dựng trọn bản đồ một lần bay bằng pipeline của web; thời gian từng bước, bộ nhớ, điện, chất lượng bản đồ so với luật đặt trước |
| `compare.py` | Kiểm tương đương đầu ra giữa hai lượt (ghép tán theo IoU mặt nạ) |
| `score_trt.py` | Chấm mAP khi chạy bằng TensorRT FP32/FP16, bằng đúng bộ chấm của benchmark; in bảng ONNX FP32 / TensorRT FP32 / FP16 |
| `runtime.py` | Gắn TensorRT vào ONNX Runtime, lưu engine vào cache |
| `sysmon.py` | Thông tin thiết bị, lấy mẫu tài nguyên: `/proc`, `tegrastats` (Jetson), `vcgencmd` (Pi), NVML (GPU rời) |
| `pack.py` | Gom gói chép sang thiết bị, giữ bố cục repo, không bao giờ kèm `webapp/storage/` |
| `requirements/` | Phiên bản ghim của từng bộ |
| `setup/` | Cài đặt cho [Raspberry Pi 4](setup/raspberry-pi-4.md) và [Jetson Orin NX](setup/jetson-orin-nx.md); `jetson_power.sh` lưu, đổi và trả chế độ công suất |

## Bộ phiên bản

Phép so giữa hai máy chỉ đặt cạnh nhau những lượt dùng cùng một bộ phiên bản.

| Bộ | Python | torch | ONNX Runtime | Dùng cho |
|---|---|---|---|---|
| CPU (`cpu.txt`) | 3.12.16 | 2.11.0 CPU | 1.23.2 | Pi, CPU Jetson, CPU laptop |
| GPU (`gpu-jetson.txt`, `gpu-x86.txt`) | 3.10.12 | 2.8.0 (CUDA 12.6) | 1.23.0 GPU, TensorRT 10.3 | GPU Jetson, GPU laptop |

Bộ GPU dùng Python 3.10 vì trên JetPack 6, torch và ONNX Runtime chạy GPU chỉ có cho Python 3.10. Ảnh hưởng của việc
đổi bộ phiên bản được đo riêng, bằng cách chạy cùng phép đo trên cùng một máy với hai bộ.

## Đo

Chạy từ gốc repo, hoặc từ gốc gói đã chép sang thiết bị:

```
python -m edge.bench_infer --label <tên> --device gpu --runtime ort        # ort | trt32 | trt16; --device cpu cho CPU
python -m edge.bench_map   --label <tên> --flight f6 --device gpu
python -m edge.compare     --ref runs/edge/<mốc> runs/edge/<lượt> ...
python -m edge.score_trt   --runtime trt16 && python -m edge.score_trt --table
```

Kết quả ghi ở `runs/edge/<tên>/` (`result.json`, `monitor.csv`, đa giác tán). Các chỉ số:
- thời gian từng bước, với trung bình, độ lệch chuẩn, trung vị, p95, p99;
- FPS mạng và FPS cả lượt, tính theo trung bình;
- thời gian nạp mô hình, lượt lạnh và thời gian dựng engine;
- RAM tiến trình, bộ nhớ cả máy, bộ nhớ GPU, swap;
- tải CPU và GPU;
- công suất và J/ảnh: Jetson đo cả bo, laptop chỉ đo GPU;
- nhiệt độ, xung, và tính hợp lệ của lượt đo.

Lượt đo **hợp lệ** khi: trên Jetson xung không tụt; trên Pi cờ hãm xung là `0x0`; trên mọi máy swap không tăng trong
lúc đo.

## Kết quả (21/11/2026)

Mô hình cuối (trò 0,25 + chắt lọc + AG1), ảnh 2560×1440, cỡ vào 1024, trung vị trên 120 ảnh của 6 ruộng.
- **Jetson:** MAXN, xung khoá tối đa.
- **Laptop:** Best performance.
- **Pi:** số đo ngày 18/11, bằng Python 3.13 của hệ điều hành, trước khi có bộ phiên bản CPU (Python 3.12.16). Dòng
  của Pi vì vậy chỉ để tham khảo, không phải phép so cùng bộ phiên bản như các dòng khác.

"Cả lượt" tính từ lúc đọc ảnh tới hết độ phủ hoa.

| Thiết bị | Cách chạy | Mạng (ms, FPS) | Cả lượt (ms, FPS) | RAM tiến trình |
|---|---|---|---|---|
| Jetson Orin NX | TensorRT FP16 | 10,7 (93) | 166 (6,2) | 4,2 GB |
| Jetson Orin NX | ONNX Runtime CUDA | 26,1 (38) | 180 (5,6) | 3,2 GB |
| Jetson Orin NX | ONNX Runtime CPU | 106 (9,4) | 288 (3,5) | 1,3 GB |
| Raspberry Pi 4 | ONNX Runtime CPU | 611 | 1 385 | 1,1 GB |
| Laptop RTX 4060 | ONNX Runtime CUDA | 22,4 (43) | 209 (4,8) | 1,7 GB |

**Độ chính xác giữ nguyên khi đổi cách chạy.** mask mAP@0.5:0.95 trung bình 6 ruộng thử (seed 0):
- ONNX FP32: 66,38;
- TensorRT FP32: 66,38;
- TensorRT FP16: 66,37.

Trên 120 ảnh, đầu ra của Jetson (CPU, GPU, TensorRT FP32, FP16) khớp đầu ra của laptop ở ít nhất 99,68% số tán, IoU mặt nạ trung bình ít nhất 0,998.

**Dựng trọn bản đồ** (106 ảnh, ruộng 4):

| Thiết bị | Thời gian | Ghi chú |
|---|---|---|
| Jetson | 6,3 phút | SIFT 6 luồng, có dùng tới zram |
| Raspberry Pi 4 | 25 phút | SIFT 2 luồng, dùng gần hết swap |
| Laptop | 5,8 phút | |

Chạy liên tục 10 phút trên Jetson: 5,85–5,90 FPS, không hạ xung, nhiệt độ đỉnh 60,5 °C.
