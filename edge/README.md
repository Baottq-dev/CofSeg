# edge/ — triển khai trên thiết bị biên

Chạy CoffeeSeg (phân đoạn tán, độ phủ hoa, dựng bản đồ ruộng, máy chủ web) trên thiết bị biên, và đo tốc độ, bộ nhớ,
độ chính xác theo cùng một cách trên mọi máy. Code ứng dụng nằm ở `webapp/`. Thư mục này chỉ thêm phần cài đặt, đo và
đóng gói, nên không sửa `webapp/`.

| Thiết bị | Phần cứng | Cách chạy mạng | Phạm vi |
|---|---|---|---|
| Raspberry Pi 4 | 4 lõi Cortex-A72, 3,7 GiB bộ nhớ | ONNX Runtime CPU | Phân đoạn và dựng bản đồ |
| Jetson Orin NX | 6 lõi Cortex-A78AE, GPU Ampere, 7,4 GiB bộ nhớ dùng chung cho CPU và GPU | ONNX Runtime CUDA; TensorRT FP32, FP16 | Phân đoạn, dựng bản đồ, trọn ứng dụng web |
| Laptop (đối chứng) | RTX 4060 Laptop, 20 luồng CPU | ONNX Runtime CPU, CUDA; TensorRT FP32, FP16 | Trọn ứng dụng web, mốc so sánh |

Mọi máy dùng cùng 18 file ONNX FP32 (3 mô hình × 6 fold) trong `webapp/models/`: Final model, YOLO26n-seg và mô hình
gốc YOLO26s-seg. TensorRT chạy qua bộ TensorRT của ONNX Runtime trên chính các file đó.

Các file ONNX không vào git. Tạo chúng bằng `python -m webapp.tools.export_models export`, rồi `score` và `catalogue`
(xem mục *Mô hình và cách cập nhật* ở [`webapp/README.md`](../webapp/README.md)). Sau đó `python -m edge.pack --profile pi
<thư mục>` hoặc `--profile jetson` gom code, mô hình và ảnh đo vào một thư mục để chép sang thiết bị.

## Cấu trúc

| File | Nội dung |
|---|---|
| `bench_infer.py` | Đo suy luận theo đúng các bước của web, trên 120 ảnh (20 mỗi ruộng): thời gian từng bước, FPS, bộ nhớ, tải CPU/GPU, nhiệt độ và xung, chạy bền; lưu đa giác tán để kiểm tương đương |
| `bench_map.py` | Dựng trọn bản đồ một lần bay bằng pipeline của web; thời gian từng bước, bộ nhớ, chất lượng bản đồ so với luật đặt trước |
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
- FPS mạng và FPS cả lượt;
- thời gian nạp mô hình, lượt lạnh và thời gian dựng engine;
- RAM tiến trình, bộ nhớ cả máy, bộ nhớ GPU, swap;
- tải CPU và GPU;
- nhiệt độ, xung, và tính hợp lệ của lượt đo.

Lượt đo **hợp lệ** khi: trên Jetson xung không tụt; trên Pi cờ hãm xung là `0x0`; trên mọi máy swap không tăng trong
lúc đo.

## Kết quả

**Điều kiện đo:**
- ba mô hình, ảnh 2560×1440, cỡ vào 1024 px, trung vị trên cùng 120 ảnh của 6 ruộng;
- Jetson ở chế độ công suất tối đa (MAXN), xung khoá tối đa; laptop ở chế độ Best performance;
- Pi đo bằng Python 3.13, khác bộ phiên bản của laptop và Jetson;
- cả 65 cấu hình đo đều hợp lệ: không tụt xung, swap không tăng.

**Thời gian mạng** chỉ tính lượt chạy mạng; **cả ảnh** tính từ lúc đọc ảnh tới hết độ phủ hoa (NMS, phóng mặt nạ,
đa giác, độ phủ hoa).

| Thiết bị, cách chạy | Final model | YOLO26n-seg | Mô hình gốc YOLO26s-seg |
|---|---:|---:|---:|
| *Thời gian mạng, ms (FPS)* | | | |
| Jetson GPU, ONNX Runtime | **26,1 (38,2)** | 32,1 (31,1) | 57,7 (17,3) |
| Jetson GPU, TensorRT FP16 | **10,7 (92,9)** | 12,8 (77,5) | 19,9 (50,3) |
| Jetson CPU | **105,6 (9,4)** | 133,2 (7,5) | 392,5 (2,5) |
| Raspberry Pi 4 CPU | **611** | 779 | 2 265 |
| Laptop GPU, ONNX Runtime | **22,4 (42,5)** | 27,2 (35,0) | 37,7 (25,9) |
| *Cả ảnh, ms* | | | |
| Jetson GPU, ONNX Runtime | **180** | 186 | 213 |
| Jetson GPU, TensorRT FP16 | **166** | 172 | 178 |
| Jetson CPU | **288** | 316 | 577 |
| Raspberry Pi 4 CPU | **1 385** | 1 547 | 3 047 |
| Laptop GPU, ONNX Runtime | **209** | 212 | 216 |
| *Bộ nhớ, MB* | | | |
| File ONNX (FP32) | **11** | 12 | 41 |
| Đỉnh tiến trình, Jetson GPU, ONNX Runtime | **3 209** | 3 545 | 3 873 |
| Đỉnh tiến trình, Jetson GPU, TensorRT FP16 | **4 178** | 4 382 | 4 536 |
| Đỉnh tiến trình, Jetson CPU | **1 322** | 1 336 | 1 551 |
| Đỉnh tiến trình, Raspberry Pi 4 | **1 139** | ≤ 1 178 | ≤ 1 345 |
| Đỉnh GPU, laptop, ONNX Runtime | **2 144** | 2 460 | 2 777 |

- Trên Pi, ba mô hình chạy lần lượt trong một tiến trình nên đỉnh bộ nhớ cộng dồn; chỉ số của Final model là của
  riêng nó. Pi không ghi FPS.
- Mạng của Final model nhanh gấp 2,2 lần mạng của mô hình gốc trên GPU của Jetson, nhưng cả ảnh chỉ nhanh gấp 1,18
  lần, vì các bước sau mạng tốn như nhau với mọi mô hình.

**Đầu ra không phụ thuộc thiết bị hay cách chạy:**
- trong cả 33 phép so, ít nhất 99,68% số tán khớp một-một, IoU mặt nạ trung bình ít nhất 0,998;
- TensorRT FP16 làm mAP@0.5:0.95 trung bình 6 ruộng đổi từ −0,01 đến +0,02 điểm so với FP32;
- Final model (seed 0): ONNX FP32 66,38, TensorRT FP32 66,38, TensorRT FP16 66,37.

**Chạy liên tục 10 phút trên Jetson:** 5,85–5,90 ảnh/s, nhiệt độ đỉnh 60,5 °C, không tụt xung.

**Trọn ứng dụng web trên Jetson**, mỗi lần bay trong hai tiến trình con (một phân đoạn, một dựng bản đồ):

| Lần bay | Số ảnh | Từ lúc tải lên tới khi lưu bản đồ |
|---|---:|---:|
| Ruộng 6 | 48 | 150 s |
| Ruộng 5 | 123 | 410 s |
| Ruộng 4 | 106 | 254 s |

- Tiến trình web giữ dưới 0,72 GB.
- Bước kiểm cặp ảnh, chủ yếu là bỏ phiếu trên CPU, lâu nhất: 50–64% thời gian.
- Một lần bay 850 ảnh (cả 6 ruộng) chạy xong trên Jetson nhờ chỉ mục bỏ phiếu chia khối vừa bộ nhớ trống. Chỉ mục
  nguyên khối cần khoảng 25 MB mỗi ảnh, tức khoảng 21 GB cho lần bay này, và làm máy chủ dừng vì hết bộ nhớ.
