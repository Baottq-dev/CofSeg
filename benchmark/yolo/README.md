# YOLO-Seg — họ một giai đoạn

**Framework:** ultralytics 8.4.143 (`trainer: yolo`) · chạy được trên Linux và
Windows

Đại diện họ một giai đoạn, chạy được trên phần cứng nhúng. **YOLO26s-seg là
mô hình gốc của dự án**: các biến thể ở dưới và mô hình nhẹ trong `distill/`
đều so với nó, cùng seed. Cỡ **s** để so ngang với các model kia. Mask dựng từ
32 prototype ở stride 4 (~10 px ảnh gốc mỗi ô) rồi cắt theo box: mịn hơn ROI 28×28, nhưng ở chỗ tán chạm nhau mask dễ dính mép cây
bên. Thư mục giữ cả **họ** YOLO (v8, 11, 26; config riêng vì khác nhau ở phần
phát hiện), còn **cỡ** model thì đổi bằng `--model`.

## Cài đặt

Làm bước 0–2 của `benchmark/README.md`; model này không biên dịch gì nên không
cần CUDA toolkit. Rồi:

```bash
pip install -r benchmark/yolo/requirements.txt
python -c "
import torch, torchvision, ultralytics
from torchvision.ops import nms
b = torch.tensor([[0.,0.,10.,10.],[1.,1.,11.,11.]]).cuda(); s = torch.tensor([0.9,0.8]).cuda()
print('torch      ', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print('torchvision', torchvision.__version__, '| nms CUDA', nms(b,s,0.5).tolist())
print('ultralytics', ultralytics.__version__)"
```

Phải in đủ ba dòng, dòng đầu có `2.11.0+cu130 13.0`, dòng cuối `ultralytics
8.4.143`. Mỗi terminal mới chỉ cần `source /venv/cofseg/bin/activate`.
`requirements.txt` cố ý **không** cài `albumentations`: ultralytics tự bật thêm
một loạt phép tăng cường khi thấy gói này, và nó làm hai pipeline huấn luyện
khác nhau mà không dòng config nào ghi lại.

## Chạy

Từ **gốc repo**. `--data` nhận thư mục fold, `--name` chỉ là tên model (quy ước
ở `benchmark/README.md`). Lệnh dưới chạy bộ **field**, fold **f1**, seed 0; đổi
`f1` ở cả ba chỗ là ra fold khác, thêm `--seed 1` hoặc `--seed 2` vào lệnh train
là ra seed khác.

```bash
# 1. huấn luyện (khói: thêm --epochs 1 --fraction 0.05)
python benchmark/yolo/train.py --config benchmark/yolo/configs/train/yolo11s.yaml --data data/export/field/f1 --runs benchmark/yolo/runs --name yolo11s --workers 8

# 2. chấm bằng trọng số tốt nhất
RUN=$(ls -td benchmark/yolo/runs/train/*_yolo11s_field-f1_* | head -1)
python benchmark/yolo/evaluate.py --config benchmark/yolo/configs/eval/yolo11s.yaml --weights "$RUN/weights/best.pt" --data data/export/field/f1 --split test --runs benchmark/yolo/runs --name yolo11s

# 3. dự đoán + kết quả nhỏ
EV=$(ls -td benchmark/yolo/runs/eval/*_yolo11s_field-f1_* | head -1)
mkdir -p preds && cp "$EV/predictions.json" preds/yolo11s_field_f1.json
cp "$EV/metrics.json"   benchmark/yolo/results/yolo11s_field_f1_metrics.json
cp "$EV/per_region.csv" benchmark/yolo/results/yolo11s_field_f1_per_region.csv

# test của thư mục này
cd benchmark/yolo && python -m pytest tests
```

- Mọi tham số đều là cờ, mặc định nằm trong config (`imgsz 1024`, `batch 16`,
  `epochs 100`, `seed 0`). `--list-params` in danh sách (114 tham số của
  ultralytics), `--print-config` in config đã gộp mà không chạy, `--probe` chỉ
  dò VRAM. Bốn khoá bị khoá (`data`, `project`, `name`, `exist_ok`).
- `weights/best.pt` chọn theo mask AP thuần; `ultralytics/weights/best.pt` chọn
  theo fitness cộng cả chỉ số hộp nên không so được với ba model kia. Phép chấm
  `--native` (gọi thẳng `model.val()`) giữ để đối chiếu với báo cáo YOLO khác.
- `--degrees`, `--copy_paste`, `--patience` để 0 có chủ đích: ba model kia
  không có hai phép tăng cường đó và chạy đủ số epoch.
- `optimizer: auto` tự chọn AdamW và tự đặt `lr0`, nên `--lr0` tay không có tác
  dụng. `--workers` trên Windows tự về 0.
- Lúc chấm, `model.imgsz` phải bằng `--imgsz` lúc train. Bốn khoá `eval:`
  (`iou_thr`, `band_ratio`, `dilation_ratio`, `nsd_tau`) là định nghĩa của phép
  đo, đổi chúng thì số không còn so được với các model kia.

## Phiên bản và cỡ model (`--model`)

Model này **không đổi backbone được**; thứ đổi được là phiên bản và cỡ. `--list-models`
in danh sách. Tên trần mở rộng thành `weights/<tên>.pt` và ultralytics tự tải
nếu thiếu.

| họ | cỡ có trọng số COCO |
|---|---|
| `yolov8`, `yolo11`, `yolo26` | n s m l x |
| `yolov9` | c e |

```bash
python benchmark/yolo/train.py --config benchmark/yolo/configs/train/yolo11s.yaml --data data/export/field/f1 --runs benchmark/yolo/runs --model yolo11m-seg --workers 8
```

`yolo12-seg` không có trọng số COCO nên không so được. Cỡ `s` được chọn vì giới hạn
của bộ này là độ phân giải (lưới mặt nạ `imgsz/4`), không phải dung lượng
model; từ cỡ `m` trở lên chạy `--probe` lại vì `batch 16 @ imgsz 1024` chỉ đo
cho cỡ `s`.

## Biến thể của mô hình gốc

Ba nhóm dưới đây là 16 biến thể của YOLO26s-seg đã thử (loss, kiến trúc, tăng
cường), mỗi biến thể chạy seed 0 trên 6 fold rồi so với mô hình gốc cùng seed.
Chỉ **8 phép xoay/lật** (`--aug ag1`) được giữ, và nằm trong cấu hình cuối của
`distill/`. Kết quả từng biến thể: `results/ket_qua_tat_ca_luot_chay.xlsx` ở gốc
repo.

### Hàm loss (`--loss`)

Không có `--loss` thì train bằng loss gốc của ultralytics; bảng benchmark luôn
chạy như vậy. Biến thể chỉ bật bằng cờ (khối `loss:` trong config hay
`--set loss.use=...` bị chặn), mỗi lượt một biến thể.

```bash
python benchmark/yolo/train.py --config benchmark/yolo/configs/train/yolo26s.yaml --list-losses
python benchmark/yolo/train.py --config benchmark/yolo/configs/train/yolo26s.yaml --data data/export/field/f1 --loss dice --set loss.dice.weight=2
```

| biến thể | làm gì | tham số (mặc định) |
|---|---|---|
| `mask_iou` | điểm phân loại học **IoU mặt nạ** (cắt bằng hộp dự đoán) thay cho CIoU của hộp | `mix` 1.0, `warmup_epochs` 5, `heads` both \| o2o |
| `dice` | cộng **Dice** vào BCE của mặt nạ từng tán | `weight` 1.0 (0 = y hệt gốc) |
| `ncb` | BCE mặt nạ với **nhãn mềm** theo tỉ lệ phủ của từng ô lưới mặt nạ; tự đặt `mask_ratio 1` | `sigma` 2.4 (px, Gauss làm mềm nhãn) |
| `vfl` | **Varifocal** thay BCE của điểm, chỉ ở đầu một-nhiều | `alpha` 0.75, `gamma` 2.0 |
| `boundary` | BCE mặt nạ + λ·**Boundary loss** (khoảng cách có dấu tới biên nhãn) | `weight` 0.1, `clip` 5, `start_epoch` 10, `ramp_epochs` 10 |
| `repgt` | CIoU + λ·**RepGT**: phạt hộp lấn sang tán bên cạnh, chỉ ở đầu một-nhiều | `weight` 0.5, `sigma` 0.5 |
| `alpha_ciou` | **α-CIoU** thay CIoU trong loss hộp, cả hai đầu | `alpha` 3.0 (1 = y hệt gốc) |
| `lm1` | đẩy điểm của ứng viên vẽ đúng mỗi tán vượt mức điểm của nền trong ảnh, chỉ ở đầu một-nhiều | `weight` 0.5, `margin` 1.0, `k` 3, … |
| `lm3` | α-CIoU chỉ cho tán đã chắc (điểm và CIoU vượt ngưỡng), tán yếu giữ CIoU gốc | `alpha` 3.0, `tau_s` 0.6, `tau_u` 0.7, `kappa` 0.05 |

`--list-losses` in đủ tham số và giải thích của từng biến thể (có thêm `nosem`,
đối chứng của một thử nghiệm không đưa vào báo cáo).

Tên thư mục run mang hậu tố (`..._yolo26s-seg-dice_field-f1_...`, tham số khác
mặc định cũng vào tên); `summary.json` ghi khối `loss`, `loss_<tên>.csv` cạnh
nó ghi từng epoch. Checkpoint vẫn là YOLO-Seg chuẩn, chấm bằng đúng lệnh chấm
cũ. Viết cho ultralytics 8.4.143; phiên bản khác thì `--loss` dừng ngay.

### Tăng cường thêm (`--aug`)

Không có `--aug` thì dataset và chuỗi tăng cường là của ultralytics, đúng như
mô hình gốc. Như `--loss`, phép thêm chỉ bật bằng cờ; tham số chỉnh bằng
`--set aug.<tên>.<tham số>=<giá trị>`, `--list-augs` in đủ.

| phép | làm gì | tham số (mặc định) |
|---|---|---|
| `ag1` | **8 phép xoay/lật**: thêm phép chuyển vị (đổi trục x, y) sau hai phép lật có sẵn, nên đủ 8 phần tử của nhóm đối xứng hình vuông, mỗi phần tử xác suất 1/8 | `p` 0.5 |
| `pa1` | dán tán cùng ruộng **nằm dưới** các tán có nhãn, chạm một tán đích; nhãn của tán dán là phần nhìn thấy | `p` 0.5, `k_min` 2, `k_max` 4, `c_lo` 0.2, `c_hi` 0.5, `hid` 0.5 |
| `ag4` | đối chứng của `pa1`: dán cùng kiểu, nhưng tán dán cách mọi tán ít nhất `gap` px, không chạm | `p` 0.5, `k_min` 2, `k_max` 4, `gap` 25 |

Ghép bằng `+`, ví dụ `--aug ag1+pa1`; `pa1` và `ag4` không đi chung được.

```bash
python benchmark/yolo/train.py --config benchmark/yolo/configs/train/yolo26s.yaml --data data/export/field/f1 --aug ag1
```

### Đầu mặt nạ động (`configs/train/yolo26s-dyn.yaml`)

Đầu gốc dựng mặt nạ mỗi tán bằng tổ hợp tuyến tính 32 prototype rồi cắt sát bằng
box. Đầu động giữ 32 prototype đó (cả trọng số COCO) làm đặc trưng, nhưng mỗi anchor
sinh 361 tham số của một mạng 1×1 nhỏ kiểu CondInst chạy trên [prototype, toạ
độ tương đối so với anchor], và mặt nạ được giữ trong cửa sổ box × 1.5 thay vì
cắt sát box. Thêm khoảng 0,07 M tham số. Chỉ dùng với YOLO26-seg; bật bằng file
config riêng, không dùng chung với `--loss`:

```bash
python benchmark/yolo/train.py --config benchmark/yolo/configs/train/yolo26s-dyn.yaml --data data/export/field/f1
python benchmark/yolo/evaluate.py --config benchmark/yolo/configs/eval/yolo26s.yaml --weights runs/train/<...>_yolo26s-seg-dyn_field-f1_i1024b16e100/weights/best.pt --data data/export/field/f1 --split test
```

Khoá `mask_head`: `dims` (`[8, 8]`; `[]` = một lớp tuyến tính như gốc), `coords`
(`true`), `window` (`1.5`; `1.0` = cắt sát như gốc), `max_pos` (`64`). Lượt chấm
tự nhận ra checkpoint đầu động và mang hậu tố `-dyn`. Checkpoint chứa lớp của
`cofseg/training/dyn_head.py` nên phải nạp từ thư mục này; chưa hỗ trợ export
ONNX/TensorRT.

### Prototype phân giải cao + nhãn mặt nạ mềm (`configs/train/yolo26s-gpr.yaml`)

Prototype ở stride 2 thay vì 4, lấy mẫu lại có dẫn hướng
(`cofseg/training/gpr_head.py`), học với nhãn mềm theo tỉ lệ phủ như `--loss ncb`.
Mọi thứ khác lấy nguyên từ `yolo26s.yaml`. Chấm bằng config chấm của `yolo26s`;
lượt chấm tự nhận ra checkpoint và mang hậu tố `-gpr`.

```bash
python benchmark/yolo/train.py --config benchmark/yolo/configs/train/yolo26s-gpr.yaml --data data/export/field/f1
```

## Kết quả (runs)

Kết quả train và chấm của YOLO (`runs/`) lưu trên Drive:
**[YOLO](https://drive.google.com/drive/folders/19e6Cv8VQQ0PWtqSl616A7x_e-RhaCgA0?usp=sharing)**.
Kết quả các biến thể (loss, đầu mặt nạ động…) ở một thư mục
riêng: **[cải tiến YOLO](https://drive.google.com/drive/folders/19Gz3wBCKW1spDIwD_WQC2H04JbMcaQan?usp=drive_link)**.
Bố cục thư mục run và cách gộp bảng xem mục *Kết quả (runs)* ở
`benchmark/README.md`; file nhỏ cần commit chép vào `results/`.

## Ghi chú

- Chạy được trên Windows mà không cần thêm bước nào; trainer tự đặt `workers 0`.
- `mask_ratio 4` (mặc định) cho lưới mặt nạ `imgsz/4` = 256 ô ở imgsz 1024, tức
  ~10 px ảnh gốc mỗi ô.
- Phần chấm điểm (`cofseg/metrics/`, `cofseg/evaluation/`, `cofseg/datasets/`)
  phải giống hệt ba thư mục model kia.
