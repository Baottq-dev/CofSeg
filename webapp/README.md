# webapp/ — ứng dụng web bản đồ ra hoa

Ứng dụng web biến ảnh hoặc video của một lần bay trên một ruộng cà phê thành **bản đồ ra hoa của ruộng đó**:
- tán của từng cây vẽ bằng đa giác, tô màu theo độ phủ hoa của tán;
- một lớp độ tin cậy;
- đường viền của từng ảnh gốc.

Mọi lớp nằm trên một mặt bằng tương đối, ghép từ chính các ảnh. Mã của web tách riêng khỏi công cụ gán nhãn AgriLabel Studio (`app/`).

## Mục lục

- [Cài đặt và chạy](#cài-đặt-và-chạy)
- [Các trang](#các-trang)
- [Xử lý một lần bay](#xử-lý-một-lần-bay-pipelinepy)
- [Stream](#stream-streampy-mappingstream_mappy-realtimepy)
- [Mô hình và cách cập nhật](#mô-hình-và-cách-cập-nhật)
- [Các lần bay dựng sẵn của bộ dữ liệu](#các-lần-bay-dựng-sẵn-của-bộ-dữ-liệu)
- [Kiểm thử](#kiểm-thử)

## Cài đặt và chạy

Web dùng env `CoffeeSegApp` của công cụ gán nhãn (xem mục *Cài đặt* ở [README gốc](../README.md)), cộng thêm bốn gói:

```bash
conda activate CoffeeSegApp
pip install onnxruntime-gpu==1.23.2 python-multipart==0.0.32 psutil==7.2.2 httpx==0.28.1
```

- `onnxruntime-gpu` 1.23.2 là bản dựng cho CUDA 12, khớp torch 2.5.1+cu121 của env. Bản 1.32 đòi CUDA 13, env này không có.
- `httpx` chỉ dùng cho test.
- Env có sẵn FastAPI, uvicorn, OpenCV 5.0, SciPy và Ultralytics 8.4.143 từ `requirements.txt`.

File mô hình ONNX không vào git; cách tạo ở mục [Mô hình và cách cập nhật](#mô-hình-và-cách-cập-nhật).

Chạy mọi lệnh từ gốc repo:

```bash
python -m webapp.manage add-user <tên> --role admin      # hỏi mật khẩu
python -m webapp.manage add-user <tên> --role viewer
python -m webapp.server                                  # http://<IP của laptop>:8800 trong mạng nội bộ
```

Cấu hình bằng biến môi trường:

| Biến | Mặc định |
|---|---|
| `COFSEG_HOST` | `0.0.0.0` |
| `COFSEG_PORT` | `8800` |
| `COFSEG_STORAGE` | `webapp/storage` |
| `COFSEG_MATCHER` | `auto`: tìm láng giềng gần nhất chính xác trên GPU khi torch có CUDA, không thì dùng FLANN; `flann` ép dùng FLANN |
| `COFSEG_SEGMENT_PROCESS` | `auto`: trên Jetson mỗi lần bay chạy trong tiến trình riêng, ở máy khác chạy ngay trong tiến trình web; `child` hoặc `inline` ép một cách |

**Truy cập và tài khoản:**
- Yêu cầu từ ngoài các dải địa chỉ riêng bị từ chối.
- Ai trong mạng nội bộ cũng tự tạo được tài khoản ở trang đăng nhập ("Create an account"):
  - tên 3–32 ký tự gồm chữ, số, dấu chấm, gạch ngang, gạch dưới, chưa ai dùng (không phân biệt hoa thường);
  - mật khẩu 8–128 ký tự, khác tên.
- Tài khoản tự tạo luôn là viewer, chỉ thấy các lần bay của chính mình. Tài khoản quản trị chỉ tạo bằng `add-user`.
- Mỗi máy được thử đăng ký tối đa 10 lần một giờ.

## Các trang

| Trang | Chức năng |
|---|---|
| Field map | Bản đồ ghép kèm đa giác tán, xem chi tiết bên dưới |
| Stream and upload | Phát lại một lần bay như stream, hoặc tải một lần bay lên để xử lý |
| Comparison | Hai bản đồ cạnh nhau với cùng thang màu. So các bản tóm tắt, không so từng cây |
| System (chỉ quản trị) | Thời gian từng bước, tài nguyên máy, danh mục mô hình |

### Field map

- **Bản đồ:** ảnh ghép với đa giác tán. Phóng to được tới gần độ phân giải của ảnh gốc.
- **Từng tán:**
  - rê chuột lên một tán để xem độ phủ, mức hoa và số ảnh thấy tán đó;
  - bấm vào tán để mở các ảnh gốc của nó, có viền tán.
- **Tóm tắt:** nút Summary mở ngăn kéo có tóm tắt ruộng và chất lượng ghép ảnh.
- **Tải về:**
  - PNG;
  - CSV các cây;
  - GeoJSON đa giác tán.

  Tất cả theo đơn vị của mặt bằng tương đối. Trang không hiện khoảng cách hay diện tích, vì tỉ lệ chưa hiệu chuẩn.
- **Giới hạn:** một nút mở bốn giới hạn của bản đồ.

### Stream and upload

**Start stream** là đường chính (xem mục [Stream](#stream-streampy-mappingstream_mappy-realtimepy)).
- **Nguồn:** chưa có stream thật, nên web phát lại một trong các nguồn sau như thể drone đang bay:
  - ảnh;
  - một file ZIP chứa ảnh;
  - một video MP4/MOV;
  - ảnh của một ruộng trong bộ dữ liệu.
- **Tốc độ phát:** đúng tốc độ thật, 2×, 4×, 8× hoặc nhanh nhất có thể.
- **Khung Live**, trong lúc chạy:
  - bản đồ tạm: ảnh nhỏ của mỗi keyframe ở vị trí tạm, cây là chấm tô màu theo mức hoa, keyframe mới nhất có viền;
  - keyframe mới nhất kèm các tán;
  - bốn con số: số keyframe, độ trễ của keyframe cuối, số keyframe đang chờ, số mảnh.
- **Kết thúc:** Stop stream dừng lại và dựng phần đã bay thành một lần bay. Open map mở lần bay đó trên trang Field map.

**Upload flight:**
- **Danh sách các lần bay đã xử lý:** mở hoặc xoá từng lần bay.
- **Biểu mẫu tải lên:**
  - ảnh, file ZIP chứa ảnh, hoặc một video MP4/MOV;
  - tên lần bay: bắt buộc, tối đa 80 ký tự, hiện ở mọi nơi liệt kê lần bay;
  - ruộng: dùng để chọn mô hình;
  - cách ước lượng hoa: HSV hoặc Otsu.
- **Khung Processing**, trong lúc xử lý:
  - liệt kê 8 bước, mỗi bước có ảnh thu nhỏ của hình mới nhất;
  - bước đang chọn hiện lớn kèm các con số chính. Ảnh lớn đi theo bước đang chạy. Bấm vào một bước đã xong để xem lại hình của nó.

  Hình của từng bước:
  - các file đã đọc, hoặc khung hình đầu của video;
  - các khung hình đã cắt;
  - ảnh đang phân đoạn, tán tô màu theo độ phủ hoa;
  - các điểm SIFT của một ảnh;
  - cặp ảnh vừa kiểm:
    - mọi điểm khớp được RANSAC giữ, nối giữa hai ảnh;
    - mọi ứng viên RANSAC loại;
    - lý do một cặp không được nối;
  - mọi ảnh đã đặt lên mặt bằng;
  - các cây đã gộp, tô màu theo số ảnh thấy cây;
  - bản đồ ghép kèm các tán.

### System

- Thời gian từng bước (trung vị và p95), phép đo tốc độ, thời gian dựng bản đồ.
- CPU, GPU, RAM, nhiệt độ CPU và GPU:
  - Linux: thermal zone;
  - GPU rời: `nvidia-smi`;
  - Jetson: tải GPU đọc từ `/sys`;
  - Windows không cho đọc nhiệt độ CPU.
- Danh mục mô hình. Chuyển qua lại giữa mô hình cuối, YOLO26n-seg và mô hình gốc YOLO26s-seg.

## Xử lý một lần bay (`pipeline.py`)

1. **Kiểm file và xếp thứ tự ảnh** theo giờ chụp DJI ghi trong tên file.
   - **Cắt khung hình video:** video được cắt thành khung hình theo một nhịp cố định, hoặc mỗi khi khung nhìn đã dịch đi một phần đặt trước của khung hình.
2. **Phân đoạn tán và đo hoa**, từng ảnh một (`model.py`).
   - Ảnh được thu về 1024 px, chạy NMS 0,7 trên đầu một-nhiều, rồi mặt nạ được đưa về độ phân giải của ảnh tải lên.
   - Ngưỡng điểm là ngưỡng cho F1 lớn nhất trên ruộng val của fold.
   - Ruộng *k* dùng mô hình của fold *k*; ruộng ngoài bộ dữ liệu dùng fold 6.
   - **Trên Jetson**, nơi GPU dùng chung RAM với CPU, mỗi lần bay chạy trong hai tiến trình riêng, lần lượt (`segproc.py`):
     - tiến trình thứ nhất phân đoạn tán: nạp mô hình, gửi từng ảnh lên khung Processing;
     - tiến trình thứ hai chạy bước 3–5 trên kết quả đó;
     - mỗi tiến trình thoát khi xong.

     Vì vậy tiến trình web không giữ mô hình hay bộ nhớ của việc dựng bản đồ: lần bay nào cũng bắt đầu với RAM như máy chủ vừa khởi động, và SIFT có thêm luồng. Khi đó mô hình không được nạp sẵn lúc máy chủ khởi động.
   - **Độ phủ hoa của từng tán** (`flower.py`, `flower_core.py`; `flower_core.py` chép nguyên `app/flower.py` của AgriLabel Studio):
     - mặc định là luật HSV cố định S < 50, V > 180;
     - tuỳ chọn là Otsu trên từng tán, trên kênh "trắng";
     - bốn mức: dưới 2%, 2–10%, 10–30%, từ 30% trở lên.
3. **Tìm đặc trưng, khớp các ảnh chồng nhau, đặt ảnh** (`mapping/`):
   - **SIFT** trích trên ảnh độ phân giải gốc:
     - OpenCV, ngưỡng tương phản 0,005, không dùng octave phóng 2× của OpenCV;
     - giữ 20 000 điểm mạnh nhất, lưu cache theo ảnh.
   - **Cặp ứng viên:** 4 ảnh kế tiếp theo thời gian, cộng 8 ảnh chọn bằng bỏ phiếu descriptor.
   - **Sau lần đặt đầu, thử thêm cặp:**
     - các vết ảnh chồng nhau trong mỗi mảnh;
     - với ảnh thuộc mảnh nhỏ: tối đa 40 ảnh của mảnh khác, xếp theo phiếu.
   - **Khớp từng cặp:**
     - RootSIFT với tỉ lệ 0,8;
     - hai láng giềng gần nhất tìm chính xác trên GPU khi torch có CUDA (`mapping/gpu_match.py`), không thì bằng FLANN.
   - **Phép biến đổi đồng dạng** khớp bằng RANSAC ở 40 px:
     - mặc định cần ít nhất 15 điểm khớp và tỉ lệ trong khoảng 0,8–1,25;
     - tỉ lệ 0,25–4 (drone đổi độ cao giữa hai ảnh, hay gặp ở video bay tay) chỉ được nhận khi có ít nhất 100 điểm khớp, chiếm ít nhất 30% số cặp qua phép thử tỉ lệ.
   - **Đặt ảnh:**
     - mọi ảnh được đặt trong một phép bình phương tối thiểu có trọng số, bền với ngoại lai;
     - cặp còn lệch quá 0,5 m bị bỏ rồi giải lại;
     - mảnh nào có tỉ lệ ảnh trôi ra ngoài 0,7–1,4 thì được giải lại với tỉ lệ kéo về 1, trừ khi mảnh đó có cặp đã nhận qua thay đổi độ cao.
   - Khoảng cách tính bằng mét với GSD = 10 m / 1707 px.
4. **Sửa thị sai và gộp các lần thấy thành cây** (`mapping/parallax.py`, `mapping/trees.py`):
   - **Thị sai:** phép đặt ảnh khớp các ảnh lên một mặt phẳng, chủ yếu là mặt đất. Đỉnh tán cao hơn mặt phẳng đó nên hiện xa tâm ảnh hơn, và cùng một tán rơi lệch nhau 0,3–0,8 m (trung vị) giữa hai ảnh chồng nhau.
     - Mọi điểm của tán được kéo về tâm ảnh của nó theo hệ số k trước khi đặt lên mặt bằng.
     - k khớp riêng cho từng lần bay (0,70–1,00), là giá trị đưa các tán giống nhau của các ảnh chồng nhau lại gần nhau nhất.
     - Trên 7 lần bay của bộ dữ liệu, k là 0,86–0,95 và khoảng cách trung vị giảm còn 0,10–0,26 m.
   - **Gộp lần thấy trọn:** các lần thấy không chạm mép ảnh, từ các ảnh khác nhau, có tâm cách nhau dưới 1 m thì được gộp, gần nhất trước.
   - **Gộp lần thấy bị mép ảnh cắt:** lần thấy như vậy chỉ thấy một phần tán, và tâm của nó bị kéo vào trong ảnh, nên được gộp theo phần chồng:
     - gộp vào cây có đa giác phủ ít nhất 40% đa giác nhỏ hơn;
     - đây cũng là ngưỡng của luật đếm cây trong phần nghiên cứu ghép bản đồ.
   - Hai lần thấy trong cùng một ảnh không bao giờ được gộp.
   - Độ phủ của một cây là trung bình các lần thấy của nó.
5. **Dựng các lớp** (`mapping/layers.py`, `mapping/crowns.py`):
   - **Lần thấy đại diện:** mỗi cây hiện bằng một lần thấy, là lần không bị mép ảnh cắt và có tâm gần tâm ảnh nhất, nơi độ dịch do chiều cao cây nhỏ nhất.
   - **Ảnh ghép ở 1/8 độ phân giải, ghép theo từng tán:**
     - nền lấy từ phần đất của ảnh có tâm gần nhất;
     - một điểm nằm trong tán (mặt nạ của mô hình nới thêm 5 cm) chỉ được dùng khi không ảnh nào thấy đất ở đó;
     - tán của mỗi cây được dán nguyên, kèm vành 5 cm, từ ảnh của lần thấy đại diện, ở vị trí đã sửa thị sai;
     - hai tán chồng nhau thì tán được thấy gần tâm ảnh hơn giữ phần chồng; lõi của một tán luôn thắng vành của tán khác.
   - **Đa giác tán:**
     - là đa giác của chính mô hình cho lần thấy đại diện, ở độ phân giải ảnh gốc, đã sửa thị sai;
     - chỗ nào một tán thấy gần tâm ảnh hơn chồng lên thì phần đó bị cắt bỏ trên lưới 0,5 cm;
     - nhờ vậy các đa giác không bao giờ chồng nhau và khớp ảnh bên dưới.
   - **Ô ảnh nhiều mức phân giải** của ảnh ghép (`mapping/tiles.py`, ô 256 px như bản đồ web):
     - mức 7 có 128 pixel mỗi đơn vị mặt bằng, gần ảnh gốc, và được ghép thẳng từ ảnh gốc theo cùng luật từng tán;
     - mỗi mức thấp hơn gộp bốn ô rồi thu nhỏ một nửa;
     - phục vụ ở `/api/flights/<id>/tiles/<z>/<x>/<y>.jpg`.
   - **Các lớp còn lại:**
     - độ tin cậy;
     - tóm tắt ruộng;
     - sai số đặt của cùng một tán thấy trong hai ảnh chồng nhau.

**Lưu trữ:**
- Kết quả của một lần bay ghi vào `storage/flights/<id>/result/`.
- Bản ghi của lần bay nằm trong SQLite (`storage/webapp.db`).
- Xoá một lần bay là xoá cả hai.

## Stream (`stream.py`, `mapping/stream_map.py`, `realtime.py`)

Stream làm đúng các bước trên, nhưng theo từng keyframe trong lúc dữ liệu đến, để sau keyframe cuối chỉ còn một lượt hoàn tất ngắn.

- **Nguồn** (phát lại cho tới khi có stream thật):
  - **Ảnh:** đến theo giờ chụp DJI, khoảng trống trên 30 s rút còn 30 s; mỗi ảnh là một keyframe.
  - **Video:**
    - đọc theo đúng tốc độ khung hình của nó;
    - điểm KLT được bám ở 15 khung/s trên khung 640 px;
    - keyframe của video được đưa về cạnh dài 2560 px, như khi tải lên.
  - **Lấy keyframe mới** khi xảy ra một trong ba điều:
    - còn dưới 65% keyframe trước trong khung nhìn;
    - độ cao đổi hơn khoảng 15%;
    - còn quá ít điểm bám sống sót.
- **Mỗi keyframe:**
  - tán và hoa, cùng mã với phần tải lên;
  - SIFT;
  - cặp với 4 keyframe trước. Với video, khi SIFT không nối được hai keyframe liên tiếp, các điểm bám cho một cặp dự phòng;
  - bỏ phiếu descriptor với các keyframe trước. Chỉ mục bỏ phiếu dựng theo khối 20 keyframe, nên mỗi cặp keyframe chỉ được đếm một lần;
  - keyframe nằm ngoài mảnh lớn nhất: thêm tối đa 40 keyframe của mảnh khác, xếp theo phiếu.
- **Cứ 10 keyframe** thì giải lại phép đặt ảnh, theo cùng thứ tự với phần tải lên: cặp bỏ phiếu, vết ảnh chồng nhau, nối các mảnh. Cặp đã thử thì không thử lại.
- **Lượt hoàn tất:**
  - khối cuối của chỉ mục bỏ phiếu, các cặp còn lại, một lần đặt tất cả keyframe;
  - rồi thị sai, cây, các lớp và ô ảnh bằng mã của phần tải lên.

  Mọi quyết định đếm theo keyframe, không theo giây, nên bản đồ cuối không phụ thuộc tốc độ phát lại.
- **Bộ nhớ:** chỉ mục bỏ phiếu (khoảng 25 MB mỗi keyframe) được giữ trong RAM tới một mức trần đặt theo RAM trống lúc bắt đầu. Vượt mức đó thì khối cũ nhất bị bỏ, và phiếu của nó được bù ở lượt hoàn tất.
- **Trên Jetson**, cả stream chạy trong một tiến trình riêng (`segproc.run_stream_in_child`). Lệnh Stop đến tiến trình đó qua stdin.
- **Mỗi lúc chỉ một stream.** Stream giữ GPU như một lần bay trong hàng đợi tải lên.
- **API:**
  - `POST /api/stream/start`: file hoặc `dataset`, kèm `name`, `field`, `estimator`, `speed`;
  - `POST /api/stream/stop`;
  - `GET /api/stream/state`;
  - `/api/stream/frame.jpg`;
  - `/api/stream/thumb/<k>.jpg`;
  - `/api/stream/sources`.

## Mô hình và cách cập nhật

File mô hình nằm ở `webapp/models/`, ngoài thư mục static, và không bao giờ được gửi tới trình duyệt.

`catalogue.json` ghi cho từng file:
- tên, fold, ngày train, commit và SHA-256;
- mAP của mô hình PyTorch và của file ONNX;
- số tham số và GFLOPs;
- ngưỡng điểm.

Các file `.onnx` không vào git. Muốn tạo lại hoặc đưa một mô hình mới vào dùng:

1. **Train** bằng các script train của dự án. Chấm trên sáu ruộng thử và so với mô hình gốc train cùng seed.
2. **Xuất ONNX**, trong env `cofseg` (bản torch đã dùng để train):
   ```bash
   python -m webapp.tools.export_models export --kinds final
   ```
3. **Chấm từng file ONNX** trên ruộng thử của nó bằng cùng bộ chấm, trong env `CoffeeSegApp`:
   ```bash
   python -m webapp.tools.export_models score --kinds final
   ```
4. **Ghi danh mục:**
   ```bash
   python -m webapp.tools.export_models catalogue
   ```
   File có mAP@0.5:0.95 thấp hơn mô hình PyTorch quá 0,5 điểm bị đánh dấu là không dùng được.
5. **Khởi động lại máy chủ.**

**Cập nhật mã:** `git pull` rồi khởi động lại máy chủ. Muốn quay lại bản trước: `git checkout <commit trước>` rồi khởi động lại.

## Các lần bay dựng sẵn của bộ dữ liệu

```bash
python -m webapp.manage build-flights --owner <tên>      # 7 lần bay: ruộng 1 ngày 28/02 và 01/03, ruộng 2–6
python -m webapp.manage give-flights <từ> --to <tên>     # chuyển cho tài khoản khác
python -m webapp.manage demo-video                       # video ghép từ ảnh của ruộng 4
python -m webapp.manage rebuild-maps [--only <id>] [--rematch]
```

- `rebuild-maps` làm lại thị sai, gộp cây, đa giác tán, ảnh ghép và ô ảnh. Thêm `--rematch` thì kiểm lại mọi cặp ảnh và đặt lại các ảnh.
- `build-flights` chạy cùng pipeline với trang tải lên. Lệnh đọc ảnh tại chỗ từ `data/export/field/f<k>/images/test`, không chép ảnh.

## Kiểm thử

```bash
python -m pytest webapp/tests -q
```

Test phủ:
- **Kiểm file:**
  - đuôi giả, ảnh hỏng, quá nhiều pixel;
  - ZIP có `../` hoặc đường dẫn tuyệt đối;
  - ZIP quá nhiều file.
- **Tài khoản và quyền:**
  - băm mật khẩu, vai trò;
  - quyền theo chủ lần bay;
  - bộ lọc chỉ cho mạng nội bộ;
  - đăng ký: chỉ ra viewer, từ chối tên đã có hoặc tên và mật khẩu sai quy định, giới hạn số lần thử;
  - bắt buộc có tên khi tải lên.
- **Lần bay bị bỏ dở:** lần bay còn trong hàng đợi hoặc đang chạy khi máy chủ dừng (ví dụ hết bộ nhớ) được đánh dấu thất bại ở lần khởi động sau, rồi xoá được.
- **Dựng bản đồ:**
  - luật gộp, gộp mảnh tán bị mép ảnh cắt theo phần chồng;
  - khớp thị sai;
  - chọn lần thấy đại diện cho một cây;
  - ghép theo từng tán và phần chồng giữa hai tán;
  - ô ảnh nhiều mức;
  - bốn mức hoa;
  - xếp theo giờ chụp;
  - Otsu trên tán không có hoa.
- **Khung Processing:** hình của từng bước.
- **Các phép tăng tốc so với mã cũ** mà chúng thay thế:
  - descriptor SIFT trùng từng bit;
  - láng giềng gần nhất chính xác trên GPU;
  - bước gộp dùng lại các cặp đã kiểm;
  - mức ô cao nhất và ảnh ghép 1/8 trùng từng byte.
- **Lần bay chạy trong tiến trình riêng:**
  - cùng kết quả phân đoạn và cùng bản đồ như chạy trong tiến trình web;
  - hình của mọi bước được gửi lên khung Processing;
  - lỗi hoặc tiến trình chết được báo thành lần bay thất bại.
- **Stream:**
  - lấy keyframe khi khung nhìn dịch khoảng 35%, với độ dịch bám đúng; mở đoạn mới khi mất bám;
  - hai đường bay có chuỗi ảnh đứt ở chỗ quay đầu: stream nối hai đường trong lúc chạy và cho cùng bản đồ như khi tải lên;
  - Stop dựng phần đã bay;
  - stream trong tiến trình riêng cho cùng bản đồ và dừng được;
  - API stream: bắt đầu từ file tải lên, trạng thái trực tiếp, keyframe mới nhất, ảnh thu nhỏ, lần bay lưu với nguồn "stream", người dùng khác không thấy stream.
