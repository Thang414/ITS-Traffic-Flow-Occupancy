# Báo cáo đo tốc độ và chọn kích thước mô hình YOLO11 (ITS-25)

Tài liệu này tổng hợp kết quả đo tốc độ thực tế (`FPS`, độ trễ `mean` / `p95`), số lượng phát hiện trung bình theo 4 lớp phương tiện và đánh giá chất lượng trực quan bằng mắt trên **cả 2 môi trường (CPU máy cá nhân và Google Colab Tesla T4 GPU)** cho 4 mô hình (`yolo11n`, `yolo11s`, `yolo11m` pretrained COCO và `yolo11n_vn_best` fine-tune của dự án) để chốt kích thước mô hình mặc định.

## 1. Thiết lập thực nghiệm

- Clip đo chuẩn: `data/clips/cctv_dl_dinhtienhoang.mp4` (`1280×720`, `30 fps`, camera góc nghiêng cố định tại giao lộ Đinh Tiên Hoàng – Nguyễn Tất Thành).
- Tham số suy luận đồng nhất cho cả 4 mô hình: `imgsz = 640`, `conf = 0.3`, `iou = 0.5`.
- Giao thức đo trên cả 2 chế độ:
  - `detect`: chỉ gọi `its.inference.detector.Detector.__call__`.
  - `track`: gọi toàn bộ `its.inference.tracking.track` (`Detector` + `ByteTrack`).
  - **CPU (`12th Gen Intel(R) Core(TM) i5-12450H`, 8 nhân / 12 luồng):** `warmup_frames = 10`, `measured_frames = 100` (`ultralytics==8.4.231`, `torch==2.16.0+cpu`, `supervision==0.33.1`).
  - **Colab GPU (`Tesla T4`):** `warmup_frames = 10`, `measured_frames = 300`, đồng bộ `torch.cuda.synchronize()` quanh mỗi bước đo (`notebooks/benchmark_speed.ipynb`).
- Dữ liệu gốc đầy đủ (16 dòng = 2 thiết bị × 4 model × 2 chế độ) lưu trong repo tại [`data/metadata/model_size_benchmark.csv`](../data/metadata/model_size_benchmark.csv). Ảnh lưới đối chiếu 2×2 lưu tại `outputs/its25_benchmark/` cục bộ và trên Drive `ITS_Data/outputs/its25_benchmark/` (không commit `*.png` theo `.gitignore`).

## 2. Kết quả tốc độ và số phát hiện trung bình

### 2.1. Trên CPU (`Intel Core i5-12450H`, 100 frame)

| Chế độ | Mô hình | Dung lượng (MB) | FPS | Latency mean (ms) | Latency p95 (ms) | Tổng det/frame | `motorcycle` | `car` | `bus` | `truck` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `detect` | `yolo11n` (COCO) | 5,35 | 12,24 | 81,68 | 193,57 | 12,22 | 3,46 | 8,73 | 0,00 | 0,03 |
| `detect` | `yolo11s` (COCO) | 18,42 | 13,20 | 75,75 | 82,16 | 17,52 | 6,63 | 10,75 | 0,00 | 0,14 |
| `detect` | `yolo11m` (COCO) | 38,80 | 1,44 | 694,78 | 1.213,64 | 19,66 | 8,02 | 11,38 | 0,00 | 0,26 |
| `detect` | **`yolo11n_vn_best`** | **5,23** | **19,83** | **50,44** | 198,66 | 16,07 | **7,91** | 7,11 | **0,36** | **0,69** |
| `track` | `yolo11n` (COCO) | 5,35 | 4,59 | 217,70 | 298,16 | 11,65 | 3,21 | 8,43 | 0,00 | 0,01 |
| `track` | `yolo11s` (COCO) | 18,42 | 2,10 | 475,31 | 582,88 | 16,71 | 6,20 | 10,41 | 0,00 | 0,10 |
| `track` | `yolo11m` (COCO) | 38,80 | 1,04 | 959,25 | 1.347,04 | 19,04 | 7,63 | 11,16 | 0,00 | 0,25 |
| `track` | **`yolo11n_vn_best`** | **5,23** | **5,13** | **194,84** | **258,19** | 15,52 | **7,66** | 6,92 | **0,33** | **0,61** |

### 2.2. Trên Google Colab GPU (`Tesla T4`, 300 frame)

| Chế độ | Mô hình | Dung lượng (MB) | FPS | Latency mean (ms) | Latency p95 (ms) | Tổng det/frame | `motorcycle` | `car` | `bus` | `truck` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `detect` | `yolo11n` (COCO) | 5,35 | 64,39 | 15,53 | 22,32 | 11,89 | 2,44 | 9,43 | 0,00 | 0,02 |
| `detect` | `yolo11s` (COCO) | 18,42 | 77,03 | 12,98 | 16,53 | 18,55 | 5,26 | 13,18 | 0,00 | 0,11 |
| `detect` | `yolo11m` (COCO) | 38,80 | 56,90 | 17,58 | 24,60 | 21,26 | 7,18 | 13,48 | 0,00 | 0,61 |
| `detect` | **`yolo11n_vn_best`** | **5,23** | **64,67** | **15,46** | **22,14** | 15,08 | **7,52** | 7,08 | **0,15** | **0,34** |
| `track` | `yolo11n` (COCO) | 5,35 | 64,99 | 15,39 | 19,46 | 11,35 | 2,20 | 9,13 | 0,00 | 0,01 |
| `track` | `yolo11s` (COCO) | 18,42 | 47,05 | 21,25 | 30,49 | 17,84 | 4,91 | 12,85 | 0,00 | 0,08 |
| `track` | `yolo11m` (COCO) | 38,80 | 47,96 | 20,85 | 28,64 | 20,62 | 6,82 | 13,24 | 0,00 | 0,57 |
| `track` | **`yolo11n_vn_best`** | **5,23** | **51,08** | **19,58** | **27,94** | 14,58 | **7,26** | 6,90 | **0,14** | **0,28** |

### 2.3. So sánh tăng tốc Tesla T4 GPU so với CPU

| Chế độ | Mô hình | CPU FPS | T4 GPU FPS | Tăng tốc (GPU/CPU) |
|---|---|---:|---:|---:|
| `detect` | `yolo11n` | 12,24 | 64,39 | **5,26×** |
| `detect` | `yolo11s` | 13,20 | 77,03 | **5,84×** |
| `detect` | `yolo11m` | 1,44 | 56,90 | **39,51×** |
| `detect` | `yolo11n_vn_best` | 19,83 | 64,67 | **3,26×** |
| `track` | `yolo11n` | 4,59 | 64,99 | **14,16×** |
| `track` | `yolo11s` | 2,10 | 47,05 | **22,40×** |
| `track` | `yolo11m` | 1,04 | 47,96 | **46,12×** |
| `track` | `yolo11n_vn_best` | 5,13 | 51,08 | **9,96×** |

Nhận xét số liệu:

- **Trên CPU (`track` thực tế):** tốc độ phân bậc đơn điệu rất rõ. `yolo11n_vn_best` nhanh nhất (**5,13 FPS**), gấp **2,44×** `yolo11s` (2,10 FPS) và **4,93×** `yolo11m` (1,04 FPS).
- **Trên Colab Tesla T4 (`track` thực tế):** cả 4 mô hình đều vượt xa thời gian thực (`30 FPS`); trong đó `yolo11n` (`64,99 FPS`) và `yolo11n_vn_best` (`51,08 FPS`, gấp **1,70×** realtime) dẫn đầu, nhanh hơn `yolo11s` (`47,05 FPS`) và `yolo11m` (`47,96 FPS`). Do `imgsz = 640` đã rất nhẹ trên T4 nên phần lớn thời gian nằm ở hậu xử lý/ByteTrack (càng nhiều box càng tốn thêm chi phí ghép track) và đọc khung hình, khiến chênh lệch giữa `n/s/m` hẹp hơn nhiều so với trên CPU.
- **Biến động nhẹ ở chế độ `detect`:** ở cả CPU (`i5-12450H`, lõi lai P/E-core có spike `p95 = 193,57 ms` cho `11n`) lẫn T4 (`yolo11s` `detect` `77,03 FPS` do GPU boost/ít nghẽn host CPU hơn tại `batch=1`), thứ tự `detect` đơn lẻ có dao động nhẹ; chế độ `track` (đường ống thực tế có ByteTrack) phản ánh sát hơn trải nghiệm chạy thật.
- **Lợi thế vượt trội của fine-tune trên `yolo11n`:** dù chỉ nặng **5,23 MB**, `yolo11n_vn_best` đạt số lượng xe máy trung bình **cao nhất trong cả 4 mô hình** trên tập 300 frame T4 (**7,26 xe máy/frame** ở `track`, **7,52** ở `detect`), gấp **> 3×** `yolo11n` COCO (`2,20`–`2,44`) và **vượt cả `yolo11m` COCO** (`6,82`–`7,18`). Ngoài ra chỉ có `yolo11n_vn_best` nhận được lớp `bus` trong đoạn đo này (`0,14`–`0,36` xe/frame).

## 3. Đánh giá chất lượng nhìn bằng mắt

Đã kiểm tra trực tiếp 2 ảnh lưới đối chiếu 2×2 tại frame `150` (`5,0 s`) và frame `900` (`30,0 s`):

- **Frame 150 (`compare_frame_150.png`, nhiều ô tô ở xa phía trên + 2 xe máy bên trái):**
  - `yolo11n` (`total=10`, `mc=1, car=9`): bỏ sót 1 trong 2 xe máy đang đi sát bên trái và chiếc ô tô đen đỗ sát mép phải.
  - `yolo11s` (`total=18`, `mc=2, car=16`): bắt đủ cả 2 xe máy bên trái, thêm ô tô đen bên phải và nhiều ô tô nhỏ ở xa hơn.
  - `yolo11m` (`total=23`, `mc=5, car=17, trk=1`): bắt thêm các xe máy nhỏ quanh dải phân cách nhưng **gán nhầm chiếc bán tải xám ở giữa giao lộ thành `truck` (`trk`)**.
  - `yolo11n_vn_best` (`total=8`, `mc=2, car=6`): **bắt đủ cả 2 xe máy bên trái** (tốt hơn `yolo11n` gốc), không gán nhầm bán tải thành `truck`. Các xe bỏ sót chủ yếu nằm sát mép trên (ngoài ROI `y >= 215`) hoặc đỗ khuất bên phải (ngoài ROI).
- **Frame 900 (`compare_frame_900.png`, đông xe máy qua giao lộ + ô tô đỏ gần camera + xe múc công trình):**
  - `yolo11n` (`total=13`, `mc=5, car=7, trk=1`): bỏ sót nhiều xe máy nhỏ ở phía trên và xe máy gần gốc cây bên phải.
  - `yolo11s` (`total=18`, `mc=7, car=10, trk=1`): bắt thêm xe máy ở gốc cây bên phải và thêm vài xe phía xa.
  - `yolo11m` (`total=21`, `mc=10, car=10, trk=1`): tách khá tốt các xe máy nhỏ phía trên và rìa trái.
  - `yolo11n_vn_best` (`total=19`, `mc=12, car=6, trk=1`): **bắt được nhiều xe máy nhất trong cả 4 mô hình (`mc=12`, gấp 2,4× `yolo11n` gốc và hơn cả `yolo11m`)**, giữ chuẩn ô tô đỏ gần camera và xe múc công trình (`trk`). Điểm yếu còn lại là một số ô tô nhỏ ở rất xa sát mép trên bị bỏ sót.

## 4. Lưu ý về `imgsz = 1280` trong config clip

File `configs/clips/cctv_dl_dinhtienhoang.json` hiện đặt `imgsz = 1280` (gấp đôi `imgsz = 640` dùng khi train `yolo11n_vn_best.pt` ở `ITS-37`). Khi thử sơ bộ ở `imgsz = 1280` trên CPU trước khi chốt cấu hình đo chuẩn `640`, tốc độ giảm rất mạnh: `yolo11n` detect chỉ còn **7,01 FPS** (tăng ~2,1× số box xa, `avg_det=25,36`), `yolo11s` detect tụt xuống **1,95 FPS**, và `yolo11m` vượt quá 3 phút cho 100 frame. Vì vậy benchmark chuẩn được giữ đồng nhất tại **`imgsz = 640`** để khớp với `ModelCfg.imgsz`, `ITS-37` và `notebooks/benchmark_speed.ipynb`. Đánh đổi giữa tăng `imgsz` cho xe máy nhỏ và tốc độ xử lý sẽ được khảo sát có kiểm soát ở **ITS-39** và tối ưu ở **ITS-64**.

## 5. Quyết định chọn mô hình mặc định

- **Chọn kích thước mặc định: `yolo11n`** (ưu tiên trọng số fine-tune `models/yolo11n_vn_best.pt`, dung lượng **5,23 MB**).
- Lý do định lượng trên cả CPU lẫn Colab GPU:
  1. **Nhanh ở cả hai môi trường (`track`):** **5,13 FPS** trên CPU (nhanh hơn `yolo11s` **2,44×**, `yolo11m` **4,93×**) và **51,08 FPS** trên Tesla T4 GPU (**1,70×** realtime video 30 fps, vẫn nhanh hơn `11s` và `11m`).
  2. **Chất lượng nhận xe máy cao nhất:** trung bình `7,26`–`7,66 xe máy/frame` (frame 900 đạt `12`), vượt cả `yolo11m` COCO (`6,82`–`7,63`) và gấp `2,4`–`3,3×` `yolo11n` gốc (`2,20`–`3,21`).
  3. **Gọn nhẹ & đồng bộ dự án:** `5,23 MB` (chỉ ~1/4 `yolo11s` và ~1/7 `yolo11m`), khớp trực tiếp checkpoint đã fine-tune ở `ITS-37` và đánh giá tập test ở `ITS-38`.
- **Phương án dự phòng:** trên máy có GPU (T4/RTX), có thể thử fine-tune `yolo11s` hoặc tăng `imgsz` trong **ITS-39** / **ITS-64** nếu mục tiêu ưu tiên tăng phát hiện ô tô rất xa (mà vẫn chấp nhận giảm tốc nhẹ).

## 6. Lệnh tái lập

Từ thư mục gốc repo:

```powershell
# Đo lại trên CPU và xuất 2 ảnh đối chiếu 2×2 vào outputs/its25_benchmark/
python -m its.evaluation.benchmark_speed `
  --config configs/clips/cctv_dl_dinhtienhoang.json `
  --models yolo11n.pt yolo11s.pt yolo11m.pt models/yolo11n_vn_best.pt `
  --modes detect track `
  --warmup 10 --frames 100 --imgsz 640 --device cpu `
  --out data/metadata/model_size_benchmark.csv `
  --visual-frames 150 900 --visual-dir outputs/its25_benchmark
```

Trên Google Colab (T4 GPU): mở [`notebooks/benchmark_speed.ipynb`](../notebooks/benchmark_speed.ipynb) → chọn **Runtime → T4 GPU → Run all** (gộp dòng `cuda` vào chung `data/metadata/model_size_benchmark.csv`, giữ nguyên các dòng `cpu`).
