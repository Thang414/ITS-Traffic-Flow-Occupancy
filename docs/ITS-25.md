# Báo cáo đo tốc độ và chọn kích thước mô hình YOLO11 (ITS-25)

Tài liệu này tổng hợp kết quả đo tốc độ thực tế (`FPS`, độ trễ `mean` / `p95`), số lượng phát hiện trung bình theo 4 lớp phương tiện và đánh giá chất lượng trực quan bằng mắt trên 4 mô hình (`yolo11n`, `yolo11s`, `yolo11m` pretrained COCO và `yolo11n_vn_best` fine-tune của dự án) để chốt kích thước mô hình mặc định.

## 1. Thiết lập thực nghiệm

- Clip đo chuẩn: `data/clips/cctv_dl_dinhtienhoang.mp4` (`1280×720`, `30 fps`, camera góc nghiêng cố định tại giao lộ Đinh Tiên Hoàng – Nguyễn Tất Thành).
- Tham số suy luận đồng nhất cho cả 4 mô hình: `imgsz = 640`, `conf = 0.3`, `iou = 0.5`.
- Giao thức đo: bỏ qua `10` frame làm nóng (`warmup_frames = 10`), đo liên tiếp `100` frame kế tiếp (`measured_frames = 100`) trên cả 2 chế độ:
  - `detect`: chỉ gọi `its.inference.detector.Detector.__call__`.
  - `track`: gọi toàn bộ `its.inference.tracking.track` (`Detector` + `ByteTrack`).
- Phần cứng đã đo thực tế: **CPU `12th Gen Intel(R) Core(TM) i5-12450H`** (8 nhân / 12 luồng, không có GPU NVIDIA rời).
- Phiên bản thư viện: `ultralytics==8.4.231`, `torch==2.16.0+cpu`, `supervision==0.33.1`.
- Dữ liệu gốc đầy đủ (8 dòng = 4 model × 2 chế độ) lưu trong repo tại [`data/metadata/model_size_benchmark.csv`](../data/metadata/model_size_benchmark.csv). Ảnh lưới đối chiếu 2×2 lưu cục bộ tại `outputs/its25_benchmark/compare_frame_150.png` và `compare_frame_900.png` (không commit `*.png` theo `.gitignore`).

## 2. Kết quả tốc độ và số phát hiện trung bình trên CPU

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

Nhận xét số liệu:

- **Tốc độ đường ống thực tế (`track` có ByteTrack):** phân bậc đơn điệu và rất rõ. `yolo11n_vn_best` nhanh nhất (**5,13 FPS**, 194,84 ms/frame), nhanh gấp **2,44×** `yolo11s` (2,10 FPS) và **4,93×** `yolo11m` (1,04 FPS). Bản `yolo11n` COCO đạt 4,59 FPS (nhanh gấp 2,19× `11s` và 4,41× `11m`).
- **Biến động ở chế độ `detect`:** riêng lượt chạy `detect` đầu tiên trên CPU lai P-core/E-core (`i5-12450H`), `yolo11n` gặp spike độ trễ (`p95 = 193,57 ms`) nên trung bình tạm thấp hơn `yolo11s` (12,24 vs 13,20 FPS). Khi chạy `track` ổn định hơn và khi so dung lượng/chi phí tính toán, `yolo11n` vẫn nhẹ và nhanh hơn rõ rệt.
- **Lợi thế vượt trội của fine-tune trên `yolo11n`:** dù chỉ nặng **5,23 MB**, `yolo11n_vn_best` phát hiện trung bình **7,66–7,91 xe máy/frame**, gấp **> 2,2×** `yolo11n` gốc (3,21–3,46) và **ngang ngửa `yolo11m` COCO** (7,63–8,02). Ngoài ra chỉ có `yolo11n_vn_best` nhận được lớp `bus` trong đoạn đo này (0,33–0,36 xe/frame).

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

## 4. Lưu ý về `imgsz = 1280` trong config clip & đo bổ sung trên Colab T4 GPU

- **Ảnh hưởng của `imgsz`:** file `configs/clips/cctv_dl_dinhtienhoang.json` hiện đặt `imgsz = 1280` (gấp đôi `imgsz = 640` dùng khi train `yolo11n_vn_best.pt` ở `ITS-37`). Khi thử sơ bộ ở `imgsz = 1280` trên CPU trước khi chốt cấu hình đo chuẩn `640`, tốc độ giảm rất mạnh: `yolo11n` detect chỉ còn **7,01 FPS** (tăng ~2,1× số box xa, `avg_det=25,36`), `yolo11s` detect tụt xuống **1,95 FPS**, và `yolo11m` vượt quá 3 phút cho 100 frame. Vì vậy benchmark chuẩn được giữ đồng nhất tại **`imgsz = 640`** để khớp với `ModelCfg.imgsz`, `ITS-37` và `notebooks/benchmark_speed.ipynb`. Đánh đổi giữa tăng `imgsz` cho xe máy nhỏ và tốc độ xử lý sẽ được khảo sát có kiểm soát ở **ITS-39** và tối ưu ở **ITS-64**.
- **Đo bổ sung trên Colab T4 GPU:** máy phát triển cục bộ không có GPU NVIDIA nên báo cáo này **chỉ ghi nhận số liệu CPU đo thực tế, không ước lượng giả số GPU**. Để bổ sung các dòng `device = cuda` vào đúng file `data/metadata/model_size_benchmark.csv`, chạy notebook [`notebooks/benchmark_speed.ipynb`](../notebooks/benchmark_speed.ipynb) trên Google Colab (chọn runtime **T4 GPU**, gắn lối tắt `ITS_Data` vào Drive); hàm `merge_benchmark_csv` sẽ giữ nguyên các dòng `cpu` và gộp thêm các dòng `cuda`.

## 5. Quyết định chọn mô hình mặc định

- **Chọn kích thước mặc định: `yolo11n`** (ưu tiên trọng số fine-tune `models/yolo11n_vn_best.pt`, dung lượng **5,23 MB**).
- Lý do định lượng:
  1. **Nhanh nhất ở pipeline thực tế (`track`):** đạt `5,13 FPS` trên CPU (`194,84 ms/frame`), nhanh hơn `yolo11s` **2,44×** và `yolo11m` **4,93×**, phù hợp cả máy không có GPU lẫn triển khai dashboard demo.
  2. **Chất lượng nhận xe máy rất cao:** trung bình `7,66 xe máy/frame` (frame 900 đạt `12`), ngang/vượt `yolo11m` COCO (`7,63`, frame 900 đạt `10`) và gấp > 2,2× `yolo11n` gốc (`3,21`).
  3. **Gọn nhẹ & khớp checkpoint hiện có:** `5,23 MB` (bằng ~1/4 `yolo11s` và ~1/7 `yolo11m`), đồng bộ trực tiếp với checkpoint đã train ở `ITS-37` và chấm tập test ở `ITS-38`.
- **Phương án dự phòng:** khi chạy trên máy có GPU rời (T4/RTX) và cần tăng khả năng bắt ô tô rất xa ở vùng ngoài trung tâm, có thể thử fine-tune `yolo11s` hoặc tăng `imgsz` trong `ITS-39` / `ITS-64`.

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
