# Báo cáo thí nghiệm có kiểm soát cải thiện xe máy nhỏ (ITS-39)

Tài liệu này ghi nhận kết quả thí nghiệm có kiểm soát nhằm giải quyết hạn chế đã phát hiện ở `ITS-37` / `ITS-38`: trên checkpoint `models/yolo11n_vn_best.pt`, lớp xe máy (`motorcycle`) đạt `mAP50 = 0,862` nhưng **`recall = 0,746` (< ngưỡng `0,800`)** do xe máy nhỏ ở xa và che khuất.

## 1. Thiết kế thí nghiệm có kiểm soát

- **Biến duy nhất thay đổi:** độ phân giải suy luận/đánh giá **`imgsz: 640 → 960`**.
- **Giữ nguyên toàn bộ yếu tố khác:**
  - Checkpoint: `models/yolo11n_vn_best.pt` (fine-tune ở `imgsz = 640` từ `ITS-37`, dung lượng `5,23 MB`).
  - Tập kiểm thử: đúng **8.033 ảnh test** tách theo camera (`data/metadata/dataset_stats.csv`, cùng tập của `ITS-38`).
  - Ngưỡng đánh giá/suy luận: `conf = 0.3`, `iou = 0.5` khi đo clip `data/clips/cctv_dl_dinhtienhoang.mp4` (`1280×720`, `30 fps`); mặc định `ultralytics.YOLO.val(split="test", batch=16)` khi chấm mAP.
- **Quy tắc quyết định định lượng (`decide_keep_or_drop`):** chỉ **GIỮ (`KEEP`)** `imgsz = 960` làm cấu hình mặc định nếu đồng thời đạt 3 điều kiện:
  1. Recall xe máy tăng ít nhất `+0,020` (hoặc vượt ngưỡng `0,800` từ mức `< 0,800`).
  2. `mAP50` tổng 4 lớp không giảm quá `-0,005`.
  3. Tốc độ `track` trên GPU `Tesla T4` đạt `>= 30,0 FPS`.
- **Dữ liệu gốc:**
  - Bảng chấm 8.033 ảnh test: [`data/metadata/its39_imgsz_compare.csv`](../data/metadata/its39_imgsz_compare.csv).
  - Bảng tốc độ CPU & Colab T4 GPU: [`data/metadata/its39_speed_tradeoff.csv`](../data/metadata/its39_speed_tradeoff.csv).
  - Ảnh đối chiếu 1×2 cục bộ: `outputs/its39_small_moto/compare_640_vs_960_frame_150.png` và `compare_640_vs_960_frame_900.png` (không commit `*.png` theo `.gitignore`).

## 2. Kết quả trên tập test độc lập (8.033 ảnh, Colab Tesla T4)

| Lớp | mAP50 (640) | mAP50 (960) | Δ mAP50 | mAP50-95 (640) | mAP50-95 (960) | Δ mAP50-95 | Precision (640 → 960) | Recall (640 → 960) | Δ Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`motorcycle`** | 0,862 | 0,869 | +0,007 | 0,559 | 0,591 | **+0,032** | 0,914 → 0,925 | **0,746 → 0,744** | **−0,002** |
| `car` | 0,882 | 0,900 | +0,018 | 0,675 | 0,736 | **+0,061** | 0,866 → 0,878 | 0,825 → 0,855 | +0,030 |
| `bus` | 0,798 | 0,830 | +0,032 | 0,638 | 0,707 | **+0,069** | 0,707 → 0,728 | 0,812 → 0,818 | +0,006 |
| `truck` | 0,862 | 0,847 | **−0,015** | 0,598 | 0,625 | +0,027 | 0,831 → 0,855 | 0,792 → 0,763 | **−0,029** |
| **`all`** | 0,851 | 0,861 | +0,010 | 0,617 | 0,665 | **+0,048** | 0,830 → 0,847 | 0,794 → 0,795 | +0,001 |

Nhận xét định lượng:

- **Chỉ số `mAP50-95` tăng rõ ở cả 4 lớp** (`all`: `0,617 → 0,665`, **+0,048**; `bus`: **+0,069**; `car`: **+0,061**; `motorcycle`: **+0,032**), cho thấy khung bao (bbox) khít và định vị chính xác hơn đáng kể khi tăng độ phân giải.
- **Tuy nhiên `recall` xe máy không cải thiện:** `0,746 → 0,744` (**−0,002**), vẫn dưới ngưỡng `0,800`. Ngược lại `precision` xe máy tăng (`0,914 → 0,925`). Điều này phản ánh sự lệch tỉ lệ giữa lúc train (`640`) và lúc đánh giá (`960`): model trở nên chặt hơn về hộp bao và tự tin hơn với xe rõ, nhưng chưa tự phát hiện thêm các xe máy bị che khuất nặng.
- **Lớp `truck` giảm nhẹ:** `mAP50` giảm `−0,015` và `recall` giảm `−0,029` (`0,792 → 0,763`).

## 3. Đánh đổi tốc độ trên CPU và Colab Tesla T4 GPU

Clip đo: `data/clips/cctv_dl_dinhtienhoang.mp4` (`warmup = 10`, CPU đo `60` frame, T4 GPU đo `300` frame):

| Thiết bị | Chế độ | `imgsz` | FPS | Mean (ms) | P95 (ms) | Tổng det/frame | `avg_mc` | `avg_car` | `avg_bus` | `avg_truck` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU (`i5-12450H`) | `detect` | 640 | 21,80 | 45,88 | 98,66 | 16,93 | 8,97 | 6,38 | 0,60 | 0,98 |
| CPU (`i5-12450H`) | `detect` | 960 | 15,91 | 62,83 | 69,06 | 23,15 | 12,43 | 8,30 | 0,05 | 2,37 |
| CPU (`i5-12450H`) | `track` | 640 | **26,53** | 37,69 | 42,84 | 16,30 | 8,63 | 6,17 | 0,55 | 0,95 |
| CPU (`i5-12450H`) | `track` | 960 | **15,71** | 63,67 | 67,97 | 22,37 | 11,98 | 8,05 | 0,02 | 2,32 |
| GPU (`Tesla T4`) | `detect` | 640 | 60,80 | 16,45 | 25,61 | 15,08 | 7,52 | 7,08 | 0,15 | 0,34 |
| GPU (`Tesla T4`) | `detect` | 960 | 65,51 | 15,27 | 18,13 | 21,89 | 10,22 | 9,99 | 0,33 | 1,35 |
| GPU (`Tesla T4`) | `track` | 640 | 47,10 | 21,23 | 31,09 | 14,58 | 7,26 | 6,90 | 0,14 | 0,28 |
| GPU (`Tesla T4`) | `track` | 960 | **53,13** | 18,82 | 23,37 | 21,23 | **9,86** | 9,77 | 0,28 | 1,32 |

Nhận xét tốc độ & hành vi trên video thật:

- **Trên CPU (`track`):** nâng `640 → 960` làm FPS giảm **−40,8%** (`26,53 → 15,71 FPS`), độ trễ tăng **+68,9%** (`37,69 → 63,67 ms`).
- **Trên Colab Tesla T4 (`track`):** cả hai mức đều vượt xa thời gian thực (`30 FPS`); `imgsz = 960` đạt **`53,13 FPS`** (nhanh hơn nhẹ do ít nghẽn/dao động boost trong phiên đo).
- **Cảnh báo nhầm lớp trên video thật:** khi tăng `imgsz` lên `960` mà không train lại ở `960`, số box `truck` trung bình trên video Đinh Tiên Hoàng tăng bất thường (`0,95 → 2,32`/frame trên CPU; `0,28 → 1,32`/frame trên T4 GPU, dù giao lộ thời điểm này hầu như là ô tô con/SUV).

## 4. Đánh giá trực quan bằng mắt (`frame 150` và `frame 900`)

Đã xem trực tiếp 2 ảnh lưới đối chiếu 1×2 (`640` bên trái, `960` bên phải):

- **Frame 150 (`compare_640_vs_960_frame_150.png`):**
  - `imgsz = 640`: `total = 8 (mc = 2, car = 6, bus = 0, trk = 0)`.
  - `imgsz = 960`: `total = 18 (mc = 6, car = 11, bus = 0, trk = 1)`.
  - `imgsz = 960` bắt thêm **4 xe máy nhỏ ở rất xa** và 5 ô tô ở mép trên giao lộ (phần lớn nằm ngoài vùng ROI đếm xe). Tuy nhiên, **chiếc ô tô/SUV đen đỗ sát mép phải bị gán nhầm thành `truck` (khung cam `trk`)**, xác nhận đúng nguyên nhân khiến `avg_truck` tăng vọt ở Bảng 3.
- **Frame 900 (`compare_640_vs_960_frame_900.png`):**
  - `imgsz = 640`: `total = 19 (mc = 12, car = 6, bus = 0, trk = 1)`.
  - `imgsz = 960`: `total = 21 (mc = 13, car = 7, bus = 0, trk = 1)`.
  - Trong vùng quan sát chính đã gần tương đương; `imgsz = 960` bắt thêm đúng 1 xe máy ở sát trụ dải phân cách bên phải và 1 ô tô xa.

## 5. Quyết định: **BỎ (`DROP`)** `imgsz = 960` ở bước suy luận thuần làm cấu hình mặc định

Kết quả từ hàm kiểm tra `decide_keep_or_drop`:

- `recall_improved`: **`False`** (`motorcycle recall`: `0,746 → 0,744`, Δ `−0,002`, không đạt ngưỡng `+0,020`).
- `overall_safe`: `True` (`all mAP50`: `0,851 → 0,861`, Δ `+0,010`).
- `speed_ok`: `True` (T4 GPU `track`: `53,13 FPS >= 30,0`).
- **Kết luận cuối:** **`DROP` — giữ mặc định `imgsz = 640`** cho `models/yolo11n_vn_best.pt` vì tăng riêng `imgsz` lúc suy luận **không nâng được `recall` xe máy trên tập test 8.033 ảnh**, làm tụt `−40,8%` tốc độ CPU và phát sinh thêm lỗi gán nhầm SUV/ô tô đỗ xa thành `truck` (dù `mAP50-95` hộp bao tăng `+0,048` trên tập test).

**Hướng cải thiện tiếp theo (không làm trong phạm vi 1 thử nghiệm của ITS-39):**
1. **Quét độ nhạy ngưỡng `conf` (`ITS-52`):** trên video thật, nhiều xe máy bị bỏ sót vì điểm tự tin nằm trong khoảng `0,20–0,30` (đặc biệt khi `precision` xe máy đang rất cao `0,914`).
2. **Warm-start fine-tune trực tiếp tại `imgsz = 960`:** để khắc phục lệch tỉ lệ train/eval (khung code đã sẵn ở mục 5 của [`notebooks/exp_its39_small_moto.ipynb`](../notebooks/exp_its39_small_moto.ipynb) với cờ `RUN_FINETUNE = True`).

## 6. Lệnh tái lập

```powershell
# Đo tốc độ CPU và xuất ảnh đối chiếu 1×2 (trên máy local)
python -m its.evaluation.small_moto_exp `
  --weights models/yolo11n_vn_best.pt `
  --speed-config configs/clips/cctv_dl_dinhtienhoang.json `
  --base-imgsz 640 --exp-imgsz 960 `
  --modes detect track --warmup 10 --frames 60 --device cpu `
  --speed-out data/metadata/its39_speed_tradeoff.csv `
  --visual-frames 150 900 --visual-dir outputs/its39_small_moto
```

Chấm đủ 8.033 ảnh test và đo tốc độ trên Colab Tesla T4: mở [`notebooks/exp_its39_small_moto.ipynb`](../notebooks/exp_its39_small_moto.ipynb) → chọn **Runtime → T4 GPU → Run all**.
