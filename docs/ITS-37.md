# Báo cáo huấn luyện YOLO11n trên tập phương tiện Việt Nam (ITS-37)

Tài liệu này ghi nhận thông số, nhật ký huấn luyện và đường cong loss/mAP trích trực tiếp từ tệp trọng số `models/yolo11n_vn_best.pt` (khóa `train_results`, `train_metrics`, `train_args` do Ultralytics `8.4.231` lưu sẵn trong checkpoint).

## 1. Thông tin lần chạy

- Môi trường chạy: Kaggle GPU (`/kaggle/working/runs/yolo11_vn`, notebook `notebooks/train_yolo.ipynb`).
- Thời điểm xuất checkpoint tốt nhất: `2026-12-10T21:28:25Z`.
- Mô hình nền: `yolo11n.pt` (pretrained COCO), fine-tune 4 lớp theo `data/vehicle_detection/data.yaml` (`motorcycle`, `car`, `bus`, `truck`).
- Dữ liệu huấn luyện (tách theo camera, xem `data/metadata/dataset_stats.csv`): 34.359 ảnh train, 6.878 ảnh val, 8.033 ảnh test.
- Siêu tham số chính: `epochs = 30`, `patience = 10`, `imgsz = 640`, `batch = 45`.
- Tổng thời gian chạy: 29 epoch (9.664,72 giây, khoảng 2 giờ 41 phút), dừng sớm ở epoch 29 do không cải thiện chỉ số fitness sau epoch 19.

## 2. Diễn biến loss và mAP trên tập val

Dữ liệu đầy đủ của cả 29 epoch lưu trong repo tại [`data/metadata/train_results_yolo11n_vn.csv`](../data/metadata/train_results_yolo11n_vn.csv). Ảnh đồ thị 10 đường cong (`results.png`) tạo từ tệp này và lưu cùng trọng số tại `ITS_Data/models/yolo11_vn/results.png` (không commit ảnh `*.png` theo `.gitignore`).

| Epoch | Thời gian (s) | train/box_loss | train/cls_loss | val/box_loss | val/cls_loss | Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 539,20 | 1,27059 | 0,92764 | 1,15108 | 0,89273 | 0,63843 | 0,61821 | 0,63020 | 0,41394 |
| 5 | 1.853,44 | 1,08721 | 0,63217 | 1,02722 | 0,77776 | 0,65983 | 0,66959 | 0,67009 | 0,45355 |
| 8 | 2.837,88 | 1,01804 | 0,56940 | 0,95060 | 0,72460 | 0,73155 | 0,71533 | 0,73589 | 0,51688 |
| 10 | 3.489,76 | 0,99481 | 0,55057 | 0,93883 | 0,67530 | 0,74189 | 0,69536 | 0,71857 | 0,50250 |
| 19 (tốt nhất) | 6.436,12 | 0,93552 | 0,49976 | 0,89551 | 0,65322 | 0,74594 | 0,73457 | 0,72973 | 0,52129 |
| 29 (dừng sớm) | 9.664,72 | 0,85008 | 0,42693 | 0,90649 | 0,66642 | 0,73973 | 0,72004 | 0,72004 | 0,51156 |

Nhận xét đường cong huấn luyện:

- Loss huấn luyện giảm đều suốt 29 epoch (`train/box_loss`: 1,271 xuống 0,850; `train/cls_loss`: 0,928 xuống 0,427).
- Loss trên tập val giảm mạnh từ epoch 1 đến epoch 19 (`val/box_loss` chạm đáy 0,89551, `val/cls_loss` còn 0,65322, `val/dfl_loss` đạt 0,88073) và bắt đầu tăng nhẹ từ epoch 20 đến epoch 29 (dấu hiệu quá khớp nhẹ).
- Chỉ số `metrics/mAP50-95(B)` đạt đỉnh 0,52129 tại epoch 19 (khớp hoàn toàn trường `train_metrics` trong `models/yolo11n_vn_best.pt`), với `metrics/mAP50(B)` đạt 0,72973. Sau epoch 19 không có epoch nào vượt đỉnh nên cơ chế dừng sớm (`patience = 10`) kết thúc ở epoch 29.

## 3. Đối chiếu kết quả trên tập test độc lập

Chấm trên 8.033 ảnh tập test (xem bảng chi tiết ở `ITS-38`):

- Tổng thể 4 lớp (`all`): mAP50 đạt 0,851 so với 0,365 của mô hình gốc (+0,486, vượt ngưỡng +0,05); mAP50-95 đạt 0,617 so với 0,212 (+0,405).
- Lớp xe máy (`motorcycle`): mAP50 đạt 0,862 (gốc 0,226), recall đạt 0,746 (gốc 0,180). Mức recall xe máy còn dưới ngưỡng 0,800 do xe nhỏ ở xa và che khuất; phần thử nghiệm cải thiện thuộc `ITS-39`.

## 4. Lệnh dựng lại ảnh đường cong `results.png`

Từ thư mục gốc repo, chạy lệnh sau để dựng lại `results.png` vào `outputs/its37_train_logs/` từ tệp CSV đã commit:

```python
from pathlib import Path
import pandas as pd
from ultralytics.utils.plotting import plot_results

out = Path("outputs/its37_train_logs")
out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv("data/metadata/train_results_yolo11n_vn.csv")
cols = [c for c in df.columns if not c.startswith("lr/pg") or c in ("lr/pg0", "lr/pg1", "lr/pg2")]
tmp = out / "results.csv"
df[cols].to_csv(tmp, index=False)
plot_results(file=str(tmp))
```
