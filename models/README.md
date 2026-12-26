# Weights

`*.pt` không commit. Tìm thư mục [`ITS_Data` trên Google Drive](https://drive.google.com/drive/u/0/search?q=ITS_Data), tải `yolo11n_vn_best.pt` ở thư mục gốc và đặt tại:

```
models/yolo11n_vn_best.pt
```

Weights pretrained (`yolo11n.pt`...) được ultralytics tự tải khi chạy lần đầu.

## Kết quả đánh giá trên tập test (ITS-38)

Chấm trên cùng tập test gồm 8.033 ảnh (camera tách hoàn toàn khỏi tập train/val, xem `data/metadata/dataset_split.csv`) bằng `its/evaluation/detection.py`. Số liệu đầy đủ lưu tại [`data/metadata/test_compare.csv`](../data/metadata/test_compare.csv).

| Lớp | mAP50 gốc | mAP50 fine-tune | Chênh lệch mAP50 | mAP50-95 gốc | mAP50-95 fine-tune | Recall gốc | Recall fine-tune |
|---|---:|---:|---:|---:|---:|---:|---:|
| `motorcycle` | 0,226 | 0,862 | +0,636 | 0,072 | 0,559 | 0,180 | 0,746 |
| `car` | 0,523 | 0,882 | +0,359 | 0,307 | 0,675 | 0,519 | 0,824 |
| `bus` | 0,348 | 0,798 | +0,450 | 0,244 | 0,638 | 0,478 | 0,811 |
| `truck` | 0,365 | 0,862 | +0,497 | 0,224 | 0,598 | 0,348 | 0,791 |
| `all` | 0,365 | 0,851 | +0,486 | 0,212 | 0,617 | 0,381 | 0,793 |

Nhận xét chính:

- Cải thiện lớn nhất nằm ở lớp xe máy (`motorcycle`): mAP50 tăng từ 0,226 lên 0,862 (+0,636), mAP50-95 tăng từ 0,072 lên 0,559 (+0,487) và recall tăng từ 0,180 lên 0,746 (+0,566).
- Tổng thể `all` đạt mAP50 0,851 so với 0,365 của mô hình gốc (+0,486, vượt xa ngưỡng +0,05).
- Recall xe máy ở mức 0,746 vẫn dưới ngưỡng 0,800 do xe ở xa, kích thước nhỏ và bị che khuất; hướng thử nghiệm cải thiện thuộc `ITS-39`.
