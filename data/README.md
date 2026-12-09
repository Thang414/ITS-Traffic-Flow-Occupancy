# Dữ liệu

Video, ảnh và dataset **không commit** (lưu Google Drive nhóm). Chỉ commit CSV nhỏ: metadata và Ground Truth.

| Thư mục | Nội dung | Ai chuẩn bị |
|---|---|---|
| `raw/videos/` | Video gốc tải về (UIT-ADrone, YouTube CCTV) | TV1 – ITS-11, ITS-12 |
| `clips/` | Clip đã cắt ~5 phút, cùng fps/độ phân giải | TV1 – ITS-13 |
| `vehicle_detection/` | Dataset YOLO 4 lớp: `images/`, `labels/`, `data.yaml` | TV2 – ITS-14, ITS-15 |
| `evaluation/<clip>/` | `counts_ground_truth.csv`, `occupancy_ground_truth.csv` | ITS-45..49 |
| `metadata/` | `sources.csv` (nguồn, license từng clip) + các file mẫu `*.example.csv` | TV1 |

- Tên clip viết thường, không dấu: `cctv_vang`, `cctv_dong`, `drone_caodiem`... Tên clip = tên config `configs/clips/<clip>.json` = thư mục `evaluation/<clip>/` = `outputs/<clip>/`.
- Định dạng CSV Ground Truth: xem các file `metadata/*.example.csv`. Đếm theo cửa sổ 60 giây, theo vạch và hướng.
- Mọi clip phải có một dòng trong `metadata/sources.csv` (nguồn, link, license) trước khi dùng.
