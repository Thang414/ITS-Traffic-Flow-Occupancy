# Dữ liệu

Video, ảnh và dataset **không commit** (nặng hàng GB, lưu Google Drive nhóm [`ITS_Data/`](https://drive.google.com/drive/u/0/search?q=ITS_Data)). Repo chỉ chứa script tạo lại dữ liệu và các CSV nhỏ: nguồn, thống kê, cách chia tập, Ground Truth.

| Thư mục | Nội dung | Ai chuẩn bị |
|---|---|---|
| `raw/videos/` | Video gốc tải về (UIT-ADrone, YouTube CCTV) | TV1 – ITS-11, ITS-12 |
| `raw/kaggle/` | Dataset ảnh gốc tải từ Kaggle | TV2 – ITS-14 |
| `clips/` | Clip Đắk Lắk dài 4–8 phút, 30 fps, 1280×720 | TV1 – ITS-13 |
| `vehicle_detection/` | Dataset YOLO 4 lớp: `images/`, `labels/`, `data.yaml` | TV2 – ITS-15 |
| `evaluation/<clip>/` | `counts_ground_truth.csv`, `occupancy_ground_truth.csv` | ITS-45..49 |
| `metadata/` | `sources.csv` (nguồn từng clip), `dataset_stats.csv`, `dataset_split.csv`, các file mẫu `*.example.csv` | TV1, TV2 |

## Cách lấy dữ liệu

**Cách nhanh:** tải thư mục [`ITS_Data/`](https://drive.google.com/drive/u/0/search?q=ITS_Data) trên Drive nhóm, chép `clips/` vào `data/`. Nếu thiếu clip chiều Đinh Tiên Hoàng, tạo lại từ nguồn bên dưới. Khi cần huấn luyện, giải nén `datasets/vehicle_detection.zip` để có `data/vehicle_detection/`. Liên kết tìm thư mục theo tên trên Drive của bạn. Nếu chưa thấy thư mục, hãy liên hệ trưởng nhóm để được cấp quyền.

**Tạo lại từ nguồn gốc** (cần `ffmpeg` trong PATH; Windows: `winget install Gyan.FFmpeg`):

```bash
# Clip đánh giá: tự tải từ Google Drive / YouTube theo sources.csv rồi cắt, chuẩn hóa
python -m its.data.cut_clips --sources data/metadata/sources.csv

# Dataset ảnh: cần tài khoản Kaggle + token (kaggle.com > Settings > API > Create New Token)
pip install kaggle six
kaggle datasets download -d duongtran1909/vietnamese-vehicles-dataset -p data/raw/kaggle/vietnamese_vehicles --unzip
python -m its.data.prepare_dataset --src data/raw/kaggle/vietnamese_vehicles

# Kiểm tra camera có đứng yên (trước khi chọn video mới)
python -m its.data.check_stability data/raw/videos/*.mp4
```

## 1. Video giao thông (đếm lưu lượng, độ chiếm dụng, Ground Truth)

Quy tắc chọn clip: **camera phải đứng yên** (vạch đếm và vòng từ ảo vẽ cố định trên khung hình). Chạy `check_stability`: độ trôi ≤ 20 px trên khung rộng 960 px (≈2%) và xoay ≤ 1°. Clip 5 phút liền, không có đoạn cắt cảnh, không có bbox/chữ vẽ sẵn che xe.

Mọi clip phải có 1 dòng trong [`metadata/sources.csv`](metadata/sources.csv) trước khi dùng. Tên clip viết thường, không dấu. Tên clip = tên config `configs/clips/<clip>.json` = thư mục `evaluation/<clip>/` = `outputs/<clip>/`.

### Data card UIT-ADrone (ITS-11)

- Nguồn: [UIT-Together](https://uit-together.github.io/datasets/UIT-ADrone), thư mục Google Drive công khai, không cần đăng ký. Không ghi license riêng; khi dùng phải trích dẫn: T. M. Tran, T. N. Vu, T. V. Nguyen, K. Nguyen, "UIT-ADrone: A Novel Drone Dataset for Traffic Anomaly Detection", IEEE JSTARS, 2023, doi:10.1109/JSTARS.2023.3285905.
- Toàn bộ: 51 video, khoảng 6,5 giờ, quay bằng DJI Mavic Mini 2 ở độ cao 50–70 m, các vòng xoay ở TP.HCM, rất nhiều xe máy. Khoảng 4 MB/giây video (cả bộ ~90 GB) nên chỉ tải video cần dùng.
- Kèm nhãn bbox định dạng COCO (`train.json`, `test.json`) cho bài toán phát hiện bất thường; dự án không dùng nhãn này.

| Video | Thời lượng | FPS | Độ phân giải | Cảnh | Camera | Dùng |
|---|---|---|---|---|---|---|
| `DJI_0065.MP4` | 5:18 | 29,97 | 1920×1080 | Vòng xoay đường lớn, xe máy + ô tô + buýt, nhìn thẳng xuống | Trôi 19 px, xoay 0,5° → đạt | ❌ xem dưới |
| `50m_90d_morning_16_3.MP4` | 6:21 | 29,97 | 1920×1080 | Vòng xoay nhỏ trong làng ĐHQG, xe thưa | Xoay 2,6° → không đạt | ❌ |
| `70m_90d_morning_4_3.MP4` | 3:17 | 29,97 | 1920×1080 | Vòng xoay nhỏ, có xe buýt | Drone quay vòng (173°) → không đạt | ❌ |

**Kết luận: không dùng UIT-ADrone cho đánh giá.** YOLO11n/11s pretrained COCO gần như không phát hiện được xe nhìn thẳng từ trên xuống (nhận xe máy thành person, airplane, broccoli), và dataset fine-tune là ảnh CCTV góc nghiêng nên cũng không bù được. Dự án đánh giá trên camera cố định góc nghiêng, đúng loại camera của hệ thống giám sát giao thông thật.

### Video CCTV YouTube (ITS-12) – bộ clip đánh giá phụ

| Clip | Nguồn | Đoạn cắt | Cảnh | Camera | YOLO11n pretrained (xe/frame) |
|---|---|---|---|---|---|
| `cctv_caotoc` | [STRAMS](https://www.youtube.com/watch?v=QuUxHIVUoaY) | 05:00 + 300 s | Cao tốc nhìn từ trên cao, xe thưa | Trôi 2,6 px, xoay 0,1° | ô tô 1,3; tải 0,4 |
| `cctv_nga4_phugiao` | [Camera ngã tư ĐT741 – Tô Lộc](https://www.youtube.com/watch?v=fFJs9EbyA9U) | 02:00 + 300 s | Ngã tư tỉnh lộ, xe máy + nhiều xe tải, có đèn đỏ (xe dồn hàng) | Trôi 0,2 px | ô tô 4,8; tải 2,1; xe máy 0,7; buýt 0,3 |
| `cctv_duongtrencao_hn` | [STRAMS](https://www.youtube.com/watch?v=KnZLJteH6Kc) | 01:00 + 300 s | Đường trên cao Hà Nội, mật độ trung bình | Trôi 1,2 px | ô tô 3,6; tải 0,6; buýt 0,3 |

### Camera giao thông Đắk Lắk (ITS-12) – bộ clip đánh giá chính

Nguồn: danh sách camera của cổng Phản ánh hiện trường tỉnh Đắk Lắk (`citizen-api.daklak.gov.vn/api/APIPAHT/ds_Camera`), 20 camera AI tại các ngã tư Buôn Ma Thuột, 19 camera xem được (10/12/2026). Camera 1920×1080 cố định, góc nghiêng, nhiều xe máy: YOLO11n pretrained nhận được ngay. Luồng là RTSP có kèm tài khoản camera: **không ghi link RTSP vào repo**, chỉ lưu clip đã quay lên Drive nhóm.

| Clip | Camera | Quay lúc | Thời lượng | Camera | YOLO11n pretrained (xe/frame) |
|---|---|---|---|---|---|
| `cctv_dl_dinhtienhoang` | Đinh Tiên Hoàng – Nguyễn Tất Thành | 07:37 (cao điểm) | 240 s (cắt từ 267 s ghép 5 đoạn) | Trôi 0,2 px | ô tô 10,8; xe máy 9,6; tải 0,4 |
| `cctv_dl_dinhtienhoang_pm` | Đinh Tiên Hoàng – Nguyễn Tất Thành (cùng camera) | 17:15 (cao điểm chiều) | 480 s (ghép 9 đoạn trong 10 phút quay) | Trôi 1,1 px | ô tô 12,4; xe máy 11,8; buýt 0,2; tải 0,2 |
| `cctv_dl_ymoan` | Y Moan – Đồng Khởi | 07:48 (cao điểm) | 240 s (cắt từ 243 s ghép 5 đoạn) | Trôi 0,2 px | ô tô 5,4; xe máy 1,8; tải 0,6 |
| `cctv_dl_phanhuychu` | Phan Huy Chú – 30/4 | 07:42 (cao điểm) | 300 s, liền | Trôi 0,3 px | ô tô 2,8; xe máy 1,4; tải 0,6 |

Lưu ý khi dùng: luồng RTSP tự ngắt sau 10–80 giây, nên 2 clip là ghép nhiều đoạn, mỗi chỗ nối mất khoảng 15 giây thực tế. Ground Truth đếm trên chính clip đã ghép nên không lệch, nhưng xe đi ngang đúng chỗ nối có thể bị cắt nửa chừng. Luồng báo 60 fps nhưng thực tế dao động 13–25 fps. Bộ lọc `fps=30` của ffmpeg tính theo timestamp nên clip 30 fps vẫn đúng thời gian thật (lặp khung, không kéo dài); occupancy tính theo giây nên không lệch. Clip ghép được cắt về số phút chẵn (240 s): cửa sổ cuối chỉ vài giây sẽ cho occupancy vô nghĩa (clip 243 s từng ra cửa sổ 3 s bị xếp "Ùn tắc"). Không mở nhiều kết nối cùng lúc tới máy chủ camera: nó ngắt luồng sau vài giây.

Kết quả lịch sử trước khi thu hẹp ROI và dời vòng Phan Huy Chú (10/12/2026, script tạm vì pipeline ITS-29 chưa có: YOLO11n pretrained + ByteTrack + `LineZone` của supervision, vòng từ `loop_states` của ITS-31, tổng hợp bằng `its.analytics.aggregate`). Config vạch đếm và vòng ảo ở `configs/clips/cctv_dl_*.json` (vẽ tay, TV4 có thể vẽ lại bằng `draw_roi`):

| Clip | Xe qua vạch (vào / ra) | Occupancy theo phút (%) | Mức |
|---|---|---|---|
| `cctv_dl_dinhtienhoang` | 74 / 52 | 15,9 · 9,9 · 21,1 · 16,3 | Trung bình, 1 phút Thông thoáng |
| `cctv_dl_dinhtienhoang_pm` | 134 / 158 | 18,2 · 28,9 · 28,7 · 19,3 · 32,4 · 16,4 · 16,2 · 6,7 | Trung bình, 1 phút **Đông đúc**, 1 phút Thông thoáng |
| `cctv_dl_ymoan` | 60 / 49 | 9,4 · 7,8 · 7,9 · 23,3 | Thông thoáng, phút cuối Trung bình |
| `cctv_dl_phanhuychu` | 16 / 22 | 5,7 · 7,8 · 4,7 · 11,3 · 9,1 | Thông thoáng |

Hạn chế đã thấy: ở `cctv_dl_phanhuychu`, nhóm xe máy chờ đèn sát camera (to, che nhau, hình mờ khói) bị YOLO11n pretrained bỏ sót, nên số đếm thấp hơn thực tế; fine-tune (ITS-14/15) để bù phần này. Clip cao điểm chiều `cctv_dl_dinhtienhoang_pm` (cùng camera, cùng config vạch/vòng với bản sáng) đã cho mức "Đông đúc" (phút thứ 5, occupancy 32,4%); vẫn chưa có "Ùn tắc". Lúc ghép 9 đoạn, ffmpeg báo 2 lỗi giải mã ở chỗ nối, có thể vài khung bị nhoè.

Đã xét và loại: các video đường Nguyễn Trãi của STRAMS (đã vẽ sẵn bbox/số đếm lên hình), video Hoàng Minh Giám (camera lia chậm), các video quay tay/dashcam/tổng hợp nhiều cảnh.

Camera cố định đặt cao nhìn chéo xuống, đúng góc của hệ thống giám sát thật. Mỗi clip ghi URL, kênh, mốc cắt trong `sources.csv`; `cut_clips` chỉ tải đúng đoạn 5 phút cần dùng. Video YouTube thuộc bản quyền kênh đăng: chỉ dùng cho học tập, ghi nguồn, không phát hành lại.

## 2. Dataset ảnh để fine-tune YOLO (ITS-14, ITS-15)

Nguồn: Kaggle [`duongtran1909/vietnamese-vehicles-dataset`](https://www.kaggle.com/datasets/duongtran1909/vietnamese-vehicles-dataset), license **CC0**, 4 GB. Ảnh camera giao thông TP.HCM (25 camera `cam_01..cam_25`) cộng vài nguồn Roboflow, ngày và đêm, nhãn YOLO có sẵn.

- Nhãn gốc 8 lớp: 0–3 ban ngày, 4–7 ban đêm, cùng thứ tự motorbike, car, bus (xe khách), truck. `prepare_dataset` đổi về 4 lớp của dự án bằng `id % 4`.
- Đã xét và **bỏ** bộ Kaggle `zoanhy/traffic-vechicle-detection-soict-2024-dataset`: phần train trùng 100% camera `cam_01..cam_10` của bộ trên, phần test không có nhãn.
- Một số ảnh Roboflow là bản tăng cường của cùng một khung hình; `prepare_dataset` gom chúng theo video gốc nên không rơi vào hai tập khác nhau.
- Có 118 ảnh đêm ở Helsinki (`Night-Traffic--Helsinki-Timelapse-`) lẫn trong bộ; số ít, đang nằm ở tập val.

**Chia tập theo camera/video, không chia ngẫu nhiên theo ảnh.** Ảnh cùng một camera gần như giống nhau; chia theo ảnh thì tập test "đã thấy" camera lúc train và mAP sẽ đẹp giả. Danh sách camera của từng tập: [`metadata/dataset_split.csv`](metadata/dataset_split.csv). Thống kê: [`metadata/dataset_stats.csv`](metadata/dataset_stats.csv).

| Tập | Ảnh | motorcycle | car | bus | truck |
|---|---|---|---|---|---|
| train | 34 359 | 178 857 | 71 675 | 7 044 | 13 571 |
| val | 6 878 | 18 119 | 12 141 | 896 | 4 804 |
| test | 8 033 | 38 517 | 11 990 | 3 247 | 6 060 |

Lớp bus và truck ít hơn xe máy hàng chục lần, cần để ý khi đánh giá theo từng lớp.

## Ground Truth

Định dạng CSV: xem các file `metadata/*.example.csv`. Đếm theo cửa sổ 60 giây, theo vạch và hướng. Lưu vào `evaluation/<clip>/counts_ground_truth.csv` và `evaluation/<clip>/occupancy_ground_truth.csv`.

### Đếm lưu lượng (`counts_ground_truth.csv`)

<a id="pham-vi-do"></a>

Mỗi clip đo một nhánh gần camera trên ảnh 1280×720. Dùng clip gốc và tọa độ trong config hiện hành. Video kết quả cũ có thể hiển thị vòng đo khác.

| Camera | Phạm vi L1 theo x | y của L1 | Khoảng y của hai vòng |
|---|---:|---:|---:|
| Đinh Tiên Hoàng (sáng và chiều) | 40–960 | 290 | 300–370 |
| Phan Huy Chú | 150–1000 | 430 | 480–570 |
| Y Moan | 180–1200 | 340 | 360–440 |

- ROI giới hạn vùng xét. Chỉ đếm khi điểm giữa cạnh đáy khung bao xe chuyển từ bên này sang bên kia **trong đoạn L1**. Bỏ qua xe chỉ chạm rồi lùi, xe đi ngoài hai đầu vạch và xe đã ở bên kia khi bắt đầu clip. Mỗi xe tối đa một lần **mỗi hướng** trên L1 trong đoạn quan sát, không đặt lại khi đổi phút. Xe thực sự quay đầu và vượt lại được tính thêm một lượt hướng ngược. Ví dụ OUT → IN → OUT chỉ ghi OUT và IN. Bỏ qua dao động khi xe dừng sát vạch.
- Hướng: **`out` = xe đi xuống, lại gần camera**; **`in` = xe đi lên, ra xa camera** (vạch các clip đều kẻ từ trái sang phải; quy ước của `sv.LineZone`).
- Lớp: `motorcycle` xe máy, `car` ô tô con/bán tải, `bus` xe buýt/xe khách, `truck` xe tải. Không đếm xe đạp, xe ba gác, người đi bộ.
- Mỗi phút (0–60 s, 60–120 s, ...) một dòng cho mỗi hướng. Xe đang qua vạch đúng lúc đổi phút tính vào phút có khung bánh xe chạm vạch.
- Mẹo: tốc độ 0,5×, mỗi lượt chỉ đếm một hướng và một lớp, dùng app bấm đếm; tua lại khi xe che nhau.

### Đếm occupancy (`occupancy_ground_truth.csv`)

Hai vòng là vùng lấy mẫu, không nhất thiết tương ứng chính xác với làn sơn trên đường. Phan Huy Chú đã dời vòng từ y = 300–390 về phía xe chờ đèn. Cần đo lại occupancy clip này nếu đã dùng tọa độ cũ. L1 giữ nguyên trên cả bốn clip.

Mỗi phút, mỗi vòng (`lan1`, `lan2` trong config): đếm số giây có ít nhất một điểm giữa đáy khung xe trong hoặc trên biên vòng, chia 60 ra %. Tua từng giây và ghi giây nào có xe. Tốn công: làm 1–2 clip, vài phút mỗi clip là đủ để so.

### Chia việc và kiểm tra chéo

- Mỗi thành viên một clip, cột `counter` ghi người đếm (TV1–TV4). Ưu tiên `cctv_dl_phanhuychu`: YOLO11 gốc và bản fine-tune lệch nhau nhiều nhất ở clip này.
- Mỗi clip có **1 phút do 2 người đếm độc lập**; tổng lệch quá 5% thì cùng xem lại phút đó. Ghi cả hai bản (khác `counter`) để báo cáo độ tin cậy của Ground Truth.
- Clip ghép nhiều đoạn: xe bị cắt ở chỗ nối thì chỉ đếm nếu thấy rõ bánh xe qua vạch.
