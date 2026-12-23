# Tài liệu schema dữ liệu đầu ra (ITS-18)

Tài liệu này mô tả cấu trúc các tệp CSV và JSON do pipeline (`its/inference/pipeline.py`), mô-đun tổng hợp (`its/analytics/aggregate.py`) và mô-đun đánh giá (`its/evaluation/evaluate.py`) sinh ra hoặc đọc vào. Nguồn định nghĩa chuẩn trong mã nguồn là `its/schema.py`, `its/classes.py` và `its/config.py`.

## 1. Quy ước chung

- Đường dẫn kết quả mỗi lần chạy: `outputs/<clip>/`, trong đó `<clip>` trùng tên tệp cấu hình `configs/clips/<clip>.json`.
- Bảng mã ký tự: UTF-8, có hàng tiêu đề cột ở dòng đầu tiên, phân tách bằng dấu phẩy (`,`).
- Thứ tự cột CSV bắt buộc khớp `columns(CountEvent)`, `columns(LoopState)` và `columns(MinuteSummary)` trong `its/schema.py`.
- Bốn lớp phương tiện (`its.classes.CLASSES`): `motorcycle` (xe máy), `car` (ô tô), `bus` (xe buýt), `truck` (xe tải).
- Hai hướng cắt vạch (`its.schema.DIRECTIONS`): `in` (xe đi lên, ra xa camera) và `out` (xe đi xuống, lại gần camera) khi vạch kẻ từ trái sang phải.
- Bốn mức trạng thái giao thông (`its.schema.LEVELS`): `Thông thoáng`, `Trung bình`, `Đông đúc`, `Ùn tắc`.
- Mốc thời gian `time_s` tính bằng `frame / fps` (đơn vị giây, `frame` bắt đầu từ `0`). Cửa sổ thời gian thứ `k` phủ nửa khoảng `[k * window_s, (k + 1) * window_s)`, với `window_start_s = floor(time_s / window_s) * window_s` (mặc định `window_s = 60` giây).

## 2. Tệp sự kiện đếm: `events.csv`

Đường dẫn: `outputs/<clip>/events.csv`. Lớp dữ liệu tương ứng: `its.schema.CountEvent`.

Mỗi dòng ghi nhận một lượt phương tiện cắt qua một vạch đếm (`LineCounter.update`). Tệp có thể chỉ gồm hàng tiêu đề nếu không có xe nào qua vạch.

| Cột | Kiểu | Đơn vị / miền giá trị | Ý nghĩa |
|---|---|---|---|
| `frame` | `int` | `>= 0` (khung hình) | Chỉ số khung hình phát hiện lượt cắt vạch |
| `time_s` | `float` | giây (`>= 0`) | Thời điểm cắt vạch tính từ đầu video (`frame / fps`) |
| `track_id` | `int` | `>= 0` | Mã định danh quỹ đạo do ByteTrack gán |
| `cls` | `str` | `motorcycle`, `car`, `bus`, `truck` | Lớp phương tiện theo `its.classes.CLASSES` |
| `line_id` | `str` | khớp `lines[].id` trong config | Mã vạch đếm (ví dụ `L1`) |
| `direction` | `str` | `in`, `out` | Hướng xe đi qua vạch |

Ví dụ:

```csv
frame,time_s,track_id,cls,line_id,direction
120,4.0,7,motorcycle,L1,out
154,5.133333333333334,12,car,L1,in
```

## 3. Tệp trạng thái vòng từ ảo: `loops.csv`

Đường dẫn: `outputs/<clip>/loops.csv`. Lớp dữ liệu tương ứng: `its.schema.LoopState`.

Ở mỗi khung hình của video, mỗi vòng từ khai báo trong `cfg.loops` xuất đúng một dòng, kể cả khi vòng không có xe (`occupied = 0`). Điểm kiểm tra nằm trong hoặc trên biên đa giác vòng là điểm chính giữa cạnh đáy khung bao xe (`BOTTOM_CENTER`, `cv2.pointPolygonTest >= 0`).

| Cột | Kiểu | Đơn vị / miền giá trị | Ý nghĩa |
|---|---|---|---|
| `frame` | `int` | `>= 0` (khung hình) | Chỉ số khung hình |
| `time_s` | `float` | giây (`>= 0`) | Thời điểm của khung hình (`frame / fps`) |
| `loop_id` | `str` | khớp `loops[].id` trong config | Mã vòng từ ảo (ví dụ `lan1`, `lan2`) |
| `occupied` | `int` | `0` hoặc `1` | `1` khi có ít nhất một xe chiếm vòng ở khung hình này, `0` khi trống |

Ví dụ:

```csv
frame,time_s,loop_id,occupied
0,0.0,lan1,0
0,0.0,lan2,1
```

## 4. Tệp tổng hợp theo cửa sổ: `summary.csv` và `summary.json`

Đường dẫn: `outputs/<clip>/summary.csv` và `outputs/<clip>/summary.json`. Lớp dữ liệu tương ứng: `its.schema.MinuteSummary`.

Được sinh bởi `its/analytics/aggregate.py` từ `events.csv` và `loops.csv`. Trục cửa sổ thời gian lấy theo `loops.csv`, nên cửa sổ không có xe đi qua vạch vẫn có đủ một dòng với các cột lưu lượng bằng `0`.

| Cột | Kiểu | Đơn vị / miền giá trị | Ý nghĩa |
|---|---|---|---|
| `window_start_s` | `float` | giây (`k * window_s`) | Mốc bắt đầu của cửa sổ thời gian |
| `motorcycle` | `int` | xe / cửa sổ (`>= 0`) | Tổng lượt xe máy qua vạch trong cửa sổ (cộng cả `in` và `out`) |
| `car` | `int` | xe / cửa sổ (`>= 0`) | Tổng lượt ô tô trong cửa sổ |
| `bus` | `int` | xe / cửa sổ (`>= 0`) | Tổng lượt xe buýt trong cửa sổ |
| `truck` | `int` | xe / cửa sổ (`>= 0`) | Tổng lượt xe tải trong cửa sổ |
| `flow_total` | `int` | xe / cửa sổ (`>= 0`) | Tổng bốn lớp phương tiện (`motorcycle + car + bus + truck`) |
| `flow_pcu` | `float` | PCU / cửa sổ (`>= 0`) | Lưu lượng quy đổi xe con, bằng tổng `so_xe[c] * cfg.pcu[c]`, làm tròn 2 chữ số thập phân |
| `occupancy_pct` | `float` | `%` (`0.0` đến `100.0`) | Trung bình độ chiếm dụng theo thời gian (time occupancy) của các vòng từ trong cửa sổ, làm tròn 2 chữ số thập phân |
| `level` | `str` | 4 mức trong `LEVELS` | Trạng thái giao thông phân loại theo `occupancy_pct` và `cfg.level_thresholds = [t1, t2, t3]` |

Quy tắc tính và phân loại trong `its/analytics/aggregate.py`:

- Độ chiếm dụng từng vòng trong cửa sổ (`its.inference.occupancy.time_occupancy`): `100 * (số khung hình có occupied == 1) / (tổng số khung hình thực có trong cửa sổ)`, làm tròn 2 chữ số thập phân. Cửa sổ cuối cùng của video nếu ngắn hơn `window_s` vẫn chia cho số khung hình thực tế của cửa sổ đó.
- Cột `occupancy_pct` trong `summary.csv` là trung bình cộng độ chiếm dụng của tất cả các vòng từ trong cùng `window_start_s`, làm tròn 2 chữ số thập phân.
- Phân loại `level` (`classify_level`, dùng `bisect_right` trên `[t1, t2, t3]`, mặc định `[15, 30, 50]`):
  - `occupancy_pct < t1`: `Thông thoáng`
  - `t1 <= occupancy_pct < t2`: `Trung bình`
  - `t2 <= occupancy_pct < t3`: `Đông đúc`
  - `occupancy_pct >= t3`: `Ùn tắc`
- Tệp `summary.json` chứa mảng đối tượng JSON xuất bằng `orient="records"`, UTF-8 (`force_ascii=False`), khóa từng phần tử trùng tên 9 cột của `summary.csv`.

Ví dụ `summary.csv`:

```csv
window_start_s,motorcycle,car,bus,truck,flow_total,flow_pcu,occupancy_pct,level
0.0,42,8,1,0,51,23.1,12.5,Thông thoáng
60.0,55,10,0,1,66,29.0,24.8,Trung bình
```

## 5. Dữ liệu đếm tay và bảng đánh giá sai số

### 5.1. Dữ liệu đếm tay đầu vào (`data/evaluation/<clip>/`)

Mẫu định dạng đặt tại `data/metadata/counts_ground_truth.example.csv` và `data/metadata/occupancy_ground_truth.example.csv`.

- `counts_ground_truth.csv` (bắt buộc khi chạy `its.evaluation.evaluate`):
  - Cột: `window_start_s, line_id, direction, motorcycle, car, bus, truck, counter`.
  - Ràng buộc: `window_start_s` là bội của `window_s`; `direction` thuộc `{in, out}`; bốn cột số lượng không âm và không để trống. Nếu cùng một `(window_start_s, line_id, direction)` có nhiều dòng do đếm chéo (khác `counter`), bộ đánh giá lấy trung bình cộng.
- `occupancy_ground_truth.csv` (tùy chọn):
  - Cột: `window_start_s, loop_id, occupancy_pct, counter`.
  - Đơn vị `occupancy_pct` là phần trăm (`0` đến `100`).

### 5.2. Bảng kết quả đánh giá đầu ra (`outputs/<clip>/`)

Do `python -m its.evaluation.evaluate --pred outputs/<clip> --gt data/evaluation/<clip>` xuất ra (làm tròn 2 chữ số thập phân):

- `evaluation_counts.csv`: cột `class, gt, pred, accuracy_pct, mae, mape_pct`. Gồm 5 dòng theo thứ tự `motorcycle`, `car`, `bus`, `truck`, `total`. Chỉ chấm những bộ `(window_start_s, line_id, direction)` xuất hiện trong `counts_ground_truth.csv`.
  - `accuracy_pct`: `max(0, 100 * (1 - |pred - gt| / gt))` (NaN nếu `gt == 0`).
  - `mae`: sai số tuyệt đối trung bình theo từng dòng `(cửa sổ, vạch, hướng)`, đơn vị xe.
  - `mape_pct`: sai số phần trăm tuyệt đối trung bình trên các dòng có `gt > 0`.
- `evaluation_occupancy.csv` (chỉ tạo khi có `occupancy_ground_truth.csv`): cột `loop_id, mae_pct_point`, gồm từng vòng từ có trong Ground Truth và dòng tổng hợp `all`, đơn vị điểm phần trăm.

## 6. Kiểm tra đồng bộ với mã nguồn

Mọi thay đổi tên cột hoặc thứ tự cột phải cập nhật đồng thời trong `its/schema.py` và tài liệu này. Bài kiểm thử `tests/test_skeleton.py` kiểm tra danh sách cột của `CountEvent`, `LoopState`, `MinuteSummary` và xác nhận tất cả tên cột đều có mặt trong `docs/schema.md`.
