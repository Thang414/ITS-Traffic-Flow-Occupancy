# Cấu trúc dự án và phân công file

Chạy mọi lệnh tại **gốc repo** bằng `python -m its.<module>`, không chạy trực tiếp file bên trong package.

## Luồng xử lý

```text
video (data/clips/<clip>.mp4) + config (configs/clips/<clip>.json)
  → video.read_frames → tracking.track (YOLO + ByteTrack) → zones.filter_in_roi
  → counting.LineCounter      → outputs/<clip>/events.csv   (CountEvent)
  → occupancy.loop_states     → outputs/<clip>/loops.csv    (LoopState)
  → analytics.aggregate       → outputs/<clip>/summary.csv  (MinuteSummary)
  → annotate.draw             → outputs/<clip>/annotated.mp4
  → evaluation.evaluate (so với data/evaluation/<clip>/)  → app/dashboard.py hiển thị
```

## File nào, task nào, ai làm

| File | Nội dung | Task | Người |
|---|---|---|---|
| `its/classes.py`, `its/paths.py` | 4 lớp xe, đường dẫn mặc định | – | Leader (đã xong) |
| `its/config.py` | Đọc + kiểm tra config clip | ITS-17 | Leader (đã xong) |
| `its/schema.py`, `docs/schema.md` | Cột của các file CSV đầu ra và tài liệu schema | ITS-18 | Leader (đã xong) |
| `its/data/check_stability.py` | Kiểm tra camera đứng yên | ITS-11 | TV1 |
| `its/data/cut_clips.py` | Tải nguồn + cắt clip bằng ffmpeg | ITS-12, ITS-13 | TV1 |
| `its/data/prepare_dataset.py` | Gộp nhãn 4 lớp, chia tập theo camera, thống kê | ITS-14, ITS-15 | TV2 |
| `its/data/download_demo.py` | Tải clip demo + weights | ITS-66 | TV1 |
| `its/inference/video.py` | Đọc video | ITS-19 | TV3 |
| `its/inference/detector.py` | Bọc YOLO | ITS-20 | TV2 |
| `its/inference/tracking.py` + `configs/bytetrack.yaml` | ByteTrack, tinh chỉnh | ITS-21, ITS-28 | TV3 |
| `its/inference/zones.py` | Lọc theo ROI | ITS-22 | TV3 |
| `its/inference/counting.py` | Đếm qua vạch 1 chiều → 2 chiều | ITS-26 → ITS-27 | TV3 → Leader |
| `its/inference/occupancy.py` | Vòng từ ảo, Time Occupancy | ITS-31, ITS-32 | Leader |
| `its/inference/annotate.py` | Vẽ kết quả lên video | ITS-24 | TV4 |
| `its/inference/pipeline.py` | Ghép toàn bộ luồng | ITS-29 | Leader |
| `its/analytics/aggregate.py` | Lưu lượng/PCU, tổng hợp, mức ùn tắc | ITS-33, 34, 35 | Leader |
| `its/evaluation/evaluate.py` | Accuracy, MAE, MAPE | ITS-50 | Leader |
| `its/tools/draw_roi.py` | Click chọn ROI/vạch/vòng → JSON | ITS-23 | TV4 |
| `app/dashboard.py` | Streamlit | ITS-54..61 | TV4, TV3, TV1, TV2 |
| `tests/` | Unit test | ITS-30 (TV1), ITS-36 (TV4) | |

Mỗi file khung đã có sẵn **chữ ký hàm** và docstring mô tả đầu vào/đầu ra. Làm task nào thì thay
`raise NotImplementedError` trong file đó; **không đổi chữ ký hàm** khi chưa báo Leader, vì module khác đang gọi theo chữ ký đó.

## Quy tắc chung

- Đường dẫn mặc định lấy từ `its/paths.py`, tên lớp từ `its/classes.py`, cột CSV từ `its/schema.py`. Không viết cứng ở chỗ khác.
- Tham số (ngưỡng, PCU, ROI, weights) để trong `configs/`, không viết cứng trong code.
- Tên clip thống nhất: `configs/clips/<clip>.json` ↔ `data/evaluation/<clip>/` ↔ `outputs/<clip>/`.
- Video, ảnh, weights, dataset: lưu Drive nhóm, **không commit** (xem `data/README.md`, `models/README.md`).
- Code mới có logic (vòng lặp, rẽ nhánh, công thức) phải kèm ít nhất 1 test trong `tests/`.

## Kiểm tra trước khi mở PR

```powershell
ruff check .
pytest -q
```
