# ITS – Ước lượng lưu lượng & độ chiếm dụng giao thông từ video

![CI](https://github.com/Thang414/ITS-Traffic-Flow-Occupancy/actions/workflows/ci.yml/badge.svg)

Đồ án môn Hệ thống giao thông thông minh (đề tài #35).
**Phạm vi đo** — Mỗi clip Đắk Lắk chỉ đo nhánh đường gần camera theo hai chiều qua L1. Lưu lượng và PCU tính tại đoạn vạch này. Occupancy và mức giao thông chỉ mô tả vùng có hai vòng đo trên nhánh đó. Không suy rộng cho toàn nút giao hoặc cộng hai clip sáng và chiều thành hai nhánh. Xem [quy ước đo](data/README.md#pham-vi-do).

Pipeline: YOLO11 (detect) → ByteTrack → đếm qua vạch 2 chiều theo 4 lớp xe → Time Occupancy trên vòng từ ảo → phân loại trạng thái giao thông → Streamlit dashboard.

## Cấu trúc

```text
its/            Mã nguồn (package): config, schema, data/, inference/, analytics/, evaluation/, tools/
app/            Streamlit dashboard
configs/        Config từng clip (configs/clips/<clip>.json) và bytetrack.yaml
data/           Video, clip, dataset, Ground Truth (xem data/README.md)
models/         Weights fine-tune (không commit, xem models/README.md)
notebooks/      Notebook Colab, thí nghiệm
outputs/        Kết quả chạy (không commit)
tests/          Unit test (pytest)
docs/           Tài liệu kỹ thuật
```

**Ai làm file nào, luồng dữ liệu đi qua module nào:** xem [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md).

## Lệnh chạy

| Việc | Lệnh |
|---|---|
| Tạo lại clip đánh giá từ nguồn | `python -m its.data.cut_clips --sources data/metadata/sources.csv` |
| Tạo dataset YOLO 4 lớp | `python -m its.data.prepare_dataset --src data/raw/kaggle/vietnamese_vehicles` |
| Chọn ROI/vạch/vòng cho clip mới (ITS-23 chưa triển khai) | `python -m its.tools.draw_roi --video data/clips/<clip>.mp4 --out configs/clips/<clip>.json` |
| Chạy pipeline | `python -m its.inference.pipeline --config configs/clips/<clip>.json` |
| Tổng hợp lại summary từ events.csv + loops.csv | `python -m its.analytics.aggregate --config configs/clips/<clip>.json --run outputs/<clip>` |
| Đánh giá với Ground Truth | `python -m its.evaluation.evaluate --pred outputs/<clip> --gt data/evaluation/<clip>` |
| Dashboard | `python -m streamlit run app/dashboard.py` |

## Quy ước làm việc
- Xem [CONTRIBUTING.md](CONTRIBUTING.md): mỗi task Jira một nhánh `ITS-<số>-...`, mở PR vào `main`.
- Ghi mã task trong commit, ví dụ `ITS-27: đếm 2 chiều`.
- Không commit video, weights (`*.pt`), dataset.

## Cài đặt
```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
:: Máy có GPU NVIDIA: thay torch CPU bằng bản CUDA (chạy YOLO nhanh ~5 lần)
pip install --force-reinstall --no-deps torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
ruff check .
pytest -q
```

### Xem kết quả trên bốn clip Đắk Lắk

Chạy từ gốc dự án. Đặt clip vào `data/clips` và model đã huấn luyện vào `models/yolo11n_vn_best.pt`.
Nếu bỏ `--weights`, cấu hình mặc định dùng YOLO11n COCO. Mỗi lần chạy ghi lại kết quả của clip đó.
Ví dụ PowerShell sau cần FFmpeg để tạo bản H.264 cho trình duyệt.

```powershell
foreach ($cfg in Get-ChildItem configs/clips/cctv_dl_*.json) {
    $out = "outputs/$($cfg.BaseName)"
    python -m its.inference.pipeline --config $cfg.FullName --weights models/yolo11n_vn_best.pt
    if ($LASTEXITCODE -ne 0) { break }
    ffmpeg -y -i "$out/annotated.mp4" -c:v libx264 -movflags +faststart "$out/web.mp4"
}
python -m streamlit run app/dashboard.py
```

Bộ đếm dùng điểm giữa đáy khung xe và bỏ qua dao động trong dải ±2 pixel quanh L1.
Trên từng vạch, một xe được tính tối đa một lần đi lên (IN) và một lần đi xuống (OUT).
Đi xuống, quay lên rồi đi xuống lần nữa cho 1 OUT và 1 IN. Để tránh đếm nhầm khi khung xe rung,
lượt quay lại chỉ được xác nhận khi điểm đáy đã đi xa vạch ở cả hai phía
(25% chiều cao khung, tối thiểu 8 pixel). Sự kiện ghi ở frame xác nhận.
Không suy ra lượt cắt vạch giữa hai điểm ổn định cách nhau quá 30 frame.

Khi ByteTrack đổi ID gần vạch, bộ đếm chỉ nối hai đoạn nếu ID cũ vừa mất tối đa 5 frame,
cùng lớp, kích thước và chuyển động phù hợp, và chỉ có một cách ghép ở cả hai phía.
CSV ghi ID đang hiển thị khi xác nhận. Hai ID cùng tồn tại hoặc có nhiều ứng viên sẽ không được ghép.
Đây là ước lượng theo quỹ đạo, vẫn có thể sót hoặc gộp nhầm khi xe che khuất nhau.
