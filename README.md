# ITS – Ước lượng lưu lượng & độ chiếm dụng giao thông từ video

![CI](https://github.com/Thang414/ITS-Traffic-Flow-Occupancy/actions/workflows/ci.yml/badge.svg)

Đồ án môn Hệ thống giao thông thông minh (đề tài #35).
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

## Lệnh chạy (khi các task đã xong)

| Việc | Lệnh |
|---|---|
| Tạo lại clip đánh giá từ nguồn | `python -m its.data.cut_clips --sources data/metadata/sources.csv` |
| Tạo dataset YOLO 4 lớp | `python -m its.data.prepare_dataset --src data/raw/kaggle/vietnamese_vehicles` |
| Chọn ROI/vạch/vòng cho clip mới | `python -m its.tools.draw_roi --video data/clips/<clip>.mp4 --out configs/clips/<clip>.json` |
| Chạy pipeline | `python -m its.inference.pipeline --config configs/clips/<clip>.json` |
| Tổng hợp lại summary từ events.csv + loops.csv | `python -m its.analytics.aggregate --config configs/clips/<clip>.json --run outputs/<clip>` |
| Đánh giá với Ground Truth | `python -m its.evaluation.evaluate --pred outputs/<clip> --gt data/evaluation/<clip>` |
| Dashboard | `streamlit run app/dashboard.py` |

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
