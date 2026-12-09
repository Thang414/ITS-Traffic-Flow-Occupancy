# ITS – Ước lượng lưu lượng & độ chiếm dụng giao thông từ video

![CI](https://github.com/Thang414/ITS-Traffic-Flow-Occupancy/actions/workflows/ci.yml/badge.svg)

Đồ án môn Hệ thống giao thông thông minh (đề tài #35).
Pipeline: YOLO11 (detect) → ByteTrack → đếm qua vạch 2 chiều theo 4 lớp xe → Time Occupancy trên vòng từ ảo → phân loại trạng thái giao thông → Streamlit dashboard.

## Cấu trúc
| Thư mục | Nội dung |
|---|---|
| `src/` | Mã nguồn pipeline |
| `configs/` | File JSON ROI, vạch đếm, vòng từ ảo |
| `data/` | Video & dataset (không commit, xem `data/README.md`) |
| `notebooks/` | Notebook Colab, thí nghiệm |
| `tests/` | Unit test (pytest) |
| `outputs/` | Kết quả chạy (không commit) |
| `docs/` | Schema, ghi chú kỹ thuật |

## Quy ước làm việc
- Xem [CONTRIBUTING.md](CONTRIBUTING.md): mỗi task Jira một nhánh `ITS-<số>-...`, mở PR vào `main`.
- Ghi mã task trong commit, ví dụ `ITS-27: đếm 2 chiều`.
- Không commit video, weights (`*.pt`), dataset.

## Cài đặt
```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
ruff check .
pytest -q
```
