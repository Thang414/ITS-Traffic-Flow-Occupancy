"""ITS-29 | Leader
Chạy toàn bộ: video + config -> outputs/<clip>/ gồm events.csv, loops.csv, summary.csv, annotated.mp4.
Lệnh: python -m its.inference.pipeline --config configs/clips/<clip>.json
"""

import argparse
from pathlib import Path


def run(config_path: str, out_dir: str | None = None, weights: str | None = None) -> Path:
    """Trả thư mục kết quả. weights ghi đè model.weights trong config (dùng cho ITS-40)."""
    raise NotImplementedError("ITS-29")


def main() -> None:
    ap = argparse.ArgumentParser(description="Đếm lưu lượng & độ chiếm dụng từ video")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out")
    ap.add_argument("--weights")
    a = ap.parse_args()
    print(run(a.config, a.out, a.weights))


if __name__ == "__main__":
    main()
