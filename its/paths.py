"""Đường dẫn mặc định tính từ gốc repo, không phụ thuộc thư mục đang đứng khi chạy lệnh."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT / "configs" / "clips"
DATA_DIR = ROOT / "data"
RAW_VIDEOS_DIR = DATA_DIR / "raw" / "videos"
CLIPS_DIR = DATA_DIR / "clips"
DATASET_DIR = DATA_DIR / "vehicle_detection"
EVAL_DIR = DATA_DIR / "evaluation"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
