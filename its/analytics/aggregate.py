"""ITS-33 (lưu lượng/PCU), ITS-34 (tổng hợp), ITS-35 (phân loại trạng thái) | Leader
Gộp events.csv + occupancy thành summary.csv theo cửa sổ window_s (cột: its.schema.MinuteSummary).
"""

import pandas as pd

from its.config import Config


def flow_per_window(events: pd.DataFrame, window_s: int, pcu: dict[str, float]) -> pd.DataFrame:
    raise NotImplementedError("ITS-33")


def classify_level(occupancy_pct: float, thresholds: list[float]) -> str:
    """Trả một giá trị trong its.schema.LEVELS."""
    raise NotImplementedError("ITS-35")


def summarize(events: pd.DataFrame, occupancy: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    raise NotImplementedError("ITS-34")
