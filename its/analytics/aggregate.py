"""ITS-33 (lưu lượng/PCU), ITS-34 (tổng hợp), ITS-35 (phân loại trạng thái) | Leader
Gộp events.csv + occupancy thành summary.csv theo cửa sổ window_s (cột: its.schema.MinuteSummary).
"""

import math
from bisect import bisect_right

import pandas as pd

from its.config import Config
from its.schema import LEVELS


def flow_per_window(events: pd.DataFrame, window_s: int, pcu: dict[str, float]) -> pd.DataFrame:
    raise NotImplementedError("ITS-33")


def classify_level(occupancy_pct: float, thresholds: list[float]) -> str:
    """Trả một giá trị trong its.schema.LEVELS theo Time Occupancy (%) và 3 ngưỡng tăng dần [t1, t2, t3] trong config:
    < t1 Thông thoáng, [t1, t2) Trung bình, [t2, t3) Đông đúc, >= t3 Ùn tắc. Đúng bằng ngưỡng thì xếp lên mức trên.

    Chỉ dùng occupancy, không dùng lưu lượng: lưu lượng thấp có thể là đường vắng HOẶC kẹt cứng (xe không qua vạch),
    nên một mình lưu lượng không phân biệt được hai trạng thái ngược nhau; occupancy thì tăng đều theo mức ùn tắc.
    """
    if len(thresholds) != len(LEVELS) - 1:
        raise ValueError(f"cần đúng {len(LEVELS) - 1} ngưỡng")
    if math.isnan(occupancy_pct) or not 0 <= occupancy_pct <= 100:
        raise ValueError(f"occupancy_pct phải trong [0, 100], nhận {occupancy_pct}")
    return LEVELS[bisect_right(thresholds, occupancy_pct)]


def summarize(events: pd.DataFrame, occupancy: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    raise NotImplementedError("ITS-34")
