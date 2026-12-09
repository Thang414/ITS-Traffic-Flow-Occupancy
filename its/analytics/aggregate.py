"""ITS-33 (lưu lượng/PCU), ITS-34 (tổng hợp), ITS-35 (phân loại trạng thái) | Leader
Gộp events.csv + occupancy thành summary.csv theo cửa sổ window_s (cột: its.schema.MinuteSummary).
"""

import math
from bisect import bisect_right

import pandas as pd

from its.classes import CLASSES
from its.config import Config
from its.schema import LEVELS


def flow_per_window(events: pd.DataFrame, window_s: int, pcu: dict[str, float]) -> pd.DataFrame:
    """events theo cột của CountEvent -> mỗi cửa sổ [k*window_s, (k+1)*window_s) một dòng, cột:
    window_start_s, motorcycle, car, bus, truck, flow_total, flow_pcu.

    Đếm mọi lần cắt vạch, cộng cả 2 hướng; flow_pcu = tổng (số xe lớp c x pcu[c]), hệ số lấy từ config.
    Chỉ trả cửa sổ có xe; cửa sổ trống (0 xe) do summarize (ITS-34) điền theo độ dài video.
    """
    cols = ["window_start_s", *CLASSES, "flow_total", "flow_pcu"]
    if window_s <= 0:
        raise ValueError("window_s phải > 0")
    if events.empty:
        return pd.DataFrame(columns=cols)
    unknown = set(events["cls"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"lớp không hợp lệ trong events: {sorted(unknown)}")
    window = (events["time_s"] // window_s * window_s).rename("window_start_s")
    out = pd.crosstab(window, events["cls"]).reindex(columns=list(CLASSES), fill_value=0).reset_index()
    out.columns.name = None
    out["flow_total"] = out[list(CLASSES)].sum(axis=1)
    out["flow_pcu"] = sum(out[c] * pcu[c] for c in CLASSES).round(2)
    return out[cols]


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
