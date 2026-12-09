"""ITS-31 (vòng từ ảo), ITS-32 (Time Occupancy) | Leader
Vòng từ ảo theo làn: 1 nếu có xe chiếm vòng ở frame đó.
Time Occupancy (%) = số frame bị chiếm / tổng số frame trong cửa sổ x 100.
"""

import pandas as pd
import supervision as sv

from its.config import Loop
from its.schema import LoopState


def loop_states(detections: sv.Detections, loops: list[Loop], frame: int, time_s: float) -> list[LoopState]:
    raise NotImplementedError("ITS-31")


def time_occupancy(states: pd.DataFrame, window_s: int) -> pd.DataFrame:
    """states theo cột của LoopState -> cột: window_start_s, loop_id, occupancy_pct."""
    raise NotImplementedError("ITS-32")
