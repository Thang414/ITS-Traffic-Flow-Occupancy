"""ITS-31 (vòng từ ảo), ITS-32 (Time Occupancy) | Leader
Vòng từ ảo theo làn: 1 nếu có xe chiếm vòng ở frame đó. Xe "chiếm" vòng khi điểm giữa cạnh đáy bbox
(chỗ bánh xe chạm đường) nằm trong đa giác vòng; điểm này ít lệch theo phối cảnh hơn tâm bbox với camera nghiêng.
Time Occupancy (%) = số frame bị chiếm / tổng số frame trong cửa sổ x 100.
"""

import cv2
import numpy as np
import pandas as pd
import supervision as sv

from its.config import Loop
from its.schema import LoopState


def loop_states(detections: sv.Detections, loops: list[Loop], frame: int, time_s: float) -> list[LoopState]:
    """Mỗi vòng từ trả 1 LoopState cho frame này (kể cả khi không có xe -> occupied=0)."""
    points = detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER) if len(detections) else np.empty((0, 2))
    states = []
    for loop in loops:
        poly = np.asarray(loop.polygon, dtype=np.float32)
        hit = any(cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in points)
        states.append(LoopState(frame, time_s, loop.id, int(hit)))
    return states


def time_occupancy(states: pd.DataFrame, window_s: int) -> pd.DataFrame:
    """states theo cột của LoopState (mỗi frame 1 dòng cho mỗi vòng) -> cột: window_start_s, loop_id, occupancy_pct.

    Cửa sổ [k*window_s, (k+1)*window_s). Cửa sổ cuối có thể ngắn hơn window_s (video không chia hết):
    vẫn tính = frame bị chiếm / số frame thực có trong cửa sổ đó.
    """
    cols = ["window_start_s", "loop_id", "occupancy_pct"]
    if window_s <= 0:
        raise ValueError("window_s phải > 0")
    if states.empty:
        return pd.DataFrame(columns=cols)
    df = states.assign(window_start_s=(states["time_s"] // window_s) * window_s)
    out = df.groupby(["window_start_s", "loop_id"], as_index=False)["occupied"].mean()
    out["occupancy_pct"] = (out.pop("occupied") * 100).round(2)
    return out[cols]
