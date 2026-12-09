"""ITS-24 | TV4
Vẽ lên frame: bbox, track_id, lớp, ROI, vạch đếm, vòng từ ảo, bộ đếm theo lớp.
"""

import numpy as np
import supervision as sv

from its.config import Config


def draw(frame: np.ndarray, detections: sv.Detections, cfg: Config, counts: dict[str, int]) -> np.ndarray:
    raise NotImplementedError("ITS-24")
