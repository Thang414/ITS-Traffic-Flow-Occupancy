"""ITS-22 | TV3
Bỏ các xe nằm ngoài vùng đường ROI (dùng điểm đáy giữa của bbox).
"""

import supervision as sv

from its.config import Point


def filter_in_roi(detections: sv.Detections, roi: list[Point]) -> sv.Detections:
    raise NotImplementedError("ITS-22")
