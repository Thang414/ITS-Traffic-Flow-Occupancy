
"""ITS-22 | TV3
Bỏ các xe nằm ngoài vùng đường ROI (dùng điểm đáy giữa của bbox).
"""

import numpy as np
import supervision as sv

from its.config import Point


def filter_in_roi(detections: sv.Detections, roi: list[Point]) -> sv.Detections:
    """Chỉ giữ lại các detection có điểm đáy giữa nằm trong ROI."""
    if len(roi) < 3:
        raise ValueError("ROI must contain at least 3 points")

    polygon = np.asarray(roi, dtype=np.int64)

    zone = sv.PolygonZone(
        polygon=polygon,
        triggering_anchors=(sv.Position.BOTTOM_CENTER,),
    )

    mask = zone.trigger(detections)

    return detections[mask]
