"""ITS-22 | TV3
Bỏ các xe nằm ngoài vùng đường ROI (dùng điểm đáy giữa của bbox).
"""

import cv2
import numpy as np
import supervision as sv

from its.config import Point


def filter_in_roi(detections: sv.Detections, roi: list[Point]) -> sv.Detections:
    """Chỉ giữ lại các detection có điểm đáy giữa nằm trong ROI."""
    if len(roi) < 3:
        raise ValueError("ROI must contain at least 3 points")

    polygon = np.asarray(roi, dtype=np.float32)
    points = detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    # Cùng quy ước với loop_states, không làm tròn điểm ngoài vào cạnh ROI.
    mask = np.fromiter(
        (cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0 for x, y in points),
        dtype=bool,
        count=len(detections),
    )
    return detections[mask]
