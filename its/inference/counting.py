"""ITS-26 (1 chiều theo lớp), ITS-27 (2 chiều, chống đếm trùng) | TV3 + Leader
Đếm xe cắt vạch. Mỗi track_id chỉ được đếm 1 lần mỗi hướng.
Test bằng quỹ đạo giả: ITS-30 (TV1).
"""

import supervision as sv

from its.config import Line
from its.schema import CountEvent


class LineCounter:
    def __init__(self, line: Line):
        raise NotImplementedError("ITS-26")

    def update(self, detections: sv.Detections, frame: int, time_s: float) -> list[CountEvent]:
        """Trả các sự kiện cắt vạch phát sinh ở frame này (thường rỗng)."""
        raise NotImplementedError("ITS-26")
