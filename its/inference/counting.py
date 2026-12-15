"""ITS-26 (1 chiều theo lớp), ITS-27 (2 chiều, chống đếm trùng) | TV3 + Leader
Đếm xe cắt vạch. Neo là điểm giữa đáy bbox; vạch kẻ trái -> phải: đi xuống = "out", đi lên = "in".
ITS-27: mỗi track_id đếm tối đa 1 lần trên mỗi vạch (rung quanh vạch, quay đầu, mất track vài frame cùng id
vẫn chỉ 1 sự kiện). Gợi ý: sv.LineZone(..., minimum_crossing_threshold=3) + tập track_id đã đếm.
Tiêu chí: tests/test_counting.py (tự bỏ qua khi lớp còn là stub). Thêm ca quỹ đạo giả: ITS-30 (TV1).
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
