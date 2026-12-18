"""ITS-26 (1 chiều theo lớp), ITS-27 (2 chiều, chống đếm trùng) | TV3 + Leader
Đếm xe cắt vạch. Neo là điểm giữa đáy bbox; vạch kẻ trái -> phải: đi xuống = "out", đi lên = "in".
ITS-27: mỗi track_id đếm tối đa 1 lần trên mỗi vạch (rung quanh vạch, quay đầu, mất track vài frame cùng id
vẫn chỉ 1 sự kiện). Gợi ý: sv.LineZone(..., minimum_crossing_threshold=3) + tập track_id đã đếm.
Tiêu chí: tests/test_counting.py (tự bỏ qua khi lớp còn là stub). Thêm ca quỹ đạo giả: ITS-30 (TV1).
"""

import math

import supervision as sv

from its.classes import CLASSES
from its.config import Line
from its.schema import CountEvent


class LineCounter:
    def __init__(self, line: Line):
        self.line = line
        self.previous = {}
        self.counted = set()
        self.dx = line.end[0] - line.start[0]
        self.dy = line.end[1] - line.start[1]
        self.length = math.hypot(self.dx, self.dy)
        if not self.length:
            raise ValueError("Vạch đếm phải có độ dài dương")

    def update(self, detections: sv.Detections, frame: int, time_s: float) -> list[CountEvent]:
        if detections.tracker_id is None or detections.class_id is None:
            return []
        events = []
        anchors = detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        for tid, cid, (x, y) in zip(detections.tracker_id, detections.class_id, anchors, strict=True):
            if tid < 0 or tid in self.counted or not 0 <= cid < len(CLASSES):
                continue
            x, y = x - self.line.start[0], y - self.line.start[1]
            side = (self.dx * y - self.dy * x) / self.length
            if abs(side) <= 2:  # Bỏ qua rung sát vạch, giữ vị trí ổn định trước đó.
                continue
            along = (self.dx * x + self.dy * y) / self.length
            old = self.previous.get(tid)
            self.previous[tid] = side, along, frame
            if old is None or old[0] * side >= 0 or frame - old[2] > 30:
                continue
            # Nội suy giao điểm để loại xe vượt ngoài hai đầu vạch.
            crossing = old[1] + (along - old[1]) * old[0] / (old[0] - side)
            if 0 <= crossing <= self.length:
                direction = "out" if side > 0 else "in"
                events.append(CountEvent(frame, time_s, int(tid), CLASSES[cid], self.line.id, direction))
                self.counted.add(tid)
                del self.previous[tid]
        return events
