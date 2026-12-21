"""ITS-26/27: mỗi xe tối đa một lượt mỗi hướng trên từng đoạn vạch."""

import math
from collections import Counter
from dataclasses import dataclass, field

import supervision as sv

from its.classes import CLASSES
from its.config import Line
from its.schema import CountEvent

MAX_GAP = 30
SWITCH_GAP = 5
DEAD_BAND = 2.0


@dataclass(frozen=True)
class _Point:
    frame: int
    cid: int
    side: float
    along: float
    width: float
    height: float


@dataclass
class _Track:
    last: _Point | None = None
    prior: _Point | None = None
    stable: _Point | None = None
    counted: set[str] = field(default_factory=set)
    armed: bool = False
    pending: str | None = None

    def matches(self, p: _Point) -> bool:
        """Chỉ nối ID mất ngắn hạn khi chuyển động dự đoán đủ gần vạch."""
        a, b = self.prior, self.last
        if a is None or b is None or not 0 < p.frame - b.frame <= SWITCH_GAP:
            return False
        if p.cid != b.cid or not 0 < b.frame - a.frame <= SWITCH_GAP:
            return False
        if not (0.65 * b.width <= p.width <= 1.5 * b.width and 0.65 * b.height <= p.height <= 1.5 * b.height):
            return False
        if max(abs(b.side), abs(p.side)) > max(16, min(60, b.height * 0.6)):
            return False
        delta = b.side - a.side
        if abs(delta) < 0.5 or delta * (p.side - b.side) <= 0:
            return False
        dt = (p.frame - b.frame) / (b.frame - a.frame)
        return (
            abs(p.along - b.along - (b.along - a.along) * dt) <= max(4, b.width * 0.25)
            and abs(p.side - b.side - delta * dt) <= max(6, b.height * 0.2)
        )

    def advance(self, p: _Point, length: float, normal_y: float) -> str | None:
        earlier, previous = self.prior, self.last
        self.prior, self.last = previous, p

        # Không nối hai xe khi tracker giữ ID qua một bước nhảy sau khi đứng yên.
        if previous and earlier and p.frame - previous.frame == 1:
            jump = abs(p.side - previous.side)
            if jump > max(24, previous.height * 0.4) and abs(previous.side - earlier.side) < 1:
                self.stable = None
                self.prior = None
                self.pending = None
                self.armed = False
        old = self.stable
        if abs(p.side) <= DEAD_BAND:
            return None
        # Khi xe bị che phần dưới, đáy bbox có thể nhảy qua vạch dù đầu xe
        # vẫn ở cùng vị trí. Giữ mốc cũ trong lúc chờ khung hồi phục.
        if old and old.side * p.side < 0 and p.height < 0.8 * old.height:
            top_shift = (p.side - old.side) - normal_y * (p.height - old.height)
            if abs(top_shift) < 0.15 * old.height and p.frame - old.frame <= 12:
                return None
        self.stable = p
        if old is None or p.frame - old.frame > MAX_GAP:
            self.armed = False
            self.pending = None
        elif old.side * p.side < 0:
            # Chỉ công nhận giao điểm trong đoạn, kể cả khi xe đi chéo.
            cross = old.along + (p.along - old.along) * old.side / (old.side - p.side)
            direction = "out" if p.side > 0 else "in"
            self.pending = None
            if 0 <= cross <= length and direction not in self.counted and (not self.counted or self.armed):
                self.pending = direction
            self.armed = False

        # Chỉ xác nhận lượt quay lại khi xe đã đi đủ xa ở cả hai phía.
        far = abs(p.side) >= max(8, 0.25 * p.height)
        if far:
            self.armed = True
        if self.pending and (not self.counted or far):
            direction = self.pending
            self.pending = None
            self.counted.add(direction)
            return direction
        return None


class LineCounter:
    def __init__(self, line: Line):
        self.line = line
        self.tracks: dict[int, _Track] = {}
        self.history: dict[int, set[str]] = {}
        self.dx = line.end[0] - line.start[0]
        self.dy = line.end[1] - line.start[1]
        self.length = math.hypot(self.dx, self.dy)
        if not self.length:
            raise ValueError("Vạch đếm phải có độ dài dương")

    def _relink(self, points: dict[int, _Point]) -> None:
        """Ghép duy nhất hai chiều. Không ghép hai xe còn hiện diện cùng lúc."""
        missing = self.tracks.keys() - points.keys()
        candidates = {
            tid: [key for key in missing if self.tracks[key].matches(p)]
            for tid, p in points.items()
            if tid not in self.tracks and tid not in self.history
        }
        uses = Counter(key for keys in candidates.values() for key in keys)
        for tid, keys in candidates.items():
            if len(keys) == 1 and uses[keys[0]] == 1:
                self.tracks[tid] = self.tracks.pop(keys[0])

    def update(self, detections: sv.Detections, frame: int, time_s: float) -> list[CountEvent]:
        """Ghi ID ByteTrack đang hiển thị tại frame xác nhận lượt xe."""
        self.tracks = {k: t for k, t in self.tracks.items() if frame - t.last.frame <= MAX_GAP}
        if detections.tracker_id is None or detections.class_id is None:
            return []
        points = {}
        anchors = detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        for tid, cid, (x, y), box in zip(
            detections.tracker_id, detections.class_id, anchors, detections.xyxy, strict=True
        ):
            if tid < 0 or not 0 <= cid < len(CLASSES):
                continue
            x, y = float(x) - self.line.start[0], float(y) - self.line.start[1]
            side = (self.dx * y - self.dy * x) / self.length
            along = (self.dx * x + self.dy * y) / self.length
            points[int(tid)] = _Point(frame, int(cid), side, along, float(box[2] - box[0]), float(box[3] - box[1]))
        self._relink(points)
        events = []
        for tid, p in points.items():
            if tid not in self.tracks:
                self.tracks[tid] = _Track(counted=self.history.get(tid, set()))
            track = self.tracks[tid]
            direction = track.advance(p, self.length, self.dx / self.length)
            if track.counted:
                self.history[tid] = track.counted
            if direction:
                events.append(CountEvent(frame, time_s, tid, CLASSES[p.cid], self.line.id, direction))
        return events
