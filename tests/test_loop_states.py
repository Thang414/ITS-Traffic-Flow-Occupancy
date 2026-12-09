"""ITS-31: vòng từ ảo xuất chuỗi 0/1 theo frame cho từng vòng."""

import numpy as np
import supervision as sv

from its.config import Loop
from its.inference.occupancy import loop_states

LOOPS = [Loop("lan1", [(0, 100), (100, 100), (100, 200), (0, 200)]),
         Loop("lan2", [(200, 100), (300, 100), (300, 200), (200, 200)])]


def dets(*boxes):
    return sv.Detections(xyxy=np.array(boxes, dtype=float).reshape(-1, 4))


def occupied(d):
    return {s.loop_id: s.occupied for s in loop_states(d, LOOPS, frame=5, time_s=0.5)}


def test_bottom_center_decides_occupancy():
    # xe 1: đáy (50,150) trong lan1; xe 2: thân đè lên lan2 nhưng đáy (250,90) nằm trên vòng -> chưa chiếm
    assert occupied(dets([30, 100, 70, 150], [230, 50, 270, 90])) == {"lan1": 1, "lan2": 0}


def test_edge_counts_as_inside_and_empty_frame():
    assert occupied(dets([180, 150, 220, 200])) == {"lan1": 0, "lan2": 1}  # đáy (200,200) đúng góc lan2
    states = loop_states(sv.Detections.empty(), LOOPS, frame=7, time_s=0.7)
    assert [(s.frame, s.time_s, s.loop_id, s.occupied) for s in states] == [(7, 0.7, "lan1", 0), (7, 0.7, "lan2", 0)]


def test_sequence_over_frames():
    # xe đi xuống qua lan1: đáy y = 80, 120, 160, 210 -> ngoài, trong, trong, ngoài
    ys = [80, 120, 160, 210]
    seq = [loop_states(dets([40, y - 30, 60, y]), LOOPS, f, f / 30)[0].occupied for f, y in enumerate(ys)]
    assert seq == [0, 1, 1, 0]
