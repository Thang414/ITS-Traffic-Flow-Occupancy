import numpy as np
import supervision as sv

from its.config import Config, Loop
from its.inference.annotate import draw


def test_draw_loop_colors_and_original_frame():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    polygon = [(300, 200), (400, 200), (400, 300), (300, 300)]
    cfg = Config(video="", roi=[], lines=[], loops=[Loop("A", polygon)])
    det = sv.Detections(xyxy=np.array([[320, 150, 360, 250]], dtype=float))
    free = draw(frame, sv.Detections.empty(), cfg, {})
    busy = draw(frame, det, cfg, {"car": 1})
    assert busy.shape == free.shape == frame.shape
    assert not frame.any()
    assert free[270, 380, 1] > free[270, 380, 2]
    assert busy[270, 380, 2] > busy[270, 380, 1]
