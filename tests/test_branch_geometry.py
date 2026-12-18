from pathlib import Path

import cv2
import numpy as np

from its.config import load_config

CLIPS = Path(__file__).resolve().parents[1] / "configs" / "clips"


def test_single_branch_geometry():
    for suffix in ("dinhtienhoang", "dinhtienhoang_pm", "phanhuychu", "ymoan"):
        cfg = load_config(CLIPS / f"cctv_dl_{suffix}.json")
        line, = cfg.lines
        assert line.id == "L1" and line.start[0] < line.end[0]
        assert line.start[1] == line.end[1]
        assert len(cfg.loops) == 2
        roi = np.array(cfg.roi, dtype=np.float32)
        assert cv2.isContourConvex(roi)
        for point in [line.start, line.end, *(p for loop in cfg.loops for p in loop.polygon)]:
            assert cv2.pointPolygonTest(roi, point, False) > 0, (suffix, point)


def test_same_camera_same_geometry():
    am, pm = (load_config(CLIPS / f"cctv_dl_dinhtienhoang{s}.json") for s in ("", "_pm"))
    assert (am.roi, am.lines, am.loops) == (pm.roi, pm.lines, pm.loops)
