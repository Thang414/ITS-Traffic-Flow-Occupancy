"""ITS-24: temporary text-free rendering while the annotated labels are reviewed."""

import cv2
import numpy as np
import supervision as sv

from its.config import Config
from its.inference.occupancy import loop_states


def draw(frame: np.ndarray, detections: sv.Detections, cfg: Config, counts: dict[str, int]) -> np.ndarray:
    """Keep the pipeline interface and draw only geometry on a copy."""
    canvas = frame.copy()
    if cfg.roi:
        cv2.polylines(canvas, [np.int32(cfg.roi)], True, (255, 255, 0), 2)
    for line in cfg.lines:
        cv2.line(canvas, tuple(map(int, line.start)), tuple(map(int, line.end)), (0, 255, 255), 2)
    states = loop_states(detections, cfg.loops, frame=0, time_s=0.0)
    for loop, state in zip(cfg.loops, states, strict=True):
        color = (0, 0, 220) if state.occupied else (0, 200, 0)
        polygon = np.int32(loop.polygon)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [polygon], color)
        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, dst=canvas)
        cv2.polylines(canvas, [polygon], True, color, 2)
    for x1, y1, x2, y2 in detections.xyxy.astype(int):
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (255, 180, 40), 2)
    return canvas
