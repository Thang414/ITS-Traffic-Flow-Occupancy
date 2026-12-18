"""ITS-21 (tích hợp), ITS-28 (tinh chỉnh) | TV3
Gán track_id bằng ByteTrack có sẵn trong ultralytics (supervision >= 0.33 đã bỏ ByteTrack).
Tham số nằm ở configs/bytetrack.yaml; ITS-28 sửa file đó, không sửa code.
Gợi ý: detector.model.track(frame, persist=True, tracker=str(TRACKER_CFG), ...) rồi sv.Detections.from_ultralytics.
"""

import numpy as np
import supervision as sv

from its.inference.detector import Detector
from its.paths import ROOT

TRACKER_CFG = ROOT / "configs" / "bytetrack.yaml"


def track(detector: Detector, frame: np.ndarray) -> sv.Detections:
    """Giống Detector.__call__ nhưng có thêm tracker_id; class_id/class_name theo its.classes.CLASSES."""
    result = detector.model.track(frame, persist=True, tracker=str(TRACKER_CFG), **detector.options)
    return detector.convert(result[0])
