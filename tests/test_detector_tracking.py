import numpy as np
import supervision as sv

from its.config import ModelCfg
from its.inference.detector import Detector
from its.inference.tracking import track


def test_coco_tracking(monkeypatch):
    det = sv.Detections(xyxy=np.zeros((3, 4)), class_id=np.array([0, 3, 2]),
                        tracker_id=np.array([10, 20, 30]))
    monkeypatch.setattr(sv.Detections, "from_ultralytics", lambda result: det)

    class FakeModel:
        names = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

        def track(self, frame, **options):
            assert options["persist"]
            assert options["tracker"].endswith("bytetrack.yaml")
            return [None]

    monkeypatch.setattr("ultralytics.YOLO", lambda weights: FakeModel())
    detector = Detector(ModelCfg())
    result = track(detector, np.zeros((10, 10, 3), dtype=np.uint8))
    assert result.class_id.tolist() == [0, 1]
    assert result.data["class_name"].tolist() == ["motorcycle", "car"]
    assert result.tracker_id.tolist() == [20, 30]
