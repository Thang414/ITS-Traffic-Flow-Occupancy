import numpy as np
import pytest
import supervision as sv

from its.classes import CLASSES
from its.config import ModelCfg
from its.inference.detector import Detector
from its.inference.tracking import track


def _make_fake_yolo(names_dict, calls=None):
    class FakeModel:
        names = names_dict

        def __init__(self, weights):
            if calls is not None:
                calls.append(("init", weights))

        def predict(self, frame, **options):
            if calls is not None:
                calls.append(("predict", options))
            return [None]

        def track(self, frame, **options):
            assert options["persist"]
            assert options["tracker"].endswith("bytetrack.yaml")
            return [None]

    return FakeModel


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


def test_detector_coco_mapping(monkeypatch):
    coco_names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "traffic light"}
    det = sv.Detections(xyxy=np.zeros((6, 4)), class_id=np.array([0, 3, 2, 5, 7, 9]))
    monkeypatch.setattr(sv.Detections, "from_ultralytics", lambda result: det)
    monkeypatch.setattr("ultralytics.YOLO", _make_fake_yolo(coco_names))

    detector = Detector(ModelCfg(weights="yolo11n.pt"))
    result = detector(np.zeros((10, 10, 3), dtype=np.uint8))
    assert result.class_id.tolist() == [0, 1, 2, 3]
    assert result.data["class_name"].tolist() == list(CLASSES)


def test_detector_finetuned_4_classes(monkeypatch):
    its_names = {i: name for i, name in enumerate(CLASSES)}
    det = sv.Detections(xyxy=np.zeros((4, 4)), class_id=np.array([3, 1, 0, 2]))
    monkeypatch.setattr(sv.Detections, "from_ultralytics", lambda result: det)
    monkeypatch.setattr("ultralytics.YOLO", _make_fake_yolo(its_names))

    detector = Detector(ModelCfg(weights="models/yolo11n_vn_best.pt"))
    result = detector(np.zeros((10, 10, 3), dtype=np.uint8))
    assert result.class_id.tolist() == [3, 1, 0, 2]
    assert result.data["class_name"].tolist() == ["truck", "car", "motorcycle", "bus"]


@pytest.mark.parametrize(
    "empty_det",
    [
        sv.Detections.empty(),
        sv.Detections(xyxy=np.zeros((0, 4)), class_id=np.array([], dtype=int)),
        sv.Detections(xyxy=np.zeros((2, 4)), class_id=None),
    ],
)
def test_detector_empty_frame(monkeypatch, empty_det):
    its_names = {i: name for i, name in enumerate(CLASSES)}
    monkeypatch.setattr(sv.Detections, "from_ultralytics", lambda result: empty_det)
    monkeypatch.setattr("ultralytics.YOLO", _make_fake_yolo(its_names))

    detector = Detector(ModelCfg())
    result = detector(np.zeros((10, 10, 3), dtype=np.uint8))
    assert len(result) == 0
    assert result.class_id.tolist() == []
    assert result.data["class_name"].tolist() == []


def test_detector_invalid_model_classes(monkeypatch):
    bad_names = {0: "cat", 1: "dog", 2: "bird", 3: "horse"}
    monkeypatch.setattr("ultralytics.YOLO", _make_fake_yolo(bad_names))

    with pytest.raises(ValueError, match="Model không đúng danh sách lớp ITS hoặc COCO"):
        Detector(ModelCfg(weights="unknown.pt"))


def test_detector_config_switch(monkeypatch):
    calls = []
    its_names = {i: name for i, name in enumerate(CLASSES)}
    monkeypatch.setattr(sv.Detections, "from_ultralytics", lambda result: sv.Detections.empty())
    monkeypatch.setattr("ultralytics.YOLO", _make_fake_yolo(its_names, calls=calls))

    cfg = ModelCfg(weights="custom_yolo.pt", conf=0.42, iou=0.61, imgsz=960)
    detector = Detector(cfg)
    detector(np.zeros((16, 16, 3), dtype=np.uint8))

    assert calls == [
        ("init", "custom_yolo.pt"),
        ("predict", {"conf": 0.42, "iou": 0.61, "imgsz": 960, "verbose": False}),
    ]
