import numpy as np
import supervision as sv

from its.inference.zones import filter_in_roi


def test_filter_in_roi():
    roi = [
        (0, 0),
        (100, 0),
        (100, 100),
        (0, 100),
    ]

    detections = sv.Detections(
        xyxy=np.array(
            [
                [20, 20, 40, 60],    # Xe trong ROI
                [110, 20, 130, 60],  # Xe ngoài ROI
            ],
            dtype=np.float32,
        ),
        class_id=np.array([0, 1]),
    )

    result = filter_in_roi(detections, roi)

    assert len(result) == 1
    assert result.class_id.tolist() == [0]


def test_filter_in_roi_empty_detections():
    roi = [
        (0, 0),
        (100, 0),
        (100, 100),
        (0, 100),
    ]

    detections = sv.Detections.empty()

    result = filter_in_roi(detections, roi)

    assert len(result) == 0


def test_filter_in_roi_invalid_polygon():
    detections = sv.Detections.empty()

    roi = [(0, 0), (100, 0)]

    try:
        filter_in_roi(detections, roi)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")

def test_roi_preserves_boundary_and_tracking_data():
    roi = [(10, 0), (100, 0), (100, 100), (10, 100)]
    det = sv.Detections(
        xyxy=np.array([[5, 0, 14, 50], [5, 0, 15, 50], [20, 10, 40, 101]], dtype=float),
        tracker_id=np.array([7, 8, 9]),
        class_id=np.array([2, 1, 0]),
        data={"name": np.array(["a", "b", "c"])},
    )
    kept = filter_in_roi(det, roi)
    assert kept.tracker_id.tolist() == [8]
    assert kept.class_id.tolist() == [1]
    assert kept.data["name"].tolist() == ["b"]
