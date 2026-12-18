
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
