"""Kiểm tra môi trường: các thư viện chính import được và chạy được cơ bản."""

import cv2
import numpy as np
import supervision as sv
import ultralytics


def test_libraries_import():
    assert ultralytics.__version__
    assert sv.__version__


def test_polygon_zone_counts_box_inside():
    # Điểm đáy giữa của box (55, 60) nằm trong ROI 0..100 -> được tính
    zone = sv.PolygonZone(polygon=np.array([[0, 0], [100, 0], [100, 100], [0, 100]]))
    det = sv.Detections(xyxy=np.array([[40.0, 40.0, 70.0, 60.0], [200.0, 200.0, 220.0, 220.0]]))
    assert zone.trigger(det).tolist() == [True, False]


def test_opencv_draws():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    cv2.rectangle(img, (2, 2), (7, 7), (255, 255, 255), -1)
    assert img.sum() > 0
