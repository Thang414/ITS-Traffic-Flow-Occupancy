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


def test_detection_label_avoids_counts_table(monkeypatch):
    """Nhãn phương tiện không đặt đè lên vùng bảng đếm khi còn vị trí trống."""
    import its.inference.annotate as annotate

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    cfg = Config(video="", roi=[], lines=[], loops=[])
    detections = sv.Detections(
        xyxy=np.array([[15, 130, 60, 180]], dtype=float),
        class_id=np.array([0]),
        tracker_id=np.array([7]),
    )

    # Cố định bảng ở góc trên trái để kiểm tra tình huống nhãn gần bảng.
    monkeypatch.setattr(annotate, "_pick_table_origin", lambda w, h, tw, th, det: (12, 12))
    table_bounds = annotate._counts_table_bounds(frame, {"car": 1}, detections)
    assert table_bounds is not None

    drawn_labels = []
    original_draw_text_box = annotate._draw_text_box

    def capture_text_box(
        canvas, text, x, y_bottom, fg_rgb, border_bgr,
        size=14, pad=4, alpha=0.8
    ):
        label_w, label_h = annotate._label_size(text, size=size, pad=pad)
        drawn_labels.append((x, y_bottom - label_h, x + label_w, y_bottom))
        original_draw_text_box(
            canvas, text, x, y_bottom, fg_rgb, border_bgr,
            size=size, pad=pad, alpha=alpha
        )

    monkeypatch.setattr(annotate, "_draw_text_box", capture_text_box)
    draw(frame, detections, cfg, {"car": 1})

    assert drawn_labels
    assert all(
        not annotate._rectangles_overlap(label_rect, table_bounds)
        for label_rect in drawn_labels
    )


def test_draw_handles_missing_tracker_id():
    """Detection không có tracker_id vẫn được vẽ mà không phát sinh lỗi."""
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cfg = Config(video="", roi=[], lines=[], loops=[])
    detections = sv.Detections(
        xyxy=np.array([[80, 80, 160, 160]], dtype=float),
        class_id=np.array([0]),
        tracker_id=None,
    )

    result = draw(frame, detections, cfg, {"car": 1})

    assert result.shape == frame.shape
    assert not frame.any()
    assert result.any()
