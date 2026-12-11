"""ITS-29: pipeline nối đúng các module. Module của thành viên (video, detector, tracking, ROI, đếm, vẽ) được thay bằng
bản giả, nên test này kiểm cách nối và file đầu ra, không kiểm YOLO."""

import json

import numpy as np
import pandas as pd
import supervision as sv

from its.inference import pipeline
from its.inference.video import VideoMeta
from its.schema import CountEvent, LoopState, MinuteSummary, columns

FPS, N, W, H = 2, 130, 64, 48  # 65 giây -> 2 cửa sổ 60 s


class FakeCounter:
    def __init__(self, line):
        self.line = line

    def update(self, det, frame, time_s):
        if frame == 10:
            return [CountEvent(frame, time_s, 1, "motorcycle", self.line.id, "in")]
        if frame == 125:
            return [CountEvent(frame, time_s, 2, "car", self.line.id, "out")]
        return []


def test_pipeline_ghi_du_file(tmp_path, monkeypatch):
    cfg = {"video": "khong_can.mp4", "roi": [[0, 0], [W, 0], [W, H], [0, H]],
           "lines": [{"id": "L1", "start": [0, 30], "end": [W, 30]}],
           "loops": [{"id": "lan1", "polygon": [[0, 0], [W, 0], [W, H], [0, H]]}]}
    cfg_path = tmp_path / "clip_x.json"
    cfg_path.write_text(json.dumps(cfg))
    box = sv.Detections(xyxy=np.array([[10, 10, 20, 20]], float), class_id=np.array([0]), tracker_id=np.array([1]))
    seen_weights = []

    monkeypatch.setattr(pipeline, "video_meta", lambda p: VideoMeta(FPS, W, H, N))
    monkeypatch.setattr(pipeline, "read_frames", lambda p: ((i, np.zeros((H, W, 3), np.uint8)) for i in range(N)))
    monkeypatch.setattr(pipeline, "Detector", lambda m: seen_weights.append(m.weights))
    # xe nằm trong vòng ở 60 frame đầu (30 s) -> occupancy cửa sổ 0 = 50%
    monkeypatch.setattr(pipeline, "track", lambda d, f: box if pipeline_frame[0] < 60 else box[:0])
    monkeypatch.setattr(pipeline, "filter_in_roi", lambda det, roi: det)
    monkeypatch.setattr(pipeline, "LineCounter", FakeCounter)
    pipeline_frame = [0]

    def fake_draw(frame, det, cfg, counts):
        pipeline_frame[0] += 1
        return frame

    monkeypatch.setattr(pipeline, "draw", fake_draw)

    out = pipeline.run(str(cfg_path), str(tmp_path / "out"), weights="models/x.pt")

    assert seen_weights == ["models/x.pt"]  # --weights ghi đè config
    ev = pd.read_csv(out / "events.csv")
    assert list(ev.columns) == columns(CountEvent) and list(ev.cls) == ["motorcycle", "car"]
    lp = pd.read_csv(out / "loops.csv")
    assert list(lp.columns) == columns(LoopState) and len(lp) == N
    s = pd.read_csv(out / "summary.csv")
    assert list(s.columns) == columns(MinuteSummary)
    assert list(s.motorcycle) == [1, 0] and list(s.car) == [0, 1]
    assert s.occupancy_pct.iloc[0] == 50.0
    assert (out / "annotated.mp4").stat().st_size > 0

