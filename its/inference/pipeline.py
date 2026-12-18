"""ITS-29 | Leader
Chạy toàn bộ: video + config -> outputs/<clip>/ gồm events.csv, loops.csv, summary.csv, annotated.mp4.
Lệnh: python -m its.inference.pipeline --config configs/clips/<clip>.json

Mỗi frame: track (ITS-20/21) -> lọc ROI (ITS-22) -> đếm vạch (ITS-26/27) + trạng thái vòng (ITS-31) -> vẽ (ITS-24).
Hết video: ghi events.csv, loops.csv rồi gộp thành summary.csv/json bằng its.analytics.aggregate (ITS-34).
"""

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import pandas as pd

from its.analytics import aggregate
from its.classes import CLASSES
from its.config import load_config
from its.inference.annotate import draw
from its.inference.counting import LineCounter
from its.inference.detector import Detector
from its.inference.occupancy import loop_states
from its.inference.tracking import track
from its.inference.video import read_frames, video_meta
from its.inference.zones import filter_in_roi
from its.paths import OUTPUTS_DIR, ROOT
from its.schema import CountEvent, LoopState, columns


def run(config_path: str, out_dir: str | None = None, weights: str | None = None) -> Path:
    """Trả thư mục kết quả. weights ghi đè model.weights trong config (dùng cho ITS-40)."""
    cfg = load_config(config_path)
    if weights:
        cfg = replace(cfg, model=replace(cfg.model, weights=weights))
    out = Path(out_dir) if out_dir else OUTPUTS_DIR / Path(config_path).stem
    out.mkdir(parents=True, exist_ok=True)
    video = str(ROOT / cfg.video)  # đường dẫn trong config tính từ gốc repo; đường dẫn tuyệt đối giữ nguyên

    meta = video_meta(video)
    detector = Detector(cfg.model)
    counters = [LineCounter(line) for line in cfg.lines]
    counts = dict.fromkeys(CLASSES, 0)
    events: list[CountEvent] = []
    states: list[LoopState] = []
    sink = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), meta.fps,
                           (meta.width, meta.height))
    if not sink.isOpened():
        raise OSError(f"Không tạo được video trong {out}")
    try:
        for i, frame in read_frames(video):
            t = i / meta.fps
            det = filter_in_roi(track(detector, frame), cfg.roi)
            for counter in counters:
                for e in counter.update(det, i, t):
                    events.append(e)
                    counts[e.cls] += 1
            states += loop_states(det, cfg.loops, i, t)
            sink.write(draw(frame, det, cfg, counts))
    finally:
        sink.release()

    pd.DataFrame(events, columns=columns(CountEvent)).to_csv(out / "events.csv", index=False)
    pd.DataFrame(states, columns=columns(LoopState)).to_csv(out / "loops.csv", index=False)
    aggregate.run(Path(config_path), out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Đếm lưu lượng & độ chiếm dụng từ video")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out")
    ap.add_argument("--weights")
    a = ap.parse_args()
    print(run(a.config, a.out, a.weights))


if __name__ == "__main__":
    main()
