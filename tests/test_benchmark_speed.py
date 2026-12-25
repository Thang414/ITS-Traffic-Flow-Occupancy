"""ITS-25: kiểm thử module đo tốc độ benchmark_speed và tính nhất quán của CSV/báo cáo."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import supervision as sv

from its.config import ModelCfg
from its.evaluation import benchmark_speed as bs
from its.paths import DATA_DIR, ROOT


def _write_dummy_video(path: Path, frame_count: int = 8, size: tuple[int, int] = (160, 90), fps: float = 10.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    try:
        for i in range(frame_count):
            frame = np.full((size[1], size[0], 3), i * 20 % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_summarize_latencies():
    fps, mean_ms, p95_ms = bs.summarize_latencies([0.1, 0.2, 0.1, 0.1, 0.5])
    assert fps == pytest.approx(5.0, abs=1e-2)
    assert mean_ms == pytest.approx(200.0, abs=1e-2)
    assert p95_ms >= mean_ms

    with pytest.raises(ValueError, match="rỗng"):
        bs.summarize_latencies([])
    with pytest.raises(ValueError, match="> 0"):
        bs.summarize_latencies([0.0, 0.0])


def test_resolve_weights(tmp_path):
    label, path = bs.resolve_weights("yolo11s.pt", weights_dir=tmp_path)
    assert label == "yolo11s"
    assert Path(path) == tmp_path / "yolo11s.pt"

    rel_label, rel_path = bs.resolve_weights("models/yolo11n_vn_best.pt", weights_dir=tmp_path)
    assert rel_label == "yolo11n_vn_best"
    assert Path(rel_path) == ROOT / "models" / "yolo11n_vn_best.pt"


@pytest.mark.parametrize("mode", ["detect", "track"])
def test_benchmark_model_detect_and_track(tmp_path, monkeypatch, mode):
    video = _write_dummy_video(tmp_path / "sample.mp4", frame_count=7)
    calls = {"detect": 0, "track": 0}

    det_out = sv.Detections(
        xyxy=np.array([[10, 10, 30, 30], [40, 40, 80, 80], [90, 20, 120, 60]], dtype=float),
        class_id=np.array([0, 0, 1], dtype=int),
    )

    class FakeDetector:
        def __init__(self, cfg):
            self.cfg = cfg
            self.options = {"conf": cfg.conf, "iou": cfg.iou, "imgsz": cfg.imgsz, "verbose": False}

        def __call__(self, frame):
            calls["detect"] += 1
            return det_out

    def fake_track(detector, frame):
        calls["track"] += 1
        return det_out

    monkeypatch.setattr(bs, "Detector", FakeDetector)
    monkeypatch.setattr(bs, "track", fake_track)

    row = bs.benchmark_model(
        video,
        "fake_yolo",
        str(tmp_path / "missing.pt"),
        cfg_base=ModelCfg(weights="unused.pt", imgsz=640),
        clip_name="sample",
        mode=mode,
        warmup_frames=2,
        max_frames=3,
        device="cpu",
        hardware="TestCPU",
    )

    assert calls[mode] == 5  # warmup 2 + measured 3
    assert calls["track" if mode == "detect" else "detect"] == 0
    assert row.device == "cpu"
    assert row.hardware == "TestCPU"
    assert row.mode == mode
    assert row.warmup_frames == 2
    assert row.measured_frames == 3
    assert row.fps > 0
    assert row.latency_p95_ms >= row.latency_mean_ms
    assert row.avg_det_per_frame == 3.0
    assert row.avg_motorcycle == 2.0
    assert row.avg_car == 1.0
    assert row.avg_bus == 0.0
    assert row.avg_truck == 0.0


def test_benchmark_model_invalid_mode(tmp_path):
    video = _write_dummy_video(tmp_path / "sample.mp4", frame_count=2)
    with pytest.raises(ValueError, match="mode"):
        bs.benchmark_model(
            video,
            "fake",
            "fake.pt",
            cfg_base=ModelCfg(),
            clip_name="sample",
            mode="invalid",
        )


def test_merge_benchmark_csv_preserves_other_devices(tmp_path):
    out_csv = tmp_path / "bench.csv"
    cpu_row = {col: 0 for col in bs.BENCHMARK_COLUMNS}
    cpu_row.update(
        {
            "device": "cpu",
            "hardware": "CPU1",
            "mode": "detect",
            "model": "yolo11n",
            "clip": "c1",
            "imgsz": 640,
            "fps": 5,
        }
    )
    bs.merge_benchmark_csv(out_csv, pd.DataFrame([cpu_row]))

    cuda_row = dict(cpu_row, device="cuda", hardware="T4", fps=60)
    cpu_updated = dict(cpu_row, fps=6.5)
    merged = bs.merge_benchmark_csv(out_csv, pd.DataFrame([cuda_row, cpu_updated]))

    assert len(merged) == 2
    assert set(merged["device"]) == {"cpu", "cuda"}
    assert float(merged.loc[merged["device"] == "cpu", "fps"].iloc[0]) == pytest.approx(6.5)
    assert float(merged.loc[merged["device"] == "cuda", "fps"].iloc[0]) == pytest.approx(60.0)


def test_render_comparison_grid(tmp_path):
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    det_non_empty = sv.Detections(
        xyxy=np.array([[20, 30, 80, 90]], dtype=float),
        class_id=np.array([0], dtype=int),
    )
    out_png = tmp_path / "grid.png"
    bs.render_comparison_grid(
        frame,
        [
            ("yolo11n", det_non_empty),
            ("yolo11s", sv.Detections.empty()),
            ("yolo11m", det_non_empty),
            ("yolo11n_vn_best", sv.Detections.empty()),
        ],
        out_png,
    )
    img = cv2.imread(str(out_png))
    assert img is not None
    assert img.shape == (720, 1280, 3)


def test_its25_csv_and_doc_consistent():
    csv_path = DATA_DIR / "metadata" / "model_size_benchmark.csv"
    df = pd.read_csv(csv_path)
    assert list(df.columns) == list(bs.BENCHMARK_COLUMNS)
    assert not df.isna().any().any()
    assert (df["fps"] > 0).all()
    assert (df["latency_p95_ms"] >= df["latency_mean_ms"]).all()

    for mode in ("detect", "track"):
        models_in_mode = set(df.loc[df["mode"] == mode, "model"])
        assert {"yolo11n", "yolo11s", "yolo11m", "yolo11n_vn_best"} <= models_in_mode

    doc = (ROOT / "docs" / "ITS-25.md").read_text(encoding="utf-8")
    assert "model_size_benchmark.csv" in doc
    assert "yolo11n" in doc
    assert "imgsz = 1280" in doc
