"""ITS-39: kiểm thử logic so sánh imgsz 640 vs 960, quyết định giữ/bỏ và đo tốc độ."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import supervision as sv

from its.classes import CLASSES
from its.config import ModelCfg
from its.evaluation import small_moto_exp as exp
from its.paths import DATA_DIR, ROOT


def _make_per_class(moto_map50: float, moto_recall: float, all_map50: float) -> pd.DataFrame:
    rows = {
        "motorcycle": [moto_map50, 0.55, 0.90, moto_recall],
        "car": [0.88, 0.67, 0.86, 0.82],
        "bus": [0.80, 0.64, 0.71, 0.81],
        "truck": [0.86, 0.60, 0.83, 0.79],
        "all": [all_map50, 0.62, 0.83, 0.79],
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=["mAP50", "mAP50-95", "precision", "recall"])


def _write_dummy_video(path: Path, frame_count: int = 6, size: tuple[int, int] = (160, 90), fps: float = 10.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    try:
        for i in range(frame_count):
            writer.write(np.full((size[1], size[0], 3), i * 30 % 255, dtype=np.uint8))
    finally:
        writer.release()
    return path


def test_compare_imgsz():
    base = _make_per_class(moto_map50=0.862, moto_recall=0.746, all_map50=0.851)
    cand = _make_per_class(moto_map50=0.892, moto_recall=0.810, all_map50=0.865)
    comp = exp.compare_imgsz(cand, base, exp_imgsz=960, base_imgsz=640)

    assert list(comp.index) == [*CLASSES, "all"]
    assert comp.loc["motorcycle", "recall_delta"] == pytest.approx(0.064, abs=1e-3)
    assert comp.loc["motorcycle", "mAP50_delta"] == pytest.approx(0.030, abs=1e-3)
    assert comp.loc["all", "mAP50_delta"] == pytest.approx(0.014, abs=1e-3)


def test_decide_keep_and_drop_cases():
    base = _make_per_class(moto_map50=0.862, moto_recall=0.746, all_map50=0.851)

    # KEEP: tăng recall rõ, mAP50 tổng không giảm, GPU FPS >= 30
    good = _make_per_class(moto_map50=0.890, moto_recall=0.805, all_map50=0.860)
    res_keep = exp.decide_keep_or_drop(exp.compare_imgsz(good, base), gpu_track_fps=42.0)
    assert res_keep["decision"] == "KEEP"
    assert res_keep["summary"].startswith("GIỮ imgsz=960")

    # DROP: recall xe máy không tăng đủ
    weak_recall = _make_per_class(moto_map50=0.864, moto_recall=0.755, all_map50=0.852)
    res_r = exp.decide_keep_or_drop(exp.compare_imgsz(weak_recall, base), gpu_track_fps=45.0)
    assert res_r["decision"] == "DROP"
    assert not res_r["checks"]["recall_improved"]

    # DROP: tụt mAP50 tổng vượt ngưỡng
    drop_map = _make_per_class(moto_map50=0.880, moto_recall=0.802, all_map50=0.830)
    res_m = exp.decide_keep_or_drop(exp.compare_imgsz(drop_map, base), gpu_track_fps=45.0)
    assert res_m["decision"] == "DROP"
    assert not res_m["checks"]["overall_safe"]

    # DROP: tốc độ GPU < 30 FPS
    res_s = exp.decide_keep_or_drop(exp.compare_imgsz(good, base), gpu_track_fps=18.5)
    assert res_s["decision"] == "DROP"
    assert not res_s["checks"]["speed_ok"]


@pytest.mark.parametrize("mode", ["detect", "track"])
def test_measure_speed_detect_and_track(tmp_path, monkeypatch, mode):
    video = _write_dummy_video(tmp_path / "tiny.mp4", frame_count=6)
    calls = {"detect": 0, "track": 0}
    det_out = sv.Detections(
        xyxy=np.array([[10, 10, 30, 30], [50, 20, 80, 60]], dtype=float),
        class_id=np.array([0, 1], dtype=int),
    )

    class FakeDetector:
        def __init__(self, cfg):
            self.cfg = cfg
            self.options = {}

        def __call__(self, frame):
            calls["detect"] += 1
            return det_out

    def fake_track(detector, frame):
        calls["track"] += 1
        return det_out

    monkeypatch.setattr(exp, "Detector", FakeDetector)
    monkeypatch.setattr(exp, "track", fake_track)

    row = exp.measure_speed(
        video,
        Path("models/yolo11n_vn_best.pt"),
        cfg_base=ModelCfg(),
        clip_name="tiny",
        imgsz=960,
        mode=mode,
        warmup_frames=1,
        max_frames=3,
        device="cpu",
        hardware="TestCPU",
    )
    assert calls[mode] == 4
    assert row["imgsz"] == 960
    assert row["measured_frames"] == 3
    assert row["fps"] > 0
    assert row["avg_motorcycle"] == 1.0
    assert row["avg_car"] == 1.0


def test_merge_speed_csv_preserves_other_devices(tmp_path):
    out_csv = tmp_path / "speed.csv"
    cpu_row = {c: 0 for c in exp.SPEED_COLUMNS}
    cpu_row.update(
        {"device": "cpu", "hardware": "CPU", "mode": "track", "model": "m", "imgsz": 640, "clip": "c", "fps": 5.0}
    )
    exp.merge_speed_csv(out_csv, pd.DataFrame([cpu_row]))

    cuda_row = dict(cpu_row, device="cuda", hardware="T4", imgsz=960, fps=36.5)
    merged = exp.merge_speed_csv(out_csv, pd.DataFrame([cuda_row]))
    assert len(merged) == 2
    assert set(merged["device"]) == {"cpu", "cuda"}


def test_render_side_by_side(tmp_path):
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    det = sv.Detections(xyxy=np.array([[20, 40, 60, 90]], dtype=float), class_id=np.array([0], dtype=int))
    out_png = tmp_path / "sbs.png"
    exp.render_side_by_side(frame, sv.Detections.empty(), det, out_png, base_imgsz=640, exp_imgsz=960)
    img = cv2.imread(str(out_png))
    assert img is not None
    assert img.shape == (360, 1280, 3)


def test_its39_artifacts_consistent():
    comp = pd.read_csv(DATA_DIR / "metadata" / "its39_imgsz_compare.csv", index_col=0)
    assert list(comp.index) == [*CLASSES, "all"]
    assert not comp.isna().any().any()
    assert comp.loc["motorcycle", "recall_640"] == pytest.approx(0.746, abs=1e-3)
    assert comp.loc["motorcycle", "recall_960"] == pytest.approx(0.744, abs=1e-3)
    assert comp.loc["all", "mAP50-95_delta"] == pytest.approx(0.048, abs=1e-3)

    speed = pd.read_csv(DATA_DIR / "metadata" / "its39_speed_tradeoff.csv")
    assert list(speed.columns) == list(exp.SPEED_COLUMNS)
    assert len(speed) == 8
    assert not speed.isna().any().any()
    assert set(speed["device"]) == {"cpu", "cuda"}
    assert set(speed["imgsz"]) == {640, 960}
    assert (speed["fps"] > 0).all()

    gpu_track_960 = float(
        speed[(speed["device"] == "cuda") & (speed["mode"] == "track") & (speed["imgsz"] == 960)]["fps"].iloc[0]
    )
    verdict = exp.decide_keep_or_drop(comp, exp_imgsz=960, base_imgsz=640, gpu_track_fps=gpu_track_960)
    assert verdict["decision"] == "DROP"

    doc = (ROOT / "docs" / "ITS-39.md").read_text(encoding="utf-8")
    assert "its39_imgsz_compare.csv" in doc
    assert "its39_speed_tradeoff.csv" in doc
    assert "DROP" in doc
    assert "0,744" in doc
