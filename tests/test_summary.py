"""ITS-34: gộp lưu lượng + occupancy + trạng thái thành summary theo schema."""

import json
import shutil

import pandas as pd
import pytest

from its.analytics.aggregate import run, summarize
from its.config import load_config
from its.inference.occupancy import time_occupancy
from its.paths import CONFIGS_DIR
from its.schema import LEVELS, CountEvent, LoopState, MinuteSummary, columns

FPS = 10
CFG = load_config(CONFIGS_DIR / "example.json")  # window_s 60, ngưỡng 15/30/50, pcu xe máy 0.3


def loop_states(seconds: int, occupied_from: dict[str, float]) -> pd.DataFrame:
    """Mỗi vòng bị chiếm từ giây occupied_from[loop] trở đi."""
    rows = [LoopState(f, f / FPS, lp, int(f / FPS >= start))
            for lp, start in occupied_from.items() for f in range(seconds * FPS)]
    return pd.DataFrame(rows, columns=columns(LoopState))


def events(rows: list[tuple[float, str]]) -> pd.DataFrame:
    data = [CountEvent(int(t * FPS), t, i, cls, "L1", "in") for i, (t, cls) in enumerate(rows)]
    return pd.DataFrame(data, columns=columns(CountEvent))


def test_summary_fills_empty_minutes_and_classifies():
    # 3 phút; lan1 bị chiếm từ giây 150 (phút 3: 50%), lan2 không bao giờ -> trung bình 0, 0, 25%
    occ = time_occupancy(loop_states(180, {"lan1": 150, "lan2": 999}), CFG.window_s)
    ev = events([(5, "motorcycle"), (10, "car"), (130, "bus")])  # phút 2 không có xe
    out = summarize(ev, occ, CFG)
    assert list(out.columns) == columns(MinuteSummary)
    assert out["window_start_s"].tolist() == [0, 60, 120]
    assert out["flow_total"].tolist() == [2, 0, 1]
    assert out["flow_pcu"].tolist() == [1.3, 0.0, 2.5]
    assert out["occupancy_pct"].tolist() == [0.0, 0.0, 25.0]
    assert out["level"].tolist() == ["Thông thoáng", "Thông thoáng", "Trung bình"]
    assert set(out["level"]) <= set(LEVELS)


def test_summary_rejects_bad_input():
    occ = time_occupancy(loop_states(60, {"lan1": 0}), CFG.window_s)
    with pytest.raises(ValueError):  # có xe ở phút không có dữ liệu vòng từ
        summarize(events([(90, "car")]), occ, CFG)
    with pytest.raises(ValueError):
        summarize(events([]), occ.iloc[0:0], CFG)


def test_run_writes_csv_and_json(tmp_path):
    loop_states(90, {"lan1": 30, "lan2": 999}).to_csv(tmp_path / "loops.csv", index=False)
    events([(1, "truck")]).to_csv(tmp_path / "events.csv", index=False)
    shutil.copy(CONFIGS_DIR / "example.json", tmp_path / "cfg.json")
    run(tmp_path / "cfg.json", tmp_path)
    csv = pd.read_csv(tmp_path / "summary.csv")
    assert list(csv.columns) == columns(MinuteSummary) and len(csv) == 2
    rows = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert rows[0]["truck"] == 1 and rows[0]["level"] in LEVELS
