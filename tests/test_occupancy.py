"""ITS-32: Time Occupancy theo cửa sổ, kiểm bằng chuỗi 0/1 giả."""

import pandas as pd
import pytest

from its.inference.occupancy import time_occupancy
from its.schema import LoopState, columns

FPS = 10


def states(loop_id: str, seq: list[int]) -> pd.DataFrame:
    rows = [LoopState(i, i / FPS, loop_id, v) for i, v in enumerate(seq)]
    return pd.DataFrame(rows, columns=columns(LoopState))


def test_two_windows_per_loop():
    # cửa sổ 1 giây = 10 frame: 3/10 bị chiếm rồi 10/10 bị chiếm
    df = pd.concat([states("lan1", [1] * 3 + [0] * 7 + [1] * 10), states("lan2", [0] * 20)])
    out = time_occupancy(df, window_s=1)
    assert list(out.columns) == ["window_start_s", "loop_id", "occupancy_pct"]
    got = {(r.window_start_s, r.loop_id): r.occupancy_pct for r in out.itertuples()}
    assert got == {(0, "lan1"): 30.0, (1, "lan1"): 100.0, (0, "lan2"): 0.0, (1, "lan2"): 0.0}


def test_short_last_window_uses_frames_it_has():
    # 60s cửa sổ nhưng video chỉ 1.5 giây: 15 frame, 5 bị chiếm -> 33.33%
    out = time_occupancy(states("lan1", [1] * 5 + [0] * 10), window_s=60)
    assert out["window_start_s"].tolist() == [0]
    assert out["occupancy_pct"].tolist() == [33.33]


def test_empty_input():
    out = time_occupancy(pd.DataFrame(columns=columns(LoopState)), window_s=60)
    assert out.empty and list(out.columns) == ["window_start_s", "loop_id", "occupancy_pct"]


def test_bad_window():
    with pytest.raises(ValueError):
        time_occupancy(states("lan1", [1]), window_s=0)
