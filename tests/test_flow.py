"""ITS-33: lưu lượng theo lớp mỗi cửa sổ và quy đổi PCU."""

import pandas as pd
import pytest

from its.analytics.aggregate import flow_per_window
from its.schema import CountEvent, columns

PCU = {"motorcycle": 0.3, "car": 1.0, "bus": 2.5, "truck": 2.5}


def events(rows: list[tuple[float, str, str]]) -> pd.DataFrame:
    data = [CountEvent(int(t * 30), t, i, cls, "L1", d) for i, (t, cls, d) in enumerate(rows)]
    return pd.DataFrame(data, columns=columns(CountEvent))


def test_counts_per_class_both_directions_and_pcu():
    ev = events([(1, "motorcycle", "in"), (2, "motorcycle", "out"), (59.9, "car", "in"),
                 (60, "bus", "out"), (61, "truck", "in"), (125, "motorcycle", "in")])
    out = flow_per_window(ev, 60, PCU)
    assert list(out.columns) == ["window_start_s", "motorcycle", "car", "bus", "truck", "flow_total", "flow_pcu"]
    rows = {r.window_start_s: r for r in out.itertuples()}
    assert set(rows) == {0, 60, 120}  # cửa sổ 0 xe không có ở đây
    assert (rows[0].motorcycle, rows[0].car, rows[0].flow_total, rows[0].flow_pcu) == (2, 1, 3, 1.6)
    assert (rows[60].bus, rows[60].truck, rows[60].flow_total, rows[60].flow_pcu) == (1, 1, 2, 5.0)
    assert rows[120].flow_pcu == 0.3


def test_pcu_from_config_changes_result():
    ev = events([(1, "motorcycle", "in")] * 10)
    assert flow_per_window(ev, 60, {**PCU, "motorcycle": 0.5})["flow_pcu"].tolist() == [5.0]


def test_empty_and_bad_input():
    assert flow_per_window(events([]), 60, PCU).empty
    with pytest.raises(ValueError):
        flow_per_window(events([(1, "bicycle", "in")]), 60, PCU)
    with pytest.raises(ValueError):
        flow_per_window(events([(1, "car", "in")]), 0, PCU)
