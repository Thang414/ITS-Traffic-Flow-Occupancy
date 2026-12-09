"""ITS-35: phân loại 4 mức trạng thái theo ngưỡng occupancy trong config."""

import json

import pytest

from its.analytics.aggregate import classify_level
from its.config import parse_config
from its.paths import CONFIGS_DIR
from its.schema import LEVELS

TH = [15, 30, 50]


@pytest.mark.parametrize(
    ("occ", "level"),
    [(0, "Thông thoáng"), (14.99, "Thông thoáng"), (15, "Trung bình"), (29.9, "Trung bình"),
     (30, "Đông đúc"), (50, "Ùn tắc"), (100, "Ùn tắc")],
)
def test_levels_and_boundaries(occ, level):
    assert classify_level(occ, TH) == level


def test_thresholds_come_from_config():
    raw = json.loads((CONFIGS_DIR / "example.json").read_text(encoding="utf-8"))
    cfg = parse_config({**raw, "level_thresholds": [5, 10, 20]})
    assert classify_level(12, cfg.level_thresholds) == "Đông đúc"
    assert {classify_level(x, cfg.level_thresholds) for x in range(0, 101, 5)} == set(LEVELS)


@pytest.mark.parametrize("occ", [-1, 100.1, float("nan")])
def test_bad_occupancy(occ):
    with pytest.raises(ValueError):
        classify_level(occ, TH)


def test_bad_threshold_count():
    with pytest.raises(ValueError):
        classify_level(10, [15, 30])
