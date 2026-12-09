"""ITS-17: config mẫu đọc được, config sai báo lỗi rõ ràng."""

import copy
import json

import pytest

from its.config import ConfigError, load_config, parse_config
from its.paths import CONFIGS_DIR

EXAMPLE = CONFIGS_DIR / "example.json"


def raw():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_example_config_loads():
    cfg = load_config(EXAMPLE)
    assert cfg.lines[0].id == "L1"
    assert [lp.id for lp in cfg.loops] == ["lan1", "lan2"]
    assert cfg.pcu["motorcycle"] == 0.3
    assert cfg.model.conf == 0.3


def test_every_committed_config_is_valid():
    for path in CONFIGS_DIR.glob("*.json"):
        load_config(path)


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda d: d.pop("roi"), "roi"),
        (lambda d: d.update(roi=[[0, 0], [1, 1]]), "ít nhất 3"),
        (lambda d: d.update(lines=[]), "vạch"),
        (lambda d: d["lines"].append(copy.deepcopy(d["lines"][0])), "trùng"),
        (lambda d: d["lines"][0].update(end=d["lines"][0]["start"]), "trùng nhau"),
        (lambda d: d["loops"][0].update(polygon=[[0, "a"], [1, 1], [2, 2]]), "không hợp lệ"),
        (lambda d: d["model"].update(conf=1.5), "conf"),
        (lambda d: d.update(pcu={"bike": 1}), "pcu"),
        (lambda d: d.update(level_thresholds=[50, 30, 15]), "tăng dần"),
        (lambda d: d.update(window_s=0), "window_s"),
    ],
)
def test_invalid_config_rejected(mutate, msg):
    d = raw()
    mutate(d)
    with pytest.raises(ConfigError, match=msg):
        parse_config(d)
