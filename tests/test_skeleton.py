"""Mọi module trong package import được (bắt lỗi cú pháp / import sai từ sớm) và schema khớp tài liệu."""

import importlib
import pkgutil

import its
from its.schema import CountEvent, LoopState, MinuteSummary, columns


def test_all_modules_import():
    for m in pkgutil.walk_packages(its.__path__, "its."):
        importlib.import_module(m.name)


def test_csv_columns():
    assert columns(CountEvent) == ["frame", "time_s", "track_id", "cls", "line_id", "direction"]
    assert columns(LoopState) == ["frame", "time_s", "loop_id", "occupied"]
    assert columns(MinuteSummary)[:5] == ["window_start_s", "motorcycle", "car", "bus", "truck"]
