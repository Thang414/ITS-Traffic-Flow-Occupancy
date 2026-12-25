"""Unit tests cho công cụ vẽ ROI (its.tools.draw_roi).

Các test không cần mở cửa sổ GUI thật. Test lỗi GUI sẽ giả lập
cv2.namedWindow() phát sinh cv2.error và kiểm tra hướng dẫn cài OpenCV GUI
được hiển thị đầy đủ.

Nếu cần chạy công cụ vẽ ROI trên máy không có GUI hoặc đang dùng OpenCV headless,
cài bản OpenCV có GUI bằng các lệnh:

    pip uninstall -y opencv-python opencv-python-headless
    pip install opencv-python

Lưu ý: Không chạy đồng thời hai package opencv-python và
opencv-python-headless trong cùng môi trường Python.
"""

import json

import cv2
import numpy as np
import pytest

from its.config import load_config
from its.tools import draw_roi


def _sample_shapes(steps):
    """Tạo các hình mẫu nằm trong ROI cho từng bước."""
    shapes = {
        "roi": [[0, 0], [100, 0], [100, 100], [0, 100]],
    }
    for step in steps:
        if step.group == "line":
            shapes[step.id] = [[10, 10], [90, 10]]
        elif step.group == "loop":
            shapes[step.id] = [[20, 20], [40, 20], [40, 40], [20, 40]]
    return shapes


def _run_main_without_gui(monkeypatch, video, out, extra_args=()):
    """Giả lập frame và thao tác click để kiểm thử main() không cần GUI."""
    monkeypatch.setattr(
        draw_roi,
        "read_frame",
        lambda *_args, **_kwargs: np.zeros((120, 120, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        draw_roi.Picker,
        "run",
        lambda self: _sample_shapes(self.steps),
    )
    monkeypatch.setattr(
        "sys.argv",
        ["draw_roi", "--video", str(video), "--out", str(out), *extra_args],
    )
    draw_roi.main()


def test_create_config_writes_and_loads_default_loop_ids(tmp_path, monkeypatch):
    video = tmp_path / "sample.mp4"
    out = tmp_path / "configs" / "sample.json"

    _run_main_without_gui(monkeypatch, video, out)

    cfg = load_config(out)

    assert [loop.id for loop in cfg.loops] == ["lan1", "lan2"]
    assert len(cfg.roi) == 4
    assert len(cfg.lines) == 1


def test_overwrite_keeps_custom_loop_ids_model_and_pcu(tmp_path, monkeypatch):
    video = tmp_path / "sample.mp4"
    out = tmp_path / "sample.json"

    original = {
        "video": "old.mp4",
        "roi": [[0, 0], [100, 0], [100, 100]],
        "lines": [{"id": "L1", "start": [10, 10], "end": [90, 10]}],
        "loops": [
            {"id": "vong_bac", "polygon": [[10, 10], [20, 10], [20, 20]]},
            {"id": "vong_nam", "polygon": [[30, 30], [40, 30], [40, 40]]},
        ],
        "model": {
            "weights": "models/custom.pt",
            "conf": 0.4,
            "iou": 0.6,
            "imgsz": 640,
        },
        "pcu": {"car": 2.5},
    }
    out.write_text(json.dumps(original), encoding="utf-8")

    _run_main_without_gui(
        monkeypatch,
        video,
        out,
        extra_args=("--overwrite",),
    )

    saved_json = json.loads(out.read_text(encoding="utf-8"))
    assert [loop["id"] for loop in saved_json["loops"]] == [
        "vong_bac",
        "vong_nam",
    ]
    assert saved_json["model"] == original["model"]
    assert saved_json["pcu"] == original["pcu"]

    cfg = load_config(out)
    assert [loop.id for loop in cfg.loops] == ["vong_bac", "vong_nam"]


def test_picker_run_exits_with_gui_install_instructions(monkeypatch):
    def raise_gui_error(*_args, **_kwargs):
        raise cv2.error("GUI is unavailable")

    monkeypatch.setattr(cv2, "namedWindow", raise_gui_error)

    picker = draw_roi.Picker(
        np.zeros((100, 100, 3), dtype=np.uint8),
        draw_roi.make_steps(),
    )

    with pytest.raises(SystemExit) as exc_info:
        picker.run()

    message = str(exc_info.value)
    assert "Cai ban GUI" in message
    assert "pip uninstall -y opencv-python opencv-python-headless" in message
    assert "pip install opencv-python" in message


def test_custom_loop_id_is_reported_outside_roi_and_on_confirm(capsys):
    base = {
        "loops": [
            {"id": "vong_bac", "polygon": []},
            {"id": "vong_nam", "polygon": []},
        ]
    }
    steps = draw_roi.make_steps(n_loops=2, base=base)
    shapes = _sample_shapes(steps)
    shapes["vong_bac"][0] = [150, 150]

    assert draw_roi.outside_roi(shapes, steps) == ["vong_bac"]

    picker = draw_roi.Picker(
        np.zeros((120, 120, 3), dtype=np.uint8),
        steps,
    )
    picker.idx = next(
        index for index, step in enumerate(steps) if step.id == "vong_bac"
    )
    picker.current = []

    picker.confirm()

    assert "vong_bac" in capsys.readouterr().out
