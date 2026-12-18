from pathlib import Path

import cv2
import numpy as np
import pytest

from its.inference.video import read_frames, video_meta


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    video_path = tmp_path / "sample.avi"

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(
        str(video_path),
        fourcc,
        10.0,
        (64, 48),
    )

    if not writer.isOpened():
        pytest.skip("Cannot create sample video")

    for i in range(8):
        frame = np.full((48, 64, 3), i * 20, dtype=np.uint8)
        writer.write(frame)

    writer.release()
    return video_path


def test_video_meta(sample_video):
    meta = video_meta(str(sample_video))

    assert meta.fps == pytest.approx(10.0)
    assert meta.width == 64
    assert meta.height == 48
    assert meta.frame_count == 8


def test_read_all_frames(sample_video):
    frames = list(read_frames(str(sample_video)))

    assert len(frames) == 8
    assert [index for index, _ in frames] == list(range(8))


def test_read_frames_stride_2(sample_video):
    frames = list(read_frames(str(sample_video), stride=2))

    assert [index for index, _ in frames] == [0, 2, 4, 6]


def test_read_frames_stride_3(sample_video):
    frames = list(read_frames(str(sample_video), stride=3))

    assert [index for index, _ in frames] == [0, 3, 6]


@pytest.mark.parametrize("stride", [0, -1])
def test_invalid_stride(sample_video, stride):
    with pytest.raises(ValueError):
        list(read_frames(str(sample_video), stride=stride))


def test_missing_video(tmp_path):
    path = str(tmp_path / "missing.mp4")
    with pytest.raises(FileNotFoundError, match="missing.mp4"):
        video_meta(path)
    with pytest.raises(FileNotFoundError, match="missing.mp4"):
        list(read_frames(path))


def test_stride_matches_pixels(sample_video):
    for index, frame in read_frames(str(sample_video), stride=3):
        assert frame.mean() == pytest.approx(index * 20, abs=2)
