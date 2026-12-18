"""ITS-19 | TV3
Đọc video: trả về từng frame kèm chỉ số frame; lấy fps/kích thước.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import supervision as sv


@dataclass(frozen=True)
class VideoMeta:
    fps: float
    width: int
    height: int
    frame_count: int


def video_meta(path: str) -> VideoMeta:
    """Lấy thông tin metadata của video."""
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    info = sv.VideoInfo.from_video_path(path)

    return VideoMeta(
        fps=float(info.fps),
        width=int(info.width),
        height=int(info.height),
        frame_count=int(info.total_frames),
    )


def read_frames(
    path: str,
    stride: int = 1,
) -> Iterator[tuple[int, np.ndarray]]:
    """Sinh (frame_index, frame BGR).

    stride=1: lấy tất cả frame.
    stride=2: lấy frame 0, 2, 4, 6...
    stride=3: lấy frame 0, 3, 6, 9...
    """
    if stride < 1:
        raise ValueError("stride must be greater than or equal to 1")

    if not Path(path).is_file():
        raise FileNotFoundError(path)
    generator = sv.get_video_frames_generator(
        source_path=path,
        stride=stride,
    )

    for frame_index, frame in enumerate(generator):
        original_index = frame_index * stride
        yield original_index, frame
