"""ITS-19 | TV3
Đọc video: trả về từng frame kèm chỉ số frame; lấy fps/kích thước.
Gợi ý: sv.VideoInfo.from_video_path, sv.get_video_frames_generator.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VideoMeta:
    fps: float
    width: int
    height: int
    frame_count: int


def video_meta(path: str) -> VideoMeta:
    raise NotImplementedError("ITS-19")


def read_frames(path: str, stride: int = 1) -> Iterator[tuple[int, np.ndarray]]:
    """Sinh (frame_index, frame BGR). stride=2 nghĩa là lấy 1 frame bỏ 1 frame."""
    raise NotImplementedError("ITS-19")
