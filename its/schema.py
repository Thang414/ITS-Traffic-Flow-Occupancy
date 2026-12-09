"""ITS-18: hợp đồng dữ liệu đầu ra. Mọi module ghi/đọc CSV đều dùng các cột ở đây."""

from dataclasses import dataclass, fields

from its.classes import CLASSES  # noqa: F401  (tái xuất cho tiện import)

DIRECTIONS = ("in", "out")
LEVELS = ("Thông thoáng", "Trung bình", "Đông đúc", "Ùn tắc")


@dataclass(frozen=True)
class CountEvent:
    """Một lần xe cắt qua vạch đếm. File: outputs/<clip>/events.csv"""

    frame: int
    time_s: float  # giây tính từ đầu video = frame / fps
    track_id: int
    cls: str  # một trong CLASSES
    line_id: str
    direction: str  # một trong DIRECTIONS


@dataclass(frozen=True)
class LoopState:
    """Trạng thái vòng từ ảo ở một frame (1 = có xe chiếm). File: outputs/<clip>/loops.csv"""

    frame: int
    time_s: float
    loop_id: str
    occupied: int  # 0 hoặc 1


@dataclass(frozen=True)
class MinuteSummary:
    """Một dòng tổng hợp cho mỗi cửa sổ thời gian. File: outputs/<clip>/summary.csv"""

    window_start_s: float
    motorcycle: int
    car: int
    bus: int
    truck: int
    flow_total: int  # xe / cửa sổ, cộng cả 2 hướng
    flow_pcu: float  # quy đổi xe con
    occupancy_pct: float  # Time Occupancy trung bình các vòng từ, 0–100
    level: str  # một trong LEVELS


def columns(row_type) -> list[str]:
    """Tên cột CSV theo đúng thứ tự khai báo, ví dụ columns(CountEvent)."""
    return [f.name for f in fields(row_type)]
