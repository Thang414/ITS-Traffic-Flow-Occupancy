"""ITS-17: đọc và kiểm tra file config JSON của một clip (ROI, vạch đếm, vòng từ ảo, model)."""

import json
from dataclasses import dataclass, field
from pathlib import Path

from its.classes import CLASSES

Point = tuple[float, float]


@dataclass(frozen=True)
class Line:
    id: str
    start: Point
    end: Point


@dataclass(frozen=True)
class Loop:
    id: str
    polygon: list[Point]


@dataclass(frozen=True)
class ModelCfg:
    weights: str = "yolo11n.pt"
    conf: float = 0.3
    iou: float = 0.5
    imgsz: int = 640


@dataclass(frozen=True)
class Config:
    video: str
    roi: list[Point]
    lines: list[Line]
    loops: list[Loop]
    model: ModelCfg = field(default_factory=ModelCfg)
    window_s: int = 60
    pcu: dict[str, float] = field(default_factory=dict)
    # Ngưỡng occupancy (%) chuyển mức: [Trung bình, Đông đúc, Ùn tắc]
    level_thresholds: list[float] = field(default_factory=lambda: [15.0, 30.0, 50.0])


class ConfigError(ValueError):
    pass


def _points(raw, where: str, min_len: int) -> list[Point]:
    if not isinstance(raw, list) or len(raw) < min_len:
        raise ConfigError(f"{where}: cần ít nhất {min_len} điểm [x, y]")
    pts = []
    for p in raw:
        if not (isinstance(p, list) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p)):
            raise ConfigError(f"{where}: điểm không hợp lệ {p!r}, cần [x, y]")
        pts.append((float(p[0]), float(p[1])))
    return pts


def _unique(ids: list[str], where: str) -> None:
    if len(ids) != len(set(ids)):
        raise ConfigError(f"{where}: id bị trùng {ids}")


def parse_config(d: dict) -> Config:
    for key in ("video", "roi", "lines", "loops"):
        if key not in d:
            raise ConfigError(f"thiếu trường bắt buộc '{key}'")
    lines = []
    for i, ln in enumerate(d["lines"]):
        a, b = _points([ln.get("start"), ln.get("end")], f"lines[{i}]", 2)
        if a == b:
            raise ConfigError(f"lines[{i}]: start và end trùng nhau")
        lines.append(Line(str(ln["id"]), a, b))
    loops = [
        Loop(str(lp["id"]), _points(lp.get("polygon"), f"loops[{i}].polygon", 3))
        for i, lp in enumerate(d["loops"])
    ]
    if not lines:
        raise ConfigError("cần ít nhất 1 vạch đếm trong 'lines'")
    _unique([x.id for x in lines], "lines")
    _unique([x.id for x in loops], "loops")

    model = ModelCfg(**d.get("model", {}))
    if not 0 < model.conf < 1 or not 0 < model.iou < 1:
        raise ConfigError("model.conf và model.iou phải nằm trong (0, 1)")
    pcu = {c: 1.0 for c in CLASSES} | {k: float(v) for k, v in d.get("pcu", {}).items()}
    if set(pcu) - set(CLASSES):
        raise ConfigError(f"pcu chỉ nhận các lớp {CLASSES}")
    th = [float(x) for x in d.get("level_thresholds", [15, 30, 50])]
    if len(th) != 3 or th != sorted(th):
        raise ConfigError("level_thresholds cần đúng 3 số tăng dần")
    window_s = int(d.get("window_s", 60))
    if window_s <= 0:
        raise ConfigError("window_s phải > 0")

    return Config(
        video=str(d["video"]),
        roi=_points(d["roi"], "roi", 3),
        lines=lines,
        loops=loops,
        model=model,
        window_s=window_s,
        pcu=pcu,
        level_thresholds=th,
    )


def load_config(path: str | Path) -> Config:
    with open(path, encoding="utf-8") as f:
        return parse_config(json.load(f))
