"""ITS-33 (lưu lượng/PCU), ITS-34 (tổng hợp), ITS-35 (phân loại trạng thái) | Leader
Gộp events.csv + occupancy thành summary.csv theo cửa sổ window_s (cột: its.schema.MinuteSummary).
Lệnh: python -m its.analytics.aggregate --config configs/clips/<clip>.json --run outputs/<clip>
      (đọc events.csv, loops.csv trong --run; ghi summary.csv, summary.json cùng chỗ)
"""

import argparse
import math
from bisect import bisect_right
from pathlib import Path

import pandas as pd

from its.classes import CLASSES
from its.config import Config, load_config
from its.inference.occupancy import time_occupancy
from its.schema import LEVELS, CountEvent, LoopState, MinuteSummary, columns


def flow_per_window(events: pd.DataFrame, window_s: int, pcu: dict[str, float]) -> pd.DataFrame:
    """events theo cột của CountEvent -> mỗi cửa sổ [k*window_s, (k+1)*window_s) một dòng, cột:
    window_start_s, motorcycle, car, bus, truck, flow_total, flow_pcu.

    Đếm mọi lần cắt vạch, cộng cả 2 hướng; flow_pcu = tổng (số xe lớp c x pcu[c]), hệ số lấy từ config.
    Chỉ trả cửa sổ có xe; cửa sổ trống (0 xe) do summarize (ITS-34) điền theo độ dài video.
    """
    cols = ["window_start_s", *CLASSES, "flow_total", "flow_pcu"]
    if window_s <= 0:
        raise ValueError("window_s phải > 0")
    if events.empty:
        return pd.DataFrame(columns=cols)
    unknown = set(events["cls"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"lớp không hợp lệ trong events: {sorted(unknown)}")
    window = (events["time_s"] // window_s * window_s).rename("window_start_s")
    out = pd.crosstab(window, events["cls"]).reindex(columns=list(CLASSES), fill_value=0).reset_index()
    out.columns.name = None
    out["flow_total"] = out[list(CLASSES)].sum(axis=1)
    out["flow_pcu"] = sum(out[c] * pcu[c] for c in CLASSES).round(2)
    return out[cols]


def classify_level(occupancy_pct: float, thresholds: list[float]) -> str:
    """Trả một giá trị trong its.schema.LEVELS theo Time Occupancy (%) và 3 ngưỡng tăng dần [t1, t2, t3] trong config:
    < t1 Thông thoáng, [t1, t2) Trung bình, [t2, t3) Đông đúc, >= t3 Ùn tắc. Đúng bằng ngưỡng thì xếp lên mức trên.

    Chỉ dùng occupancy, không dùng lưu lượng: lưu lượng thấp có thể là đường vắng HOẶC kẹt cứng (xe không qua vạch),
    nên một mình lưu lượng không phân biệt được hai trạng thái ngược nhau; occupancy thì tăng đều theo mức ùn tắc.
    """
    if len(thresholds) != len(LEVELS) - 1:
        raise ValueError(f"cần đúng {len(LEVELS) - 1} ngưỡng")
    if math.isnan(occupancy_pct) or not 0 <= occupancy_pct <= 100:
        raise ValueError(f"occupancy_pct phải trong [0, 100], nhận {occupancy_pct}")
    return LEVELS[bisect_right(thresholds, occupancy_pct)]


def summarize(events: pd.DataFrame, occupancy: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """events (cột CountEvent) + occupancy (kết quả time_occupancy) -> bảng cột MinuteSummary, mỗi cửa sổ 1 dòng.

    Trục thời gian lấy theo occupancy (vòng từ có trạng thái ở mọi frame nên phủ hết video): cửa sổ không có xe
    vẫn có dòng với lưu lượng 0. occupancy_pct = trung bình các vòng từ; level theo cfg.level_thresholds.
    """
    if occupancy.empty:
        raise ValueError("occupancy rỗng: cần ít nhất 1 vòng từ và 1 frame")
    occ = occupancy.groupby("window_start_s")["occupancy_pct"].mean().round(2)
    flow = flow_per_window(events, cfg.window_s, cfg.pcu).set_index("window_start_s")
    extra = sorted(set(flow.index) - set(occ.index))
    if extra:
        raise ValueError(f"có xe ở cửa sổ không có dữ liệu vòng từ: {extra}")
    out = flow.reindex(occ.index, fill_value=0).rename_axis("window_start_s").reset_index()
    out[list(CLASSES) + ["flow_total"]] = out[list(CLASSES) + ["flow_total"]].astype(int)
    out["flow_pcu"] = out["flow_pcu"].astype(float)
    out["occupancy_pct"] = occ.to_numpy()
    out["level"] = [classify_level(x, cfg.level_thresholds) for x in out["occupancy_pct"]]
    return out[columns(MinuteSummary)]


def run(config_path: Path, run_dir: Path) -> pd.DataFrame:
    """Đọc events.csv, loops.csv trong run_dir, ghi summary.csv và summary.json."""
    cfg = load_config(config_path)
    events = pd.read_csv(run_dir / "events.csv", usecols=columns(CountEvent))
    states = pd.read_csv(run_dir / "loops.csv", usecols=columns(LoopState))
    summary = summarize(events, time_occupancy(states, cfg.window_s), cfg)
    summary.to_csv(run_dir / "summary.csv", index=False, encoding="utf-8")
    summary.to_json(run_dir / "summary.json", orient="records", force_ascii=False, indent=2)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True, help="Thư mục outputs/<clip> có events.csv, loops.csv")
    a = ap.parse_args()
    print(run(a.config, a.run).to_string(index=False))


if __name__ == "__main__":
    main()
