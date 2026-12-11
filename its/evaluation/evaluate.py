"""ITS-50 | Leader
So kết quả với Ground Truth đếm tay (data/evaluation/<clip>/): Accuracy, MAE, MAPE theo lớp, theo phút.
Lệnh: python -m its.evaluation.evaluate --pred outputs/<clip> --gt data/evaluation/<clip>

Chỉ chấm những (phút, vạch, hướng) có trong Ground Truth, nên đếm tay một phần clip (vd. 2 phút) vẫn chấm được.
- Accuracy (%) = 100 x (1 - |tổng máy - tổng tay| / tổng tay), tối thiểu 0: độ đúng của tổng số xe.
- MAE = trung bình |máy - tay| trên các dòng (phút x hướng), đơn vị xe.
- MAPE (%) = trung bình |máy - tay| / tay trên các dòng có tay > 0.
Occupancy (nếu có occupancy_ground_truth.csv): MAE theo điểm phần trăm.
"""

import argparse
from pathlib import Path

import pandas as pd

from its.classes import CLASSES
from its.inference.occupancy import time_occupancy
from its.schema import DIRECTIONS

KEYS = ["window_start_s", "line_id", "direction"]
CLS = list(CLASSES)


def _read_gt_counts(path: Path, window_s: int) -> pd.DataFrame:
    gt = pd.read_csv(path)
    missing = {*KEYS, *CLS} - set(gt.columns)
    if missing:
        raise ValueError(f"{path}: thiếu cột {sorted(missing)}")
    if not gt["direction"].isin(DIRECTIONS).all():
        raise ValueError(f"{path}: direction chỉ được là {DIRECTIONS}")
    if (gt[CLS] < 0).any().any() or gt[CLS].isna().any().any():
        raise ValueError(f"{path}: số xe phải là số >= 0, không để trống")
    if (gt["window_start_s"] % window_s != 0).any():
        raise ValueError(f"{path}: window_start_s phải là bội của {window_s}")
    # shortcut: nhiều người đếm cùng 1 phút (kiểm tra chéo) thì lấy trung bình, chưa báo độ lệch giữa người đếm
    return gt.groupby(KEYS, as_index=False)[CLS].mean()


def pred_counts(events: pd.DataFrame, window_s: int) -> pd.DataFrame:
    """events.csv (cột CountEvent) -> số xe theo (cửa sổ, vạch, hướng) x lớp."""
    if events.empty:
        return pd.DataFrame(columns=[*KEYS, *CLS])
    e = events.assign(window_start_s=(events["time_s"] // window_s) * window_s)
    out = e.pivot_table(index=KEYS, columns="cls", values="track_id", aggfunc="count", fill_value=0)
    return out.reindex(columns=CLS, fill_value=0).reset_index()


def count_metrics(gt: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Bảng chỉ số, mỗi dòng một lớp + 'total': gt, pred, accuracy_pct, mae, mape_pct."""
    pred = pred.astype({"window_start_s": float})
    m = gt.astype({"window_start_s": float}).merge(pred, on=KEYS, how="left", suffixes=("_gt", "_pred")).fillna(0)
    rows = []
    for c in [*CLS, "total"]:
        if c == "total":
            g, p = m[[f"{k}_gt" for k in CLS]].sum(axis=1), m[[f"{k}_pred" for k in CLS]].sum(axis=1)
        else:
            g, p = m[f"{c}_gt"], m[f"{c}_pred"]
        err = (p - g).abs()
        acc = max(0.0, 100 * (1 - abs(p.sum() - g.sum()) / g.sum())) if g.sum() else float("nan")
        mape = 100 * (err[g > 0] / g[g > 0]).mean() if (g > 0).any() else float("nan")
        rows.append({"class": c, "gt": g.sum(), "pred": p.sum(), "accuracy_pct": acc, "mae": err.mean(),
                     "mape_pct": mape})
    return pd.DataFrame(rows).round(2)


def occupancy_metrics(gt: pd.DataFrame, loops: pd.DataFrame, window_s: int) -> pd.DataFrame:
    """MAE occupancy (điểm %) theo vòng và 'all', chỉ trên (cửa sổ, vòng) có trong Ground Truth."""
    pred = time_occupancy(loops, window_s).astype({"window_start_s": float})
    g = gt.groupby(["window_start_s", "loop_id"], as_index=False)["occupancy_pct"].mean()
    m = g.astype({"window_start_s": float}).merge(pred, on=["window_start_s", "loop_id"], suffixes=("_gt", "_pred"))
    m["abs_err"] = (m["occupancy_pct_pred"] - m["occupancy_pct_gt"]).abs()
    out = m.groupby("loop_id", as_index=False)["abs_err"].mean().rename(columns={"abs_err": "mae_pct_point"})
    out.loc[len(out)] = ["all", m["abs_err"].mean()]
    return out.round(2)


def evaluate(pred_dir: str, gt_dir: str, window_s: int = 60) -> dict:
    """Trả {"counts": DataFrame, "occupancy": DataFrame hoặc None}."""
    pred_dir, gt_dir = Path(pred_dir), Path(gt_dir)
    gt = _read_gt_counts(gt_dir / "counts_ground_truth.csv", window_s)
    counts = count_metrics(gt, pred_counts(pd.read_csv(pred_dir / "events.csv"), window_s))
    occ = None
    if (gt_dir / "occupancy_ground_truth.csv").exists():
        occ = occupancy_metrics(pd.read_csv(gt_dir / "occupancy_ground_truth.csv"),
                                pd.read_csv(pred_dir / "loops.csv"), window_s)
    return {"counts": counts, "occupancy": occ}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--pred", required=True, help="outputs/<clip> (có events.csv, loops.csv)")
    ap.add_argument("--gt", required=True, help="data/evaluation/<clip> (có counts_ground_truth.csv)")
    ap.add_argument("--window", type=int, default=60)
    a = ap.parse_args()
    res = evaluate(a.pred, a.gt, a.window)
    print(res["counts"].to_string(index=False))
    res["counts"].to_csv(Path(a.pred) / "evaluation_counts.csv", index=False)
    if res["occupancy"] is not None:
        print("\nOccupancy (MAE, điểm %):")
        print(res["occupancy"].to_string(index=False))
        res["occupancy"].to_csv(Path(a.pred) / "evaluation_occupancy.csv", index=False)


if __name__ == "__main__":
    main()
