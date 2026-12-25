"""ITS-37: kiểm tra nhật ký huấn luyện trích từ yolo11n_vn_best.pt khớp mốc epoch tốt nhất."""

import pandas as pd
import pytest

from its.paths import DATA_DIR, ROOT


def test_train_results_csv_matches_best_checkpoint():
    path = DATA_DIR / "metadata" / "train_results_yolo11n_vn.csv"
    df = pd.read_csv(path)
    required = [
        "epoch",
        "time",
        "train/box_loss",
        "train/cls_loss",
        "train/dfl_loss",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
        "val/box_loss",
        "val/cls_loss",
        "val/dfl_loss",
    ]
    assert set(required) <= set(df.columns)
    assert len(df) == 29
    assert df["epoch"].tolist() == list(range(1, 30))
    assert not df[required].isna().any().any()
    assert df["time"].is_monotonic_increasing

    best_idx = df["metrics/mAP50-95(B)"].idxmax()
    best = df.loc[best_idx]
    assert int(best["epoch"]) == 19
    assert float(best["metrics/mAP50(B)"]) == pytest.approx(0.72973, abs=1e-5)
    assert float(best["metrics/mAP50-95(B)"]) == pytest.approx(0.52129, abs=1e-5)
    assert float(best["metrics/precision(B)"]) == pytest.approx(0.74594, abs=1e-5)
    assert float(best["metrics/recall(B)"]) == pytest.approx(0.73457, abs=1e-5)


def test_its37_doc_exists():
    doc = (ROOT / "docs" / "ITS-37.md").read_text(encoding="utf-8")
    assert "train_results_yolo11n_vn.csv" in doc
    assert "0,52129" in doc
