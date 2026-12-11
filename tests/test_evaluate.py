"""ITS-50: so số đếm với Ground Truth."""

import pandas as pd
import pytest

from its.evaluation.evaluate import evaluate

GT = """window_start_s,line_id,direction,motorcycle,car,bus,truck,counter
0,L1,in,10,2,0,0,TV1
0,L1,out,5,0,0,0,TV1
60,L1,in,4,1,0,0,TV1
60,L1,in,6,1,0,0,TV2
"""


def _events(rows):
    return pd.DataFrame(rows, columns=["frame", "time_s", "track_id", "cls", "line_id", "direction"])


def test_cham_dung_phut_co_trong_gt(tmp_path):
    pred, gt = tmp_path / "pred", tmp_path / "gt"
    pred.mkdir()
    gt.mkdir()
    (gt / "counts_ground_truth.csv").write_text(GT)
    rows = [(i, 1.0 + i, i, "motorcycle", "L1", "in") for i in range(8)]  # phút 0, in: 8 xe máy (tay 10)
    rows += [(100, 30.0, 100, "car", "L1", "in")]  # phút 0, in: 1 ô tô (tay 2)
    rows += [(200 + i, 61.0, 200 + i, "motorcycle", "L1", "in") for i in range(5)]  # phút 1, in: 5 (tay 4 và 6 -> 5)
    rows += [(300, 150.0, 300, "car", "L1", "in")]  # phút 2 không có trong GT: bỏ qua
    _events(rows).to_csv(pred / "events.csv", index=False)

    res = evaluate(str(pred), str(gt)).get("counts").set_index("class")
    m = res.loc["motorcycle"]
    assert (m["gt"], m["pred"]) == (20, 13)  # 10 + 5 + 5; 8 + 0 + 5 (phút 0 out máy đếm 0)
    assert m.accuracy_pct == pytest.approx(65.0)
    assert m.mae == pytest.approx((2 + 5 + 0) / 3, abs=0.01)
    assert m.mape_pct == pytest.approx(100 * (0.2 + 1.0 + 0) / 3, abs=0.01)
    assert res.loc["car", "pred"] == 1  # xe phút 2 không tính
    assert res.loc["total", "gt"] == 23
    assert res.loc["bus", "gt"] == 0 and pd.isna(res.loc["bus", "accuracy_pct"])
    assert evaluate(str(pred), str(gt))["occupancy"] is None


def test_occupancy_mae(tmp_path):
    pred, gt = tmp_path / "pred", tmp_path / "gt"
    pred.mkdir()
    gt.mkdir()
    (gt / "counts_ground_truth.csv").write_text(GT)
    _events([]).to_csv(pred / "events.csv", index=False)
    # lan1 bị chiếm nửa phút đầu -> 50%
    loops = pd.DataFrame({"frame": range(60), "time_s": [float(i) for i in range(60)], "loop_id": "lan1",
                          "occupied": [1] * 30 + [0] * 30})
    loops.to_csv(pred / "loops.csv", index=False)
    (gt / "occupancy_ground_truth.csv").write_text("window_start_s,loop_id,occupancy_pct,counter\n0,lan1,40,TV1\n")
    occ = evaluate(str(pred), str(gt))["occupancy"].set_index("loop_id")
    assert occ.loc["lan1", "mae_pct_point"] == pytest.approx(10.0)
    assert occ.loc["all", "mae_pct_point"] == pytest.approx(10.0)


@pytest.mark.parametrize("bad", ["0,L1,len,1,0,0,0,TV1", "0,L1,in,-1,0,0,0,TV1", "30,L1,in,1,0,0,0,TV1"])
def test_gt_nhap_sai_bao_loi(tmp_path, bad):
    (tmp_path / "events.csv").write_text("frame,time_s,track_id,cls,line_id,direction\n")
    (tmp_path / "counts_ground_truth.csv").write_text(GT.splitlines()[0] + "\n" + bad + "\n")
    with pytest.raises(ValueError):
        evaluate(str(tmp_path), str(tmp_path))
