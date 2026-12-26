"""ITS-26 + ITS-27: test LineCounter bằng quỹ đạo giả (không cần YOLO, không cần video).

Vạch nằm ngang y = 100, kẻ trái -> phải từ x = 0 đến x = 200. Neo đếm là điểm giữa đáy bbox.
Quy ước (data/README.md): xe đi xuống, lại gần camera = "out"; đi lên = "in".
ITS-27 thêm: mỗi track_id được đếm tối đa 1 lần mỗi hướng trên mỗi vạch, kể cả khi đáy bbox rung qua lại
quanh vạch hay track mất vài frame rồi hiện lại cùng id.

"""

import numpy as np
import pytest
import supervision as sv

from its.classes import CLASSES
from its.config import Line
from its.inference.counting import LineCounter

LINE = Line("L1", (0.0, 100.0), (200.0, 100.0))
FPS = 30



def det(*objs):
    """objs: (track_id, cls, x_giữa, y_đáy). Bbox rộng 20, cao 30, đáy tại y_đáy."""
    if not objs:
        return sv.Detections.empty()
    xyxy = np.array([[x - 10, y - 30, x + 10, y] for _, _, x, y in objs], float)
    cid = np.array([CLASSES.index(c) for _, c, _, _ in objs])
    return sv.Detections(xyxy=xyxy, class_id=cid, tracker_id=np.array([t for t, _, _, _ in objs]),
                         data={"class_name": np.array([c for _, c, _, _ in objs])})


def run(frames, line=LINE):
    """frames: list các sv.Detections theo thứ tự frame. Trả mọi sự kiện đếm được."""
    counter = LineCounter(line)
    events = []
    for i, d in enumerate(frames):
        events += counter.update(d, i, i / FPS)
    return events


def path(tid, cls, x, ys):
    return [det((tid, cls, x, y)) for y in ys]


DOWN = list(range(60, 141, 5))  # 60 -> 140, cắt y = 100 một lần, đi xuống
UP = DOWN[::-1]


# ---- ITS-26: đếm đúng hướng, đúng lớp, đúng vạch ----

def test_di_xuong_la_out():
    ev = run(path(1, "motorcycle", 100, DOWN))
    assert [(e.track_id, e.cls, e.line_id, e.direction) for e in ev] == [(1, "motorcycle", "L1", "out")]


def test_di_len_la_in():
    ev = run(path(2, "car", 100, UP))
    assert [(e.cls, e.direction) for e in ev] == [("car", "in")]


def test_khong_cat_vach_thi_khong_dem():
    assert run(path(3, "bus", 100, range(20, 95, 5))) == []


def test_ngoai_hai_dau_vach_thi_khong_dem():
    assert run(path(4, "truck", 260, DOWN)) == []


def test_frame_va_time_cua_su_kien():
    (e,) = run(path(5, "motorcycle", 100, DOWN))
    cross = next(i for i, y in enumerate(DOWN) if y >= 100)  # frame đầu tiên đáy bbox chạm hoặc qua vạch
    # chống rung cần đợi xe ở hẳn bên kia vài frame, nên sự kiện được phép trễ tối đa 3 frame (0,1 s)
    assert cross <= e.frame <= cross + 3
    assert e.time_s == pytest.approx(e.frame / FPS)


def test_khung_trong_va_track_chua_xac_nhan():
    unconfirmed = sv.Detections(xyxy=np.array([[90, 30, 110, 60]], float), class_id=np.array([0]),
                                tracker_id=np.array([-1]))
    assert run([sv.Detections.empty(), unconfirmed, sv.Detections.empty()]) == []


# ---- ITS-27: 2 chiều và chống đếm trùng ----

def test_hai_xe_nguoc_chieu_cung_luc():
    frames = [det((10, "motorcycle", 50, d), (11, "car", 150, u)) for d, u in zip(DOWN, UP, strict=True)]
    ev = run(frames)
    assert sorted((e.track_id, e.direction) for e in ev) == [(10, "out"), (11, "in")]


def test_rung_quanh_vach_chi_dem_1_lan():
    # đáy bbox nhảy qua lại quanh y = 100 (xe dừng đèn đỏ ngay trên vạch, bbox rung) rồi mới đi tiếp
    ys = [60, 80, 95, 102, 98, 103, 97, 104, 99, 105, 120, 140]
    ev = run(path(20, "motorcycle", 100, ys))
    assert [e.direction for e in ev] == ["out"]


def test_quay_dau_moi_huong_mot_lan():
    # Đi xuống, quay lại rồi đi xuống lần nữa.
    ev = run(path(21, "motorcycle", 100, DOWN + UP + DOWN))
    assert [e.direction for e in ev] == ["out", "in"]


def test_mat_track_vai_frame_roi_hien_lai_cung_id():
    gap = [sv.Detections.empty()] * 3
    frames = path(30, "car", 100, [60, 70, 80, 90]) + gap + path(30, "car", 100, [110, 120, 130])
    ev = run(frames)
    assert [(e.track_id, e.direction) for e in ev] == [(30, "out")]


def test_hai_vach_dem_rieng():
    l2 = Line("L2", (0.0, 120.0), (200.0, 120.0))
    frames = path(40, "truck", 100, DOWN)
    assert [e.line_id for e in run(frames, LINE)] == ["L1"]
    assert [e.line_id for e in run(frames, l2)] == ["L2"]


def test_touch_and_return():
    assert not run(path(7, "car", 80, [90, 100, 101, 99, 80]))


def test_jump_across_extension():
    frames = [det((7, "car", 190, 80)), det((7, "car", 240, 110))]
    assert not run(frames)


def test_unconfirmed_track_crossing():
    assert not run(path(-1, "car", 80, DOWN))


def test_switch_during_crossing():
    frames = path(1, "car", 60, [85, 90, 95]) + [det()] + path(2, "car", 60, [105, 110])
    assert [(e.track_id, e.direction) for e in run(frames)] == [(2, "out")]


def test_switch_in_dead_band():
    frames = path(1, "car", 60, [90, 95]) + path(2, "car", 60, [100, 105])
    assert [e.direction for e in run(frames)] == ["out"]


def test_switch_after_crossing_preserves_history():
    frames = path(1, "car", 60, [90, 95, 105]) + path(2, "car", 60, [115, 90, 110])
    assert [e.direction for e in run(frames)] == ["out", "in"]


def test_close_parallel_vehicles_stay_separate():
    frames = [det((1, "car", 60, y), (2, "car", 62, y)) for y in DOWN]
    assert {e.track_id for e in run(frames)} == {1, 2}


def test_ambiguous_switch_never_picks_by_order():
    before = [det((1, "car", 60, y), (2, "car", 62, y)) for y in (85, 95)]
    assert not run(before + [det((3, "car", 61, 105))])
    after = det((2, "car", 60, 105), (3, "car", 62, 105))
    assert not run(path(1, "car", 61, [85, 95]) + [after])


@pytest.mark.parametrize("cls,x", [("bus", 60), ("car", 90)])
def test_no_switch_wrong_class_or_position(cls, x):
    assert not run(path(1, "car", 60, [85, 95]) + [det((2, cls, x, 105))])


def test_no_switch_after_long_gap():
    assert not run(path(1, "car", 60, [93, 95]) + [det()] * 6 + [det((2, "car", 60, 109))])


def test_return_jitter_not_a_turn():
    assert [e.direction for e in run(path(1, "car", 60, [80, 110, 97, 105, 96, 115]))] == ["out"]


def test_repeat_after_tracking_gap():
    frames = path(1, "car", 60, [80, 110]) + [det()] * 40 + path(1, "car", 60, [80, 115])
    assert len(run(frames)) == 1


def test_occluded_lower_box_does_not_create_two_crossings():
    frames = path(1, "motorcycle", 60, [120, 121, 91, 119, 126])
    for d in frames:
        d.xyxy[0, 1] = 20
    assert not run(frames)


def test_crossing_confirmed_after_occlusion():
    frames = path(1, "motorcycle", 60, [120, 121, 91, 80])
    for d in frames[:3]:
        d.xyxy[0, 1] = 20
    frames[3].xyxy[0, 1] = 0
    assert [(e.direction, e.frame) for e in run(frames)] == [("in", 3)]


def test_stationary_id_jumps_at_cut():
    assert not run(path(15, "car", 80, [95, 95, 95, 130, 135]))


def test_large_vehicle_box_fluctuation_is_not_a_turn():
    frames = path(88, "truck", 60, [160, 110, 95, 65, 135, 90, 60])
    for d in frames:
        d.xyxy[0, 1] = -160
    assert [e.direction for e in run(frames)] == ["in"]
