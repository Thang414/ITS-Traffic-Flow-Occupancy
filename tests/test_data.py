"""ITS-11, ITS-13, ITS-15: script dữ liệu."""

from pathlib import Path

import cv2
import numpy as np

from its.data import prepare_dataset
from its.data.check_stability import MAX_SHIFT_PX, camera_motion
from its.data.cut_clips import drive_id, ffmpeg_cmd, to_seconds
from its.data.prepare_dataset import assign_splits, group_of, place, prepare, remap


def test_to_seconds():
    assert to_seconds("90") == 90
    assert to_seconds("01:30") == 90
    assert to_seconds("00:01:30.5") == 90.5


def test_ffmpeg_cmd_cut_and_normalize():
    cmd = ffmpeg_cmd(Path("in.mp4"), Path("out.mp4"), "00:01:00", 300, fps=30, width=1280)
    assert cmd[cmd.index("-ss") + 1] == "60.0" and cmd[cmd.index("-t") + 1] == "300"
    assert "fps=30,scale=1280:-2" in cmd and "-an" in cmd


def test_drive_id():
    fid = "1jmgGyXhNHLOW01jtXqDWFkBTVGUQukRl"
    assert drive_id(f"https://drive.google.com/file/d/{fid}/view") == fid
    assert drive_id(f"https://drive.google.com/uc?id={fid}") == fid
    assert drive_id("https://www.youtube.com/watch?v=abc") is None


def test_group_of():
    assert group_of("cam_03_00012.jpg") == "cam_03"
    assert group_of("src_1_frame_100_jpg.rf.3c74d5e1.jpg") == "src_1"
    assert group_of("Night-Time-Traffic-Camera-video_mp4-12_jpg.rf.eddc.jpg") == "Night-Time-Traffic-Camera-video"


def test_remap_day_night_to_4_classes():
    lines, bad = remap("0 .5 .5 .1 .1\n7 .5 .5 .1 .1\n5 .1 .1 .1 .1\n9 .5 .5 .1 .1\nrác\n")
    assert [line.split()[0] for line in lines] == ["0", "3", "1"]
    assert bad == 2


def test_assign_splits_keeps_groups_whole_and_near_70_15_15():
    groups = {f"cam_{i:02}": 100 + i * 10 for i in range(20)}
    night = {f"cam_{i:02}" for i in range(10, 20)}
    split = assign_splits(groups, night)
    assert set(split) == set(groups)
    total = sum(groups.values())
    share = {s: sum(n for g, n in groups.items() if split[g] == s) / total for s in ("train", "val", "test")}
    assert abs(share["train"] - 0.70) < 0.05 and abs(share["val"] - 0.15) < 0.05
    for part in (night, set(groups) - night):  # cả ngày và đêm đều có ở 3 tập
        assert {split[g] for g in part} == {"train", "val", "test"}


def test_prepare_end_to_end(tmp_path):
    src = tmp_path / "src" / "daytime"
    src.mkdir(parents=True)
    for cam in range(10):
        for k in range(3):
            stem = f"cam_{cam:02}_{k:05}"
            cv2.imwrite(str(src / f"{stem}.jpg"), np.zeros((8, 8, 3), np.uint8))
            (src / f"{stem}.txt").write_text("4 .5 .5 .2 .2\n3 .5 .5 .2 .2\n")
    r = prepare(tmp_path / "src", tmp_path / "out", tmp_path / "meta")
    assert sum(c["images"] for c in r["stats"].values()) == 30
    seen = {}
    for lbl in (tmp_path / "out" / "labels").rglob("*.txt"):
        assert {line.split()[0] for line in lbl.read_text().splitlines()} == {"0", "3"}
        seen.setdefault(group_of(lbl.name), set()).add(lbl.parent.name)
    assert all(len(s) == 1 for s in seen.values())  # không camera nào nằm ở 2 tập
    yaml = (tmp_path / "out" / "data.yaml").read_text(encoding="utf-8")
    assert "nc: 4" in yaml and "path:" not in yaml
    assert (tmp_path / "meta" / "dataset_stats.csv").exists()


def _video(path: Path, shifts: list[int]) -> Path:
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 255, (360, 640), dtype=np.uint8), (5, 5), 0)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360), False)
    for dx in shifts:
        w.write(np.roll(base, dx, axis=1))
    w.release()
    return path


def test_place_khac_o_van_co_file(tmp_path, monkeypatch):
    # Kaggle: input và working khác ổ nên hard link lỗi -> phải ra symlink (hoặc copy trên Windows)
    def no_link(src, dst):
        raise OSError("cross-device link")

    monkeypatch.setattr(prepare_dataset.os, "link", no_link)
    src, dst = tmp_path / "a.jpg", tmp_path / "out" / "a.jpg"
    src.write_bytes(b"img")
    dst.parent.mkdir()
    place(src, dst)
    place(src, dst)  # chạy lại ghi đè được
    assert dst.read_bytes() == b"img"


def test_camera_motion_static_vs_moving(tmp_path):
    shift, rot = camera_motion(_video(tmp_path / "static.avi", [0] * 10), samples=5)
    assert shift <= MAX_SHIFT_PX and rot < 1
    shift, _ = camera_motion(_video(tmp_path / "moving.avi", [0] * 5 + [60] * 5), samples=5)
    assert shift > MAX_SHIFT_PX
