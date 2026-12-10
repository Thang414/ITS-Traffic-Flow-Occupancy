"""ITS-14, ITS-15 | TV2
Gộp nhãn về 4 lớp its.classes.CLASSES, chia train/val/test 70/15/15 THEO CAMERA/VIDEO (không theo ảnh),
ghi data/vehicle_detection/ (images/, labels/, data.yaml) và thống kê vào data/metadata/.

Nguồn: Kaggle duongtran1909/vietnamese-vehicles-dataset (CC0), nhãn YOLO, ảnh và .txt nằm chung thư mục.
    kaggle datasets download -d duongtran1909/vietnamese-vehicles-dataset -p data/raw/kaggle/vietnamese_vehicles --unzip
    python -m its.data.prepare_dataset --src data/raw/kaggle/vietnamese_vehicles
"""

import argparse
import csv
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from its.classes import CLASSES
from its.paths import DATA_DIR, DATASET_DIR

# Bộ gốc có 8 id: 0-3 ban ngày, 4-7 ban đêm, cùng thứ tự motorbike, car, bus (xe khách), truck
# -> trùng thứ tự CLASSES nên id mới = id cũ % 4 (đã kiểm bằng mắt trên ảnh mẫu).
SRC_CLASSES = 8
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def group_of(name: str) -> str:
    """Khóa camera/video của 1 ảnh. Ảnh cùng khóa luôn vào cùng 1 tập để không rò rỉ.
    cam_03_00012.jpg -> cam_03; src_1_frame_100_jpg.rf.<hash>.jpg -> src_1;
    Night-Time-Traffic-Camera-video_mp4-12_jpg.rf.<hash>.jpg -> Night-Time-Traffic-Camera-video
    """
    m = re.match(r"(cam_\d+)", name) or re.match(r"(.+?)(?:_mp4-\d+|_frame_\d+)", name)
    return m.group(1) if m else Path(name).stem


def remap(text: str) -> tuple[list[str], int]:
    """Đổi id lớp trong 1 file nhãn YOLO. Trả về (các dòng mới, số dòng lỗi bị bỏ)."""
    out, bad = [], 0
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5 or not parts[0].isdigit() or int(parts[0]) >= SRC_CLASSES:
            bad += 1
            continue
        out.append(" ".join([str(int(parts[0]) % len(CLASSES)), *parts[1:]]))
    return out, bad


def assign_splits(groups: dict[str, int], night: set[str], seed: int = 0) -> dict[str, str]:
    """Chia nhóm vào train/val/test sao cho số ảnh gần 70/15/15; chia riêng nhóm ngày và đêm
    để tập nào cũng có cả hai. Nhóm lớn xếp trước, mỗi nhóm vào tập đang thiếu nhiều nhất."""
    rng = random.Random(seed)
    result = {}
    for part in (sorted(g for g in groups if g not in night), sorted(g for g in groups if g in night)):
        rng.shuffle(part)
        part.sort(key=lambda g: -groups[g])
        total = sum(groups[g] for g in part)
        filled = dict.fromkeys(SPLITS, 0)
        for g in part:
            s = max(SPLITS, key=lambda k: SPLITS[k] * total - filled[k])
            result[g] = s
            filled[s] += groups[g]
    return result


def place(src: Path, dst: Path) -> None:
    """Hard link nếu cùng ổ, khác ổ thì symlink (Kaggle: input chỉ đọc và chép rất chậm), cuối cùng mới copy."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        try:
            os.symlink(src.resolve(), dst)
        except OSError:  # Windows không có quyền tạo symlink
            shutil.copy2(src, dst)


def prepare(src_root: Path, out: Path = DATASET_DIR, meta_dir: Path = DATA_DIR / "metadata", seed: int = 0) -> dict:
    print(f"Quét ảnh có nhãn trong {src_root}...", flush=True)
    images = sorted(p for p in src_root.rglob("*") if p.suffix.lower() in IMG_EXTS and p.with_suffix(".txt").exists())
    if not images:
        raise SystemExit(f"Không thấy ảnh có nhãn .txt trong {src_root}")
    sizes, night = Counter(), set()
    for p in images:
        g = group_of(p.name)
        sizes[g] += 1
        if "night" in str(p.relative_to(src_root)).lower():
            night.add(g)
    split_of = assign_splits(sizes, night, seed)

    for s in SPLITS:
        for kind in ("images", "labels"):
            d = out / kind / s
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
    stats = {s: Counter() for s in SPLITS}
    bad = 0
    print(f"Đang xếp {len(images)} ảnh vào train/val/test...", flush=True)
    for i, p in enumerate(images, 1):
        if i % 5000 == 0 or i == len(images):
            print(f"  {i}/{len(images)} ảnh", flush=True)
        s = split_of[group_of(p.name)]
        lines, b = remap(p.with_suffix(".txt").read_text(errors="ignore"))
        bad += b
        place(p, out / "images" / s / p.name)
        (out / "labels" / s / f"{p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        stats[s]["images"] += 1
        stats[s].update(CLASSES[int(line.split()[0])] for line in lines)

    # Không ghi khóa `path`: Ultralytics sẽ lấy thư mục chứa data.yaml, chạy được cả máy local lẫn Drive/Colab
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"# Sinh bởi python -m its.data.prepare_dataset\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(CLASSES)}\nnames:\n{names}\n", encoding="utf-8")

    meta_dir.mkdir(parents=True, exist_ok=True)
    with open(meta_dir / "dataset_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "images", *CLASSES])
        for s in SPLITS:
            w.writerow([s, stats[s]["images"], *(stats[s][c] for c in CLASSES)])
    by_split = defaultdict(list)
    for g, s in split_of.items():
        by_split[s].append(g)
    with open(meta_dir / "dataset_split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "split", "images", "time"])
        for s in SPLITS:
            for g in sorted(by_split[s]):
                w.writerow([g, s, sizes[g], "night" if g in night else "day"])
    return {"stats": stats, "split_of": split_of, "bad_lines": bad}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="Thư mục dataset gốc (ảnh + .txt YOLO)")
    ap.add_argument("--out", type=Path, default=DATASET_DIR)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    r = prepare(a.src, a.out, seed=a.seed)
    for s, c in r["stats"].items():
        print(f"{s:5} {c['images']:6} ảnh | " + ", ".join(f"{k}={c[k]}" for k in CLASSES))
    print(f"Dòng nhãn lỗi bị bỏ: {r['bad_lines']} | data.yaml: {a.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
