"""ITS-37, ITS-38 | Leader, TV2
Chấm model nhận diện trên tập test theo từng lớp, và chấm được cả YOLO pretrained COCO (baseline) trên cùng tập.
Model COCO có 80 lớp với id khác dự án, nên tạo một "bản nhìn COCO" của tập test: ảnh giữ nguyên (symlink),
nhãn đổi id sang COCO. Hai model khi đó chấm trên đúng cùng ảnh và hộp nhãn.
Dùng trong notebooks/train_yolo.ipynb.
"""

import shutil
from pathlib import Path

import pandas as pd

from its.classes import CLASSES, COCO_TO_ITS
from its.data.prepare_dataset import place

ITS_TO_COCO = {name: coco_id for coco_id, name in COCO_TO_ITS.items()}
METRIC_COLS = ["mAP50", "mAP50-95", "precision", "recall"]


def labels_to_coco(text: str) -> str:
    """Đổi nội dung 1 file nhãn YOLO từ id dự án (thứ tự CLASSES) sang id COCO."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        cls = int(parts[0])
        if not 0 <= cls < len(CLASSES):
            raise ValueError(f"id lớp {cls} ngoài 0..{len(CLASSES) - 1}: {line!r}")
        out.append(" ".join([str(ITS_TO_COCO[CLASSES[cls]]), *parts[1:]]))
    return "\n".join(out) + ("\n" if out else "")


def coco_view(dataset_dir: Path, out_dir: Path, coco_names: dict[int, str], split: str = "test") -> Path:
    """Tạo bản nhìn COCO của 1 tập trong out_dir, trả đường dẫn data.yaml để model.val(data=...)."""
    src_img, src_lbl = dataset_dir / "images" / split, dataset_dir / "labels" / split
    img, lbl = out_dir / "images" / split, out_dir / "labels" / split
    if img.is_symlink():  # bản cũ link cả thư mục
        img.unlink()
    shutil.rmtree(img, ignore_errors=True)
    shutil.rmtree(lbl, ignore_errors=True)
    img.mkdir(parents=True)
    lbl.mkdir(parents=True)
    # Link từng ảnh, không link cả thư mục: ultralytics resolve() thư mục ảnh rồi tìm nhãn cạnh đó,
    # link thư mục sẽ khiến nó đọc nhãn ITS gốc thay vì nhãn COCO ở đây
    for f in src_img.iterdir():
        place(f, img / f.name)
    for f in src_lbl.glob("*.txt"):
        (lbl / f.name).write_text(labels_to_coco(f.read_text()))
    names = "\n".join(f"  {i}: {n}" for i, n in sorted(coco_names.items()))
    yaml = out_dir / "data.yaml"
    root = out_dir.resolve().as_posix()
    # ultralytics bắt buộc có train và val dù chỉ chấm 1 tập
    sub = f"images/{split}"
    yaml.write_text(f"path: {root}\ntrain: {sub}\nval: {sub}\ntest: {sub}\nnames:\n{names}\n")
    return yaml


def per_class(box, names: dict[int, str]) -> pd.DataFrame:
    """Bảng chỉ số theo 4 lớp dự án từ metrics.box của ultralytics. Lớp không có trong tập test bị bỏ."""
    rows = {}
    for k, cid in enumerate(box.ap_class_index):
        name = names[int(cid)]
        if name in CLASSES:
            rows[name] = [box.ap50[k], box.ap[k], box.p[k], box.r[k]]
    df = pd.DataFrame.from_dict(rows, orient="index", columns=METRIC_COLS)
    df = df.reindex([c for c in CLASSES if c in rows])
    if len(df):
        df.loc["all"] = df.mean()
    return df.round(3)


def compare(fine_tuned: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Ghép 2 bảng per_class, thêm cột chênh lệch (fine-tuned - baseline)."""
    out = fine_tuned.add_suffix("_ft").join(baseline.add_suffix("_base"), how="outer")
    out = out.reindex([c for c in (*CLASSES, "all") if c in out.index])  # join outer xếp theo ABC
    for c in METRIC_COLS:
        out[f"{c}_delta"] = out[f"{c}_ft"] - out[f"{c}_base"]
    return out.round(3)
