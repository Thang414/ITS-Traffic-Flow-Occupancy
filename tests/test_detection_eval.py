from types import SimpleNamespace

import pandas as pd
import pytest

from its.classes import CLASSES
from its.evaluation.detection import coco_view, compare, labels_to_coco, per_class
from its.paths import DATA_DIR


def test_labels_to_coco_doi_id_giu_toa_do():
    text = "0 0.5 0.5 0.1 0.2\n1 0.1 0.1 0.2 0.2\n2 0.3 0.3 0.1 0.1\n3 0.9 0.9 0.1 0.1\n"
    assert labels_to_coco(text) == "3 0.5 0.5 0.1 0.2\n2 0.1 0.1 0.2 0.2\n5 0.3 0.3 0.1 0.1\n7 0.9 0.9 0.1 0.1\n"


def test_labels_to_coco_file_rong_va_id_sai():
    assert labels_to_coco("") == ""
    with pytest.raises(ValueError):
        labels_to_coco("4 0.5 0.5 0.1 0.1")


def test_coco_view_tao_nhan_va_yaml(tmp_path):
    ds = tmp_path / "ds"
    (ds / "images" / "test").mkdir(parents=True)
    (ds / "labels" / "test").mkdir(parents=True)
    (ds / "images" / "test" / "a.jpg").write_bytes(b"x")
    (ds / "labels" / "test" / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    yaml = coco_view(ds, tmp_path / "view", {2: "car", 3: "motorcycle"})
    assert (tmp_path / "view" / "labels" / "test" / "a.txt").read_text() == "3 0.5 0.5 0.1 0.1\n"
    assert (tmp_path / "view" / "images" / "test" / "a.jpg").exists()
    assert "3: motorcycle" in yaml.read_text()
    assert "train: images/test" in yaml.read_text()  # ultralytics bắt buộc khoá train
    coco_view(ds, tmp_path / "view", {2: "car", 3: "motorcycle"})  # chạy lại không lỗi
    # ultralytics resolve() thư mục ảnh rồi tìm nhãn cạnh nó: phải vẫn là nhãn COCO trong view
    img_dir = (tmp_path / "view" / "images" / "test").resolve()
    assert img_dir.parent.parent == (tmp_path / "view").resolve()


def test_per_class_lay_dung_lop_theo_ten():
    # baseline COCO: id 2=car, 3=motorcycle; lớp không thuộc dự án (0=person) bị bỏ
    box = SimpleNamespace(ap_class_index=[0, 2, 3], ap50=[0.9, 0.6, 0.4], ap=[0.8, 0.5, 0.3],
                          p=[0.9, 0.7, 0.6], r=[0.9, 0.5, 0.3])
    df = per_class(box, {0: "person", 2: "car", 3: "motorcycle"})
    assert list(df.index) == ["motorcycle", "car", "all"]
    assert df.loc["motorcycle", "recall"] == 0.3
    assert df.loc["all", "mAP50"] == 0.5


def test_compare_tinh_chenh_lech():
    ft = per_class(SimpleNamespace(ap_class_index=[0], ap50=[0.8], ap=[0.5], p=[0.9], r=[0.85]), {0: "motorcycle"})
    base = per_class(SimpleNamespace(ap_class_index=[3], ap50=[0.4], ap=[0.2], p=[0.6], r=[0.3]), {3: "motorcycle"})
    assert compare(ft, base).loc["motorcycle", "recall_delta"] == 0.55


def test_test_compare_csv_khop_lop_va_chenh_lech():
    df = pd.read_csv(DATA_DIR / "metadata" / "test_compare.csv", index_col=0)
    assert list(df.index) == [*CLASSES, "all"]
    for metric in ("mAP50", "mAP50-95", "precision", "recall"):
        expected = (df[f"{metric}_ft"] - df[f"{metric}_base"]).round(3)
        assert (df[f"{metric}_delta"].round(3) == expected).all()
