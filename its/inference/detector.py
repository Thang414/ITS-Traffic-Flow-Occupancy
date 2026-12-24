"""ITS-20 | TV2
Bọc YOLO: nạp weights theo config, trả sv.Detections chỉ gồm 4 lớp của dự án.
Weights COCO: đổi class_id qua its.classes.COCO_TO_ITS. Weights fine-tune: đã đúng thứ tự CLASSES.
"""

import numpy as np
import supervision as sv

from its.classes import CLASSES, COCO_TO_ITS
from its.config import ModelCfg


class Detector:
    def __init__(self, cfg: ModelCfg):
        """Tạo self.model = ultralytics.YOLO(cfg.weights); tracking.py dùng lại self.model để track."""
        from ultralytics import YOLO

        self.model = YOLO(cfg.weights)
        self.options = dict(conf=cfg.conf, iou=cfg.iou, imgsz=cfg.imgsz, verbose=False)
        names = self.model.names
        if len(names) == 4 and all(names.get(i) == name for i, name in enumerate(CLASSES)):
            self.mapping = dict(enumerate(range(len(CLASSES))))
        elif all(names.get(i) == label for i, label in COCO_TO_ITS.items()):
            self.mapping = {i: CLASSES.index(label) for i, label in COCO_TO_ITS.items()}
        else:
            raise ValueError(f"Model không đúng danh sách lớp ITS hoặc COCO: {names}")

    def convert(self, result) -> sv.Detections:
        det = sv.Detections.from_ultralytics(result)
        if len(det) == 0 or det.class_id is None:
            empty = sv.Detections.empty()
            empty.class_id = np.array([], dtype=int)
            empty.data["class_name"] = np.array([], dtype=str)
            return empty
        det = det[np.isin(det.class_id, list(self.mapping))]
        det.class_id = np.array([self.mapping[i] for i in det.class_id], dtype=int)
        det.data["class_name"] = np.asarray(CLASSES)[det.class_id]
        return det

    def __call__(self, frame: np.ndarray) -> sv.Detections:
        return self.convert(self.model.predict(frame, **self.options)[0])
