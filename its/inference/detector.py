"""ITS-20 | TV2
Bọc YOLO: nạp weights theo config, trả sv.Detections chỉ gồm 4 lớp của dự án.
Weights COCO: đổi class_id qua its.classes.COCO_TO_ITS. Weights fine-tune: đã đúng thứ tự CLASSES.
"""

import numpy as np
import supervision as sv

from its.config import ModelCfg


class Detector:
    def __init__(self, cfg: ModelCfg):
        """Tạo self.model = ultralytics.YOLO(cfg.weights); tracking.py dùng lại self.model để track."""
        raise NotImplementedError("ITS-20")

    def __call__(self, frame: np.ndarray) -> sv.Detections:
        """Kết quả: class_id là chỉ số trong CLASSES, data["class_name"] là tên lớp."""
        raise NotImplementedError("ITS-20")
