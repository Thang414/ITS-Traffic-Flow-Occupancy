"""4 lớp phương tiện dùng chung toàn dự án. Đổi lớp phải sửa cả data.yaml và tài liệu."""

CLASSES = ("motorcycle", "car", "bus", "truck")
CLASS_NAMES_VI = {"motorcycle": "Xe máy", "car": "Ô tô", "bus": "Xe buýt", "truck": "Xe tải"}
# ID lớp trong YOLO pretrained COCO -> tên lớp của dự án
COCO_TO_ITS = {3: "motorcycle", 2: "car", 5: "bus", 7: "truck"}
