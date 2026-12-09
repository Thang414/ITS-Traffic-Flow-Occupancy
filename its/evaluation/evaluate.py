"""ITS-50 | Leader
So kết quả với Ground Truth đếm tay (data/evaluation/<clip>/): Accuracy, MAE, MAPE theo lớp, theo phút.
Lệnh: python -m its.evaluation.evaluate --pred outputs/<clip> --gt data/evaluation/<clip>
"""

def evaluate(pred_dir: str, gt_dir: str) -> dict:
    raise NotImplementedError("ITS-50")
