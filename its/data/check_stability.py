"""ITS-11 | TV1
Kiểm tra camera có đứng yên không: so khung hình đầu với các khung lấy mẫu (ORB + affine),
in độ dịch (px) và góc xoay (độ) lớn nhất. ROI, vạch đếm, vòng từ ảo chỉ đúng khi camera đứng yên.
Lệnh: python -m its.data.check_stability data/raw/videos/*.MP4
"""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

MAX_SHIFT_PX = 20  # ~2% chiều rộng khung 960 px; vạch/vòng từ vẽ chừa lề lớn hơn mức trôi này
MAX_ROT_DEG = 1.0


def camera_motion(path: Path, samples: int = 20, width: int = 960) -> tuple[float, float]:
    """Trả về (độ dịch lớn nhất px, góc xoay lớn nhất độ) so với khung đầu, trên ảnh rộng `width`."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orb = cv2.ORB_create(2000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ref = None
    shift = rot = 0.0
    for idx in np.linspace(0, n - 1, samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (width, int(gray.shape[0] * width / gray.shape[1])))
        kp, des = orb.detectAndCompute(gray, None)
        if ref is None:
            ref = (kp, des, gray.shape)
            continue
        matches = matcher.match(ref[1], des)
        if len(matches) < 10:
            return math.inf, math.inf
        src = np.float32([ref[0][m.queryIdx].pt for m in matches])
        dst = np.float32([kp[m.trainIdx].pt for m in matches])
        m, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC)
        if m is None:
            return math.inf, math.inf
        h, w = ref[2]
        center = m @ np.array([w / 2, h / 2, 1.0])
        shift = max(shift, float(np.hypot(*(center - [w / 2, h / 2]))))
        rot = max(rot, abs(math.degrees(math.atan2(m[1, 0], m[0, 0]))))
    cap.release()
    return shift, rot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", type=Path)
    args = ap.parse_args()
    for v in args.videos:
        shift, rot = camera_motion(v)
        ok = shift <= MAX_SHIFT_PX and rot <= MAX_ROT_DEG
        print(f"{'OK  ' if ok else 'MOVE'} {v.name}: dịch {shift:.1f}px, xoay {rot:.2f}°")


if __name__ == "__main__":
    main()
