"""ITS-23 | TV4
Mở frame đầu của video, click chọn ROI / vạch đếm / vòng từ, lưu JSON đúng định dạng its.config.
Lệnh: python -m its.tools.draw_roi --video data/clips/<clip>.mp4 --out configs/clips/<clip>.json

Cần OpenCV bản có GUI (requirements.txt dùng bản headless, không mở được cửa sổ):
    pip uninstall -y opencv-python opencv-python-headless
    pip install opencv-python
Nên làm trong môi trường ảo riêng; cài lại requirements.txt sẽ đưa bản headless trở lại.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from its.config import ConfigError, parse_config

MAX_DISPLAY_W = 1280
WINDOW = "draw_roi"


class Step(NamedTuple):
    id: str
    label: str
    group: str  # "roi" | "line" | "loop"
    min_pts: int
    color: tuple[int, int, int]  # BGR


def loop_ids(n_loops: int, base: dict | None = None) -> list[str]:
    """Giữ ID vòng cũ theo thứ tự; vòng thêm mới lấy lan<i> chưa bị dùng."""
    ids = [loop["id"] for loop in (base or {}).get("loops", [])][:n_loops]
    i = 1
    while len(ids) < n_loops:
        if f"lan{i}" not in ids:
            ids.append(f"lan{i}")
        i += 1
    return ids


def make_steps(n_lines: int = 1, n_loops: int = 2, base: dict | None = None) -> list[Step]:
    steps = [Step("roi", "ROI (vung quan tam)", "roi", 3, (0, 255, 0))]
    steps += [
        Step(f"L{i}", f"Vach dem L{i} (2 diem: start -> end)", "line", 2, (0, 0, 255))
        for i in range(1, n_lines + 1)
    ]
    steps += [
        Step(f"lan{i}", f"Vong tu {name}", "loop", 3, (255, 128, 0))
        for i, name in enumerate(loop_ids(n_loops, base), 1)
    ]
    return steps


def build_config(
    video: Path, shapes: dict[str, list], steps: list[Step], base: dict | None = None
) -> dict:
    """Ghép kết quả click thành dict đúng schema its.config. `base` giữ lại model/pcu/... có sẵn."""
    cfg = dict(base or {})
    cfg["video"] = video.as_posix()
    cfg["roi"] = shapes["roi"]
    cfg["lines"] = [
        {"id": s.id, "start": shapes[s.id][0], "end": shapes[s.id][1]}
        for s in steps
        if s.group == "line"
    ]
    loop_steps = [s for s in steps if s.group == "loop"]
    cfg["loops"] = [
        {"id": name, "polygon": shapes[s.id]}
        for s, name in zip(loop_steps, loop_ids(len(loop_steps), base), strict=True)
    ]
    return cfg


def outside_roi(shapes: dict[str, list], steps: list[Step]) -> list[str]:
    """Trả về id các hình có điểm nằm ngoài ROI."""
    roi = np.array(shapes["roi"], np.float32).reshape(-1, 1, 2)
    bad = []
    for s in steps:
        if s.group == "roi":
            continue
        if any(
            cv2.pointPolygonTest(roi, (float(x), float(y)), False) < 0
            for x, y in shapes[s.id]
        ):
            bad.append(s.id)
    return bad


def read_frame(video: Path, index: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Khong mo duoc video: {video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"Khong doc duoc frame {index} cua {video}")
    return frame


class Picker:
    def __init__(self, frame: np.ndarray, steps: list[Step]):
        self.frame, self.steps = frame, steps
        self.scale = min(1.0, MAX_DISPLAY_W / frame.shape[1])
        self.shapes: dict[str, list[list[int]]] = {}
        self.current: list[list[int]] = []
        self.idx = 0

    def on_mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and self.idx < len(self.steps):
            if self.steps[self.idx].group == "line" and len(self.current) >= 2:
                return  # vach chi nhan 2 diem
            self.current.append([round(x / self.scale), round(y / self.scale)])

    def _draw(self, img, pts, step: Step, closed: bool):
        if not pts:
            return
        p = (np.array(pts) * self.scale).astype(np.int32)
        if closed and step.group != "line" and len(p) >= 3:
            overlay = img.copy()
            cv2.fillPoly(overlay, [p], step.color)
            cv2.addWeighted(overlay, 0.2, img, 0.8, 0, img)
        for pt in p:
            cv2.circle(img, (int(pt[0]), int(pt[1])), 4, step.color, -1)
        if step.group == "line" and len(p) == 2:
            cv2.arrowedLine(
                img,
                (int(p[0][0]), int(p[0][1])),
                (int(p[1][0]), int(p[1][1])),
                step.color,
                2,
                tipLength=0.05,
            )
        elif len(p) >= 2:
            cv2.polylines(img, [p], closed, step.color, 2)

    def _banner(self, img, line1: str, line2: str) -> None:
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (img.shape[1], 46), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
        cv2.putText(img, line1, (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, line2, (10, 39), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (200, 200, 200), 1, cv2.LINE_AA)

    def render(self) -> np.ndarray:
        img = cv2.resize(self.frame, None, fx=self.scale, fy=self.scale)
        for s in self.steps:
            if s.id in self.shapes:
                self._draw(img, self.shapes[s.id], s, closed=True)
        if self.idx < len(self.steps):
            s = self.steps[self.idx]
            self._draw(img, self.current, s, closed=False)
            self._banner(
                img,
                f"Buoc {self.idx + 1}/{len(self.steps)}: {s.label}",
                "Click: them diem | Enter: xac nhan | u: xoa diem cuoi | r: lam lai buoc | q: thoat",
            )
        else:
            self._banner(img, "Hoan tat", "Dang luu...")
        return img

    def confirm(self) -> None:
        s = self.steps[self.idx]
        n = len(self.current)
        if (s.group == "line" and n != 2) or (s.group != "line" and n < s.min_pts):
            print(f"Buoc {s.id} chua du diem (dang co {n}).")
            return
        self.shapes[s.id] = self.current
        self.current = []
        self.idx += 1

    def run(self) -> dict | None:
        try:
            cv2.namedWindow(WINDOW)
            cv2.setMouseCallback(WINDOW, self.on_mouse)
        except cv2.error as e:
            sys.exit(
                "Khong mo duoc cua so OpenCV (co the dang dung ban headless hoac khong co man hinh).\n"
                "Cai ban GUI: pip uninstall -y opencv-python opencv-python-headless "
                "&& pip install opencv-python\n"
                f"Chi tiet: {e}"
            )
        while self.idx < len(self.steps):
            cv2.imshow(WINDOW, self.render())
            k = cv2.waitKey(20) & 0xFF
            if k in (13, 32):
                self.confirm()
            elif k in (8, ord("u")) and self.current:
                self.current.pop()
            elif k == ord("r"):
                self.current = []
            elif k in (27, ord("q")):
                cv2.destroyAllWindows()
                return None
        cv2.imshow(WINDOW, self.render())
        cv2.waitKey(800)
        cv2.destroyAllWindows()
        return self.shapes


def main() -> None:
    ap = argparse.ArgumentParser(description="Chon ROI / vach dem / vong tu bang chuot")
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--frame", type=int, default=0, help="chi so frame hien thi (mac dinh 0)")
    ap.add_argument("--lines", type=int, default=1, help="so vach dem (mac dinh 1)")
    ap.add_argument("--loops", type=int, help="so vong tu (mac dinh: nhu config cu, hoac 2)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--force", action="store_true", help="van luu du hinh nam ngoai ROI")
    args = ap.parse_args()

    base = None
    if args.out.exists():
        if not args.overwrite:
            sys.exit(f"{args.out} da ton tai. Dung --overwrite de ghi de (giu model/pcu/... cu).")
        base = json.loads(args.out.read_text(encoding="utf-8"))

    old_loops = (base or {}).get("loops", [])
    n_loops = args.loops if args.loops is not None else len(old_loops) or 2
    if n_loops < len(old_loops):
        print(f"Canh bao: config cu co {len(old_loops)} vong, chi giu {n_loops} vong dau.")
    steps = make_steps(args.lines, n_loops, base)
    shapes = Picker(read_frame(args.video, args.frame), steps).run()
    if shapes is None:
        sys.exit("Da huy, khong luu.")

    bad = outside_roi(shapes, steps)
    if bad and not args.force:
        sys.exit(f"Canh bao: {bad} nam ngoai ROI. Ve lai, hoac dung --force de van luu.")

    cfg = build_config(args.video, shapes, steps, base)
    try:
        parse_config(cfg)  # kiem tra bang chinh bo doc cua pipeline
    except ConfigError as e:
        sys.exit(f"Config khong hop le: {e}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Da luu {args.out}")


if __name__ == "__main__":
    main()
