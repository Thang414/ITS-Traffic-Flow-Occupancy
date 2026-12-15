"""ITS-24 | TV4
Ve ket qua len frame: bbox + nhan #<tracker_id> <lop>, ROI, vach dem,
vong tu ao (loop_states), va bang dem theo lop (CLASS_NAMES_VI).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from PIL import Image, ImageDraw, ImageFont

from its.classes import CLASS_NAMES_VI, CLASSES
from its.config import Config
from its.inference.occupancy import loop_states

# Bang mau BGR cho tung lop xe (nhat quan theo ten lop trong CLASSES)
_CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "motorcycle": (0, 215, 255),
    "car": (255, 144, 30),
    "bus": (255, 0, 180),
    "truck": (0, 140, 255),
}
_FALLBACK_COLORS_BGR: tuple[tuple[int, int, int], ...] = (
    (0, 215, 255),
    (255, 144, 30),
    (255, 0, 180),
    (0, 140, 255),
    (180, 180, 0),
    (180, 105, 255),
)

# Danh sach font ho tro tieng Viet Unicode tren Linux/Colab va Windows
_UNICODE_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/DejaVuSans.ttf",
)


@lru_cache(maxsize=8)
def _load_unicode_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Tai font Unicode de ve chu tieng Viet co dau bang PIL (co cache)."""
    for candidate in _UNICODE_FONT_CANDIDATES:
        font_path = Path(candidate)
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _resolve_class_name(class_id: int | None) -> str:
    """Tra ten lop tieng Anh tu class_id neu hop le."""
    if class_id is not None and 0 <= class_id < len(CLASSES):
        return str(CLASSES[class_id])
    return "unknown"


def _resolve_class_color_bgr(class_id: int | None, class_name: str) -> tuple[int, int, int]:
    """Lay mau BGR co dinh cho tung lop."""
    if class_name in _CLASS_COLORS_BGR:
        return _CLASS_COLORS_BGR[class_name]
    if class_id is not None and class_id >= 0:
        return _FALLBACK_COLORS_BGR[class_id % len(_FALLBACK_COLORS_BGR)]
    return (210, 210, 210)


def _to_int_polygon(points: list[tuple[float, float]] | np.ndarray) -> np.ndarray:
    """Chuyen danh sach diem (x, y) thanh mang (N, 2) int32."""
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.empty((0, 2), dtype=np.int32)
    return np.rint(arr[:, :2]).astype(np.int32)


def _draw_roi(canvas: np.ndarray, cfg: Config) -> np.ndarray:
    """Ve vung quan tam (cfg.roi) len frame."""
    roi_pts = _to_int_polygon(getattr(cfg, "roi", []))
    if len(roi_pts) < 3:
        return canvas
    return sv.draw_polygon(
        scene=canvas,
        polygon=roi_pts,
        color=sv.Color(r=0, g=255, b=255),
        thickness=2,
    )


def _draw_lines(canvas: np.ndarray, cfg: Config) -> np.ndarray:
    """Ve cac vach dem (cfg.lines) bang cv2.line."""
    lines = getattr(cfg, "lines", []) or []
    if not lines:
        return canvas

    color_bgr = (0, 255, 255)
    for line in lines:
        p1 = (int(round(line.start[0])), int(round(line.start[1])))
        p2 = (int(round(line.end[0])), int(round(line.end[1])))
        cv2.line(canvas, p1, p2, color=color_bgr, thickness=2, lineType=cv2.LINE_AA)

        label_x = min(p1[0], p2[0])
        label_y = max(18, min(p1[1], p2[1]) - 8)
        cv2.putText(
            canvas,
            str(line.id),
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color_bgr,
            2,
            cv2.LINE_AA,
        )
    return canvas


def _draw_loops(canvas: np.ndarray, detections: sv.Detections, cfg: Config) -> np.ndarray:
    """Ve cac vong tu ao (cfg.loops): do khi co xe, xanh khi trong (dung loop_states)."""
    loops = getattr(cfg, "loops", []) or []
    if not loops:
        return canvas

    states = loop_states(detections, loops, frame=0, time_s=0.0)
    occupied_map: dict[str, bool] = {}
    for st in states:
        loop_id = getattr(st, "loop_id", None)
        if loop_id is not None:
            occupied_map[str(loop_id)] = bool(getattr(st, "occupied", False))

    # Gom thong tin tung vong truoc, chi blend lop to mau MOT LAN cho ca frame
    items: list[tuple[np.ndarray, tuple[int, int, int], bool, str]] = []
    overlay = canvas.copy()
    for loop in loops:
        poly = _to_int_polygon(loop.polygon)
        if len(poly) < 3:
            continue
        is_occ = occupied_map.get(str(loop.id), False)
        # Do khi co xe trong vong, xanh khi trong
        bgr = (0, 0, 220) if is_occ else (0, 200, 0)
        cv2.fillPoly(overlay, [poly.reshape((-1, 1, 2))], color=bgr)
        items.append((poly, bgr, is_occ, str(loop.id)))

    if not items:
        return canvas

    out = cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0)

    # Ve vien va nhan SAU lop to mau de vien khong bi mo
    for poly, bgr, is_occ, loop_id in items:
        sv_color = sv.Color(r=bgr[2], g=bgr[1], b=bgr[0])
        out = sv.draw_polygon(scene=out, polygon=poly, color=sv_color, thickness=2)

        min_x = int(np.min(poly[:, 0]))
        min_y = max(18, int(np.min(poly[:, 1])) - 6)
        status_text = f"{loop_id}: {'CO XE' if is_occ else 'TRONG'}"
        cv2.putText(
            out,
            status_text,
            (min_x, min_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            bgr,
            2,
            cv2.LINE_AA,
        )
    return out


def _draw_detections(canvas: np.ndarray, detections: sv.Detections) -> np.ndarray:
    """Ve bounding box va nhan #<tracker_id> <lop> cho tung phat hien."""
    if len(detections) == 0:
        return canvas

    n = len(detections)
    class_ids = detections.class_id if detections.class_id is not None else [None] * n
    tracker_ids = detections.tracker_id if detections.tracker_id is not None else [None] * n

    labels: list[str] = []
    colors: list[sv.Color] = []

    for i in range(n):
        raw_cid = class_ids[i]
        cid = int(raw_cid) if raw_cid is not None else None
        cls_name = _resolve_class_name(cid)
        bgr = _resolve_class_color_bgr(cid, cls_name)
        colors.append(sv.Color(r=bgr[2], g=bgr[1], b=bgr[0]))

        raw_tid = tracker_ids[i]
        tid_str = str(int(raw_tid)) if raw_tid is not None else "?"
        labels.append(f"#{tid_str} {cls_name}")

    palette = sv.ColorPalette(colors=colors)
    # SUA LOI: palette duoc dung theo THU TU detection, nen phai dung ColorLookup.INDEX
    # (mac dinh la CLASS -> mau bi lech / loi khi class_id None)
    box_annotator = sv.BoxAnnotator(
        color=palette,
        thickness=2,
        color_lookup=sv.ColorLookup.INDEX,
    )
    label_annotator = sv.LabelAnnotator(
        color=palette,
        text_color=sv.Color.WHITE,
        text_scale=0.45,
        text_thickness=1,
        text_padding=4,
        color_lookup=sv.ColorLookup.INDEX,
    )

    out = box_annotator.annotate(scene=canvas, detections=detections)
    out = label_annotator.annotate(scene=out, detections=detections, labels=labels)
    return out


def _draw_counts_table(canvas: np.ndarray, counts: dict[str, int]) -> np.ndarray:
    """Ve bang tong hop so luong theo lop dung ten tieng Viet CLASS_NAMES_VI."""
    safe_counts = counts or {}
    rows: list[tuple[str, str]] = [("Lớp phương tiện", "SL")]

    ordered_keys = list(CLASSES) + [k for k in safe_counts.keys() if k not in CLASSES]
    for key in ordered_keys:
        vi_name = CLASS_NAMES_VI.get(key, str(key))
        val = int(safe_counts.get(key, 0))
        rows.append((vi_name, str(val)))

    h, w = canvas.shape[:2]
    margin = 12
    col_left_w = 155
    col_right_w = 52
    table_w = col_left_w + col_right_w
    row_h = 22
    table_h = row_h * len(rows)

    if w < table_w + margin * 2 or h < table_h + margin * 2:
        return canvas

    x0, y0 = margin, margin
    x1, y1 = x0 + table_w, y0 + table_h

    # Chi xu ly vung chua bang (+1 de gom ca duong vien o x1, y1) thay vi ca frame
    region = canvas[y0 : y1 + 1, x0 : x1 + 1]
    overlay = region.copy()
    cv2.rectangle(overlay, (0, 0), (table_w, table_h), (24, 24, 24), thickness=-1)
    cv2.rectangle(overlay, (0, 0), (table_w, row_h), (48, 48, 48), thickness=-1)
    cell = cv2.addWeighted(overlay, 0.78, region, 0.22, 0)

    border_color = (130, 130, 130)
    cv2.rectangle(cell, (0, 0), (table_w, table_h), border_color, thickness=1)
    cv2.line(cell, (col_left_w, 0), (col_left_w, table_h), border_color, thickness=1)
    for r_idx in range(1, len(rows)):
        ry = r_idx * row_h
        cv2.line(cell, (0, ry), (table_w, ry), border_color, thickness=1)

    pil_img = Image.fromarray(cv2.cvtColor(cell, cv2.COLOR_BGR2RGB))
    draw_ctx = ImageDraw.Draw(pil_img)
    font = _load_unicode_font(14)

    for r_idx, (label_vi, count_str) in enumerate(rows):
        ry = r_idx * row_h + 3
        text_fill = (255, 225, 110) if r_idx == 0 else (245, 245, 245)
        draw_ctx.text((8, ry), label_vi, font=font, fill=text_fill)
        draw_ctx.text((col_left_w + 10, ry), count_str, font=font, fill=text_fill)

    canvas[y0 : y1 + 1, x0 : x1 + 1] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    return canvas


def draw(
    frame: np.ndarray,
    detections: sv.Detections,
    cfg: Config,
    counts: dict[str, int],
) -> np.ndarray:
    """Ve ket qua phat hien, ROI, vach dem, vong tu ao va bang dem len ban sao frame."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Can frame BGR 3 kenh (H, W, 3), nhan duoc shape={frame.shape}")

    canvas = np.ascontiguousarray(frame).copy()
    canvas = _draw_roi(canvas, cfg)
    canvas = _draw_loops(canvas, detections, cfg)
    canvas = _draw_lines(canvas, cfg)
    canvas = _draw_detections(canvas, detections)
    canvas = _draw_counts_table(canvas, counts)
    return canvas
