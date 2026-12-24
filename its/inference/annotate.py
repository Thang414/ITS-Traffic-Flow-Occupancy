"""ITS-24 | TV4
Vẽ kết quả lên frame: bbox + nhãn #<tracker_id> <lớp>, ROI, vạch đếm,
vòng từ ảo (loop_states), và bảng đếm theo lớp (CLASS_NAMES_VI).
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

# Bảng màu BGR cho từng lớp xe (nhất quán theo tên lớp trong CLASSES)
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
_UNKNOWN_COLOR_BGR = (210, 210, 210)

# Màu vòng từ ảo: viền/tô (BGR) và màu chữ (RGB, sáng hơn để nổi trên nền tối)
_LOOP_OCCUPIED_BGR = (0, 0, 220)
_LOOP_FREE_BGR = (0, 200, 0)
# Font hỗ trợ tiếng Việt Unicode trên Linux/Colab và Windows
_UNICODE_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/DejaVuSans.ttf",
)

# Bảng đếm: độ đục nền thấp để vẫn thấy cảnh phía sau
_TABLE_ALPHA = 0.78
_TABLE_MARGIN = 12


@lru_cache(maxsize=8)
def _load_unicode_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Tải font Unicode để vẽ chữ tiếng Việt có dấu bằng PIL (có cache)."""
    for candidate in _UNICODE_FONT_CANDIDATES:
        font_path = Path(candidate)
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _resolve_class_name(class_id: int | None) -> str:
    """Trả tên lớp tiếng Anh từ class_id nếu hợp lệ."""
    if class_id is not None and 0 <= class_id < len(CLASSES):
        return str(CLASSES[class_id])
    return "unknown"


def _resolve_class_color_bgr(class_id: int | None, class_name: str) -> tuple[int, int, int]:
    """Lấy màu BGR cố định cho từng lớp."""
    if class_name in _CLASS_COLORS_BGR:
        return _CLASS_COLORS_BGR[class_name]
    if class_id is not None and class_id >= 0:
        return _FALLBACK_COLORS_BGR[class_id % len(_FALLBACK_COLORS_BGR)]
    return _UNKNOWN_COLOR_BGR


def _to_int_polygon(points: list[tuple[float, float]] | np.ndarray) -> np.ndarray:
    """Chuyển danh sách điểm (x, y) thành mảng (N, 2) int32."""
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.empty((0, 2), dtype=np.int32)
    return np.rint(arr[:, :2]).astype(np.int32)


def _draw_text_box(
    canvas: np.ndarray,
    text: str,
    x: int,
    y_bottom: int,
    fg_rgb: tuple[int, int, int],
    border_bgr: tuple[int, int, int],
    size: int = 14,
    pad: int = 4,
    alpha: float = 0.8,
) -> None:
    """Vẽ chữ Unicode trên nền tối (có viền màu), đáy hộp ở y_bottom. Sửa trực tiếp canvas."""
    font = _load_unicode_font(size)
    left, top, right, bottom = font.getbbox(text)
    box_w = (right - left) + 2 * pad
    box_h = (bottom - top) + 2 * pad

    h, w = canvas.shape[:2]
    x0 = int(np.clip(x, 0, max(0, w - box_w)))
    y0 = int(np.clip(y_bottom - box_h, 0, max(0, h - box_h)))
    x1, y1 = min(w, x0 + box_w), min(h, y0 + box_h)
    if x1 <= x0 or y1 <= y0:
        return

    region = canvas[y0:y1, x0:x1]
    dark = np.full_like(region, 20)
    cell = cv2.addWeighted(dark, alpha, region, 1.0 - alpha, 0)
    cv2.rectangle(cell, (0, 0), (x1 - x0 - 1, y1 - y0 - 1), border_bgr, thickness=1)

    pil_img = Image.fromarray(cv2.cvtColor(cell, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil_img).text((pad - left, pad - top), text, font=font, fill=fg_rgb)
    canvas[y0:y1, x0:x1] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def _draw_roi(canvas: np.ndarray, cfg: Config) -> np.ndarray:
    """Vẽ vùng quan tâm (cfg.roi) lên frame."""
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
    """Vẽ các vạch đếm (cfg.lines) bằng cv2.line."""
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


def _occupied_map(detections: sv.Detections, cfg: Config) -> dict[str, bool]:
    """Trạng thái từng vòng (id -> có xe) tính bằng loop_states để khớp số liệu pipeline."""
    loops = getattr(cfg, "loops", []) or []
    if not loops:
        return {}
    result: dict[str, bool] = {}
    for st in loop_states(detections, loops, frame=0, time_s=0.0):
        loop_id = getattr(st, "loop_id", None)
        if loop_id is not None:
            result[str(loop_id)] = bool(getattr(st, "occupied", False))
    return result


def _valid_loops(cfg: Config) -> list[tuple[object, np.ndarray]]:
    """Danh sách (loop, polygon int) của các vòng có ít nhất 3 điểm."""
    out = []
    for loop in getattr(cfg, "loops", []) or []:
        poly = _to_int_polygon(loop.polygon)
        if len(poly) >= 3:
            out.append((loop, poly))
    return out


def _draw_loops(canvas: np.ndarray, cfg: Config, occupied: dict[str, bool]) -> np.ndarray:
    """Vẽ phần tô và viền các vòng từ ảo: đỏ khi có xe, xanh khi trống (chữ vẽ ở bước sau)."""
    items = _valid_loops(cfg)
    if not items:
        return canvas

    # Tô màu tất cả vòng trên một overlay, blend một lần cho cả frame
    overlay = canvas.copy()
    for loop, poly in items:
        bgr = _LOOP_OCCUPIED_BGR if occupied.get(str(loop.id), False) else _LOOP_FREE_BGR
        cv2.fillPoly(overlay, [poly.reshape((-1, 1, 2))], color=bgr)
    out = cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0)

    # Viền vẽ sau lớp tô để không bị mờ
    for loop, poly in items:
        bgr = _LOOP_OCCUPIED_BGR if occupied.get(str(loop.id), False) else _LOOP_FREE_BGR
        out = sv.draw_polygon(
            scene=out, polygon=poly, color=sv.Color(r=bgr[2], g=bgr[1], b=bgr[0]), thickness=2
        )
    return out


def _draw_loop_labels(
    canvas: np.ndarray,
    cfg: Config,
    occupied: dict[str, bool],
    reserved_rects: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Vẽ trạng thái vòng, né bảng đếm và nhãn phương tiện/vòng đã có."""
    occupied_rects = reserved_rects if reserved_rects is not None else []
    for loop, poly in _valid_loops(cfg):
        is_occ = occupied.get(str(loop.id), False)
        text = f"{loop.id}: {'CÓ XE' if is_occ else 'TRỐNG'}"
        x1, y1 = int(np.min(poly[:, 0])), int(np.min(poly[:, 1]))
        x2, y2 = int(np.max(poly[:, 0])), int(np.max(poly[:, 1]))
        color = _LOOP_OCCUPIED_BGR if is_occ else _LOOP_FREE_BGR
        _draw_detection_label(
            canvas,
            text,
            (x1, y1, x2, y2),
            color,
            occupied_rects,
        )
    return canvas

def _rectangles_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Kiểm tra giao nhau giữa hai hình chữ nhật (x0, y0, x1, y1)."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _label_size(text: str, size: int = 13, pad: int = 4) -> tuple[int, int]:
    font = _load_unicode_font(size)
    left, top, right, bottom = font.getbbox(text)
    return right - left + 2 * pad, bottom - top + 2 * pad


def _draw_detection_label(
    canvas: np.ndarray,
    text: str,
    box: tuple[int, int, int, int],
    color_bgr: tuple[int, int, int],
    occupied_rects: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Đặt nhãn sát bbox nhưng tránh mép ảnh, bảng đếm và các nhãn đã vẽ."""
    h, w = canvas.shape[:2]
    label_w, label_h = _label_size(text)
    x1, y1, x2, y2 = box
    margin = 2

    # Ưu tiên phía trên bbox; thử phía dưới và các vị trí dọc cạnh khi bị che.
    candidates = [
        (x1, y1 - label_h - margin),
        (x1, y2 + margin),
        (x2 - label_w, y1 - label_h - margin),
        (x2 - label_w, y2 + margin),
        (x1, y1 + margin),
        (x2 - label_w, y2 - label_h - margin),
    ]
    valid: list[tuple[int, int, int, int]] = []
    for x, y in candidates:
        x = int(np.clip(x, 0, max(0, w - label_w)))
        y = int(np.clip(y, 0, max(0, h - label_h)))
        rect = (x, y, min(w, x + label_w), min(h, y + label_h))
        if rect[2] - rect[0] < label_w or rect[3] - rect[1] < label_h:
            continue
        valid.append(rect)

    # Ưu tiên vị trí không giao với bất kỳ vùng đã đặt trước.
    # Nếu mọi vị trí đều bận, chọn vị trí có tổng diện tích chồng lấn nhỏ nhất.
    non_overlapping = [
        rect
        for rect in valid
        if not any(_rectangles_overlap(rect, other) for other in occupied_rects)
    ]
    if non_overlapping:
        best_rect = non_overlapping[0]
    else:
        best_rect = valid[0] if valid else (0, 0, min(w, label_w), min(h, label_h))
        best_score: int | None = None
        for rect in valid:
            score = sum(
                max(0, min(rect[2], other[2]) - max(rect[0], other[0]))
                * max(0, min(rect[3], other[3]) - max(rect[1], other[1]))
                for other in occupied_rects
            )
            if best_score is None or score < best_score:
                best_rect, best_score = rect, score

    _draw_text_box(
        canvas,
        text,
        x=best_rect[0],
        y_bottom=best_rect[3],
        fg_rgb=(255, 255, 255),
        border_bgr=color_bgr,
        size=13,
        pad=4,
        alpha=0.82,
    )
    occupied_rects.append(best_rect)
    return best_rect


def _draw_detections(
    canvas: np.ndarray,
    detections: sv.Detections,
    reserved_rects: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Vẽ bbox và nhãn #<tracker_id> <lớp>; tự né nhãn khác và vùng bảng đếm."""
    n = len(detections)
    if n == 0:
        return canvas

    class_ids = detections.class_id if detections.class_id is not None else [None] * n
    tracker_ids = detections.tracker_id if detections.tracker_id is not None else [None] * n
    occupied_rects = reserved_rects if reserved_rects is not None else []

    # Vẽ bbox trước, sau đó đặt nhãn theo thứ tự từ trên xuống dưới để giảm che nhau.
    items: list[tuple[int, tuple[int, int, int, int], str, tuple[int, int, int]]] = []
    for i in range(n):
        x1, y1, x2, y2 = np.rint(detections.xyxy[i]).astype(int).tolist()
        x1, x2 = int(np.clip(x1, 0, canvas.shape[1] - 1)), int(np.clip(x2, 0, canvas.shape[1] - 1))
        y1, y2 = int(np.clip(y1, 0, canvas.shape[0] - 1)), int(np.clip(y2, 0, canvas.shape[0] - 1))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        raw_cid = class_ids[i]
        cid = int(raw_cid) if raw_cid is not None else None
        cls_name = _resolve_class_name(cid)
        color = _resolve_class_color_bgr(cid, cls_name)
        raw_tid = tracker_ids[i]
        tid = str(int(raw_tid)) if raw_tid is not None else "?"
        items.append((i, (x1, y1, x2, y2), f"#{tid} {cls_name}", color))

    for _, (x1, y1, x2, y2), _, color in items:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    for _, box, label, color in sorted(items, key=lambda item: (item[1][1], item[1][0])):
        _draw_detection_label(canvas, label, box, color, occupied_rects)
    return canvas

def _table_rows(counts: dict[str, int]) -> list[tuple[str, str]]:
    """Các dòng của bảng đếm: tiêu đề + mỗi lớp một dòng (tên tiếng Việt)."""
    safe_counts = counts or {}
    rows: list[tuple[str, str]] = [("Lớp phương tiện", "SL")]
    ordered_keys = list(CLASSES) + [k for k in safe_counts if k not in CLASSES]
    for key in ordered_keys:
        rows.append((CLASS_NAMES_VI.get(key, str(key)), str(int(safe_counts.get(key, 0)))))
    return rows


def _pick_table_origin(
    w: int, h: int, table_w: int, table_h: int, detections: sv.Detections
) -> tuple[int, int]:
    """Chọn góc đặt bảng ít che bbox/nhãn nhất (ưu tiên: trái trên, phải trên, trái dưới, phải dưới)."""
    m = _TABLE_MARGIN
    corners = [
        (m, m),
        (w - table_w - m, m),
        (m, h - table_h - m),
        (w - table_w - m, h - table_h - m),
    ]
    if len(detections) == 0:
        return corners[0]

    boxes = np.asarray(detections.xyxy, dtype=np.float32).reshape(-1, 4).copy()
    boxes[:, 1] -= 22  # chừa chỗ cho nhãn nằm phía trên bbox

    best, best_overlap = corners[0], None
    for cx, cy in corners:
        ix = np.clip(np.minimum(boxes[:, 2], cx + table_w) - np.maximum(boxes[:, 0], cx), 0, None)
        iy = np.clip(np.minimum(boxes[:, 3], cy + table_h) - np.maximum(boxes[:, 1], cy), 0, None)
        overlap = float(np.sum(ix * iy))
        if best_overlap is None or overlap < best_overlap:
            best, best_overlap = (cx, cy), overlap
            if overlap == 0.0:
                break
    return best


def _counts_table_bounds(
    canvas: np.ndarray, counts: dict[str, int], detections: sv.Detections
) -> tuple[int, int, int, int] | None:
    """Tính vùng bảng để nhãn bbox chủ động tránh khu vực này."""
    rows = _table_rows(counts)
    h, w = canvas.shape[:2]
    table_w = 155 + 52
    table_h = 22 * len(rows)
    if w < table_w + _TABLE_MARGIN * 2 or h < table_h + _TABLE_MARGIN * 2:
        return None
    x0, y0 = _pick_table_origin(w, h, table_w, table_h, detections)
    return (x0, y0, x0 + table_w + 1, y0 + table_h + 1)


def _draw_counts_table(
    canvas: np.ndarray, counts: dict[str, int], detections: sv.Detections
) -> np.ndarray:
    """Vẽ bảng tổng hợp số lượng theo lớp (tên tiếng Việt), tự chọn góc ít che bbox."""
    rows = _table_rows(counts)

    h, w = canvas.shape[:2]
    col_left_w = 155
    col_right_w = 52
    table_w = col_left_w + col_right_w
    row_h = 22
    table_h = row_h * len(rows)

    if w < table_w + _TABLE_MARGIN * 2 or h < table_h + _TABLE_MARGIN * 2:
        return canvas

    x0, y0 = _pick_table_origin(w, h, table_w, table_h, detections)
    x1, y1 = x0 + table_w, y0 + table_h

    # Chỉ xử lý vùng chứa bảng (+1 để gồm cả đường viền ở x1, y1) thay vì cả frame
    region = canvas[y0 : y1 + 1, x0 : x1 + 1]
    overlay = region.copy()
    cv2.rectangle(overlay, (0, 0), (table_w, table_h), (24, 24, 24), thickness=-1)
    cv2.rectangle(overlay, (0, 0), (table_w, row_h), (48, 48, 48), thickness=-1)
    cell = cv2.addWeighted(overlay, _TABLE_ALPHA, region, 1.0 - _TABLE_ALPHA, 0)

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
    """Vẽ kết quả phát hiện, ROI, vạch đếm, vòng từ ảo và bảng đếm lên bản sao frame."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Cần frame BGR 3 kênh (H, W, 3), nhận được shape={frame.shape}")

    occupied = _occupied_map(detections, cfg)

    canvas = np.ascontiguousarray(frame).copy()
    canvas = _draw_roi(canvas, cfg)
    canvas = _draw_loops(canvas, cfg, occupied)
    canvas = _draw_lines(canvas, cfg)

    # Tính trước vùng bảng để nhãn phương tiện không bị đặt đè lên bảng.
    table_bounds = _counts_table_bounds(canvas, counts, detections)
    reserved = [table_bounds] if table_bounds is not None else []
    canvas = _draw_detections(canvas, detections, reserved_rects=reserved)
    canvas = _draw_counts_table(canvas, counts, detections)
    canvas = _draw_loop_labels(canvas, cfg, occupied, reserved_rects=reserved)
    return canvas
