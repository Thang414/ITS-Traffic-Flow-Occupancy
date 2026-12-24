"""ITS-25 | TV2
Đo tốc độ (FPS, latency mean/p95) và số detection trung bình/frame theo 4 lớp cho YOLO11 n/s/m
và mô hình fine-tune trên cùng một clip. Hỗ trợ chế độ `detect` (chỉ Detector) và `track`
(Detector + ByteTrack qua `its.inference.tracking.track`), xuất CSV tái lập và ảnh lưới 2×2
để kiểm tra chất lượng bằng mắt.

Lệnh mẫu:
  python -m its.evaluation.benchmark_speed --config configs/clips/cctv_dl_dinhtienhoang.json
"""

from __future__ import annotations

import argparse
import platform
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv

from its.classes import CLASSES
from its.config import ModelCfg, load_config
from its.inference.detector import Detector
from its.inference.tracking import track
from its.inference.video import read_frames
from its.paths import CONFIGS_DIR, DATA_DIR, MODELS_DIR, OUTPUTS_DIR, ROOT

DEFAULT_MODELS = ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "models/yolo11n_vn_best.pt")
DEFAULT_MODES = ("detect", "track")
DEFAULT_OUT = DATA_DIR / "metadata" / "model_size_benchmark.csv"
DEFAULT_VISUAL_DIR = OUTPUTS_DIR / "its25_benchmark"

BENCHMARK_COLUMNS = (
    "device",
    "hardware",
    "mode",
    "model",
    "weights_mb",
    "clip",
    "imgsz",
    "warmup_frames",
    "measured_frames",
    "fps",
    "latency_mean_ms",
    "latency_p95_ms",
    "avg_det_per_frame",
    "avg_motorcycle",
    "avg_car",
    "avg_bus",
    "avg_truck",
)

MERGE_KEYS = ["device", "mode", "model", "clip", "imgsz"]

SHORT_LABELS = {
    "motorcycle": "mc",
    "car": "car",
    "bus": "bus",
    "truck": "trk",
}

CLASS_COLORS_BGR = {
    0: (0, 200, 120),   # motorcycle - xanh lá
    1: (255, 160, 0),   # car - xanh dương
    2: (220, 80, 220),  # bus - tím
    3: (0, 140, 255),   # truck - cam
}


@dataclass(frozen=True)
class BenchmarkRow:
    device: str
    hardware: str
    mode: str
    model: str
    weights_mb: float
    clip: str
    imgsz: int
    warmup_frames: int
    measured_frames: int
    fps: float
    latency_mean_ms: float
    latency_p95_ms: float
    avg_det_per_frame: float
    avg_motorcycle: float
    avg_car: float
    avg_bus: float
    avg_truck: float


def summarize_latencies(latencies_s: list[float]) -> tuple[float, float, float]:
    """Trả (fps, latency_mean_ms, latency_p95_ms) từ danh sách thời gian suy luận theo giây."""
    if not latencies_s:
        raise ValueError("latencies_s rỗng, không thể tính FPS và latency")
    total = float(sum(latencies_s))
    if total <= 0:
        raise ValueError(f"Tổng thời gian suy luận phải > 0, nhận {total}")
    ms = np.asarray(latencies_s, dtype=float) * 1000.0
    fps = len(latencies_s) / total
    return round(fps, 2), round(float(ms.mean()), 2), round(float(np.percentile(ms, 95)), 2)


def resolve_weights(spec: str, weights_dir: Path = MODELS_DIR) -> tuple[str, str]:
    """Chuyển tên weights/đường dẫn về (model_label, đường dẫn đầy đủ).

    Tên file pretrained đơn lẻ (vd `yolo11n.pt`) được đặt trong `weights_dir` để tránh rơi rác ở gốc repo.
    """
    p = Path(spec)
    if p.is_absolute():
        return p.stem, str(p)
    if len(p.parts) > 1 or (ROOT / p).exists():
        resolved = ROOT / p
        return p.stem, str(resolved)
    weights_dir.mkdir(parents=True, exist_ok=True)
    return p.stem, str(weights_dir / p.name)


def resolve_device(device: str) -> str:
    """Chuẩn hóa tham số `--device` (`auto` -> `cuda` nếu khả dụng, ngược lại `cpu`)."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def detect_hardware(device: str) -> str:
    """Trả tên phần cứng GPU hoặc CPU dùng để ghi nhận trong CSV benchmark."""
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if name:
                    return str(name).strip()
        except OSError:
            pass
    return (platform.processor() or platform.machine() or "CPU").strip()


def _sync_if_cuda(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()


def _count_by_class(det: sv.Detections) -> dict[str, int]:
    counts = dict.fromkeys(CLASSES, 0)
    if len(det) == 0 or det.class_id is None:
        return counts
    for cid in det.class_id:
        idx = int(cid)
        if 0 <= idx < len(CLASSES):
            counts[CLASSES[idx]] += 1
    return counts


def benchmark_model(
    video_path: Path,
    model_label: str,
    weights: str,
    *,
    cfg_base: ModelCfg,
    clip_name: str,
    mode: str = "detect",
    warmup_frames: int = 10,
    max_frames: int = 100,
    device: str = "cpu",
    hardware: str | None = None,
) -> BenchmarkRow:
    """Đo FPS, độ trễ và trung bình số detection mỗi frame cho 1 model ở chế độ `detect` hoặc `track`."""
    if mode not in ("detect", "track"):
        raise ValueError(f"mode chỉ hỗ trợ 'detect' hoặc 'track', nhận {mode!r}")
    if warmup_frames < 0 or max_frames <= 0:
        raise ValueError("warmup_frames phải >= 0 và max_frames phải > 0")

    actual_device = resolve_device(device)
    hw = hardware or detect_hardware(actual_device)
    detector = Detector(replace(cfg_base, weights=weights))
    if device != "auto":
        detector.options["device"] = actual_device

    target_total = warmup_frames + max_frames
    latencies_s: list[float] = []
    class_totals = dict.fromkeys(CLASSES, 0)

    for idx, frame in read_frames(str(video_path)):
        if idx >= target_total:
            break
        _sync_if_cuda(actual_device)
        t0 = time.perf_counter()
        det = detector(frame) if mode == "detect" else track(detector, frame)
        _sync_if_cuda(actual_device)
        dt = time.perf_counter() - t0
        if idx < warmup_frames:
            continue
        latencies_s.append(dt)
        for cls, cnt in _count_by_class(det).items():
            class_totals[cls] += cnt

    if not latencies_s:
        raise ValueError(f"Không đo được frame nào trên {video_path} (warmup={warmup_frames})")

    fps, mean_ms, p95_ms = summarize_latencies(latencies_s)
    n = len(latencies_s)
    weights_path = Path(weights)
    weights_mb = round(weights_path.stat().st_size / (1024 * 1024), 2) if weights_path.is_file() else 0.0
    total_det = sum(class_totals.values())

    return BenchmarkRow(
        device=actual_device,
        hardware=hw,
        mode=mode,
        model=model_label,
        weights_mb=weights_mb,
        clip=clip_name,
        imgsz=cfg_base.imgsz,
        warmup_frames=warmup_frames,
        measured_frames=n,
        fps=fps,
        latency_mean_ms=mean_ms,
        latency_p95_ms=p95_ms,
        avg_det_per_frame=round(total_det / n, 2),
        avg_motorcycle=round(class_totals["motorcycle"] / n, 2),
        avg_car=round(class_totals["car"] / n, 2),
        avg_bus=round(class_totals["bus"] / n, 2),
        avg_truck=round(class_totals["truck"] / n, 2),
    )


def merge_benchmark_csv(out_path: Path, new_df: pd.DataFrame) -> pd.DataFrame:
    """Gộp kết quả mới vào CSV hiện có (giữ nguyên dòng của device/mode/model khác)."""
    new_df = new_df.reindex(columns=list(BENCHMARK_COLUMNS))
    if out_path.is_file():
        old_df = pd.read_csv(out_path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df.copy()
    combined = combined.drop_duplicates(subset=MERGE_KEYS, keep="last")
    combined = combined.sort_values(["device", "mode", "clip", "model"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False, encoding="utf-8")
    return combined


def _draw_panel(frame: np.ndarray, label: str, det: sv.Detections, tile_size: tuple[int, int]) -> np.ndarray:
    canvas = frame.copy()
    counts = _count_by_class(det)
    total = sum(counts.values())
    if len(det) > 0 and det.xyxy is not None:
        class_ids = det.class_id if det.class_id is not None else np.zeros(len(det), dtype=int)
        for box, cid in zip(det.xyxy, class_ids, strict=False):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            idx = int(cid)
            color = CLASS_COLORS_BGR.get(idx, (0, 255, 255))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            short = SHORT_LABELS.get(CLASSES[idx], str(idx)) if 0 <= idx < len(CLASSES) else str(idx)
            cv2.putText(canvas, short, (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    resized = cv2.resize(canvas, tile_size, interpolation=cv2.INTER_AREA)
    banner = (
        f"{label} | total={total} "
        f"(mc={counts['motorcycle']}, car={counts['car']}, bus={counts['bus']}, trk={counts['truck']})"
    )
    cv2.rectangle(resized, (0, 0), (tile_size[0], 32), (20, 24, 31), -1)
    cv2.putText(resized, banner, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 230, 80), 1, cv2.LINE_AA)
    return resized


def render_comparison_grid(
    frame: np.ndarray,
    named_detections: list[tuple[str, sv.Detections]],
    out_path: Path,
    tile_size: tuple[int, int] = (640, 360),
) -> Path:
    """Ghép ảnh đối chiếu các model theo lưới 2×2 (mỗi ô 640×360 -> tổng 1280×720)."""
    if not named_detections:
        raise ValueError("named_detections rỗng")
    panels = [_draw_panel(frame, name, det, tile_size) for name, det in named_detections]
    cols = 2
    rows = (len(panels) + cols - 1) // cols
    tw, th = tile_size
    grid = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for idx, panel in enumerate(panels):
        r, c = divmod(idx, cols)
        grid[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = panel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    return out_path


def _read_specific_frame(video_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Không mở được video: {video_path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Không đọc được frame {frame_idx} từ {video_path}")
        return frame
    finally:
        cap.release()


def export_visual_comparisons(
    video_path: Path,
    models: list[tuple[str, str]],
    frame_indices: list[int],
    cfg_base: ModelCfg,
    device: str,
    visual_dir: Path,
) -> list[Path]:
    """Chạy detect cho từng model trên các frame chỉ định và lưu ảnh lưới 2×2."""
    if not frame_indices:
        return []
    frames = {idx: _read_specific_frame(video_path, idx) for idx in frame_indices}
    by_frame: dict[int, list[tuple[str, sv.Detections]]] = {idx: [] for idx in frame_indices}
    for label, weights in models:
        detector = Detector(replace(cfg_base, weights=weights))
        detector.options["device"] = device
        for idx in frame_indices:
            by_frame[idx].append((label, detector(frames[idx])))
    written: list[Path] = []
    for idx in frame_indices:
        out_path = visual_dir / f"compare_frame_{idx}.png"
        written.append(render_comparison_grid(frames[idx], by_frame[idx], out_path))
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Đo tốc độ và so sánh kích thước model YOLO11 (ITS-25)")
    ap.add_argument("--config", default=str(CONFIGS_DIR / "cctv_dl_dinhtienhoang.json"))
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--modes", nargs="+", default=list(DEFAULT_MODES))
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--visual-frames", nargs="*", type=int, default=[])
    ap.add_argument("--visual-dir", default=str(DEFAULT_VISUAL_DIR))
    args = ap.parse_args()

    cfg_path = Path(args.config)
    clip_cfg = load_config(cfg_path)
    video_path = ROOT / clip_cfg.video
    clip_name = cfg_path.stem
    cfg_base = replace(clip_cfg.model, imgsz=args.imgsz) if args.imgsz else clip_cfg.model
    device = resolve_device(args.device)
    hardware = detect_hardware(device)
    models = [resolve_weights(spec) for spec in args.models]

    print(f"Benchmark ITS-25 | clip={clip_name} | device={device} ({hardware}) | imgsz={cfg_base.imgsz}")
    rows: list[dict] = []
    for mode in args.modes:
        for label, weights in models:
            print(f"  -> mode={mode:<6} model={label:<20} (warmup={args.warmup}, frames={args.frames})", flush=True)
            row = benchmark_model(
                video_path,
                label,
                weights,
                cfg_base=cfg_base,
                clip_name=clip_name,
                mode=mode,
                warmup_frames=args.warmup,
                max_frames=args.frames,
                device=device,
                hardware=hardware,
            )
            print(
                f"     FPS={row.fps:.2f} | mean={row.latency_mean_ms:.2f}ms | p95={row.latency_p95_ms:.2f}ms | "
                f"avg_det={row.avg_det_per_frame:.2f} (mc={row.avg_motorcycle:.2f}, car={row.avg_car:.2f})",
                flush=True,
            )
            rows.append(asdict(row))

    out_path = Path(args.out)
    merged = merge_benchmark_csv(out_path, pd.DataFrame(rows))
    print(f"\nĐã lưu {out_path} ({len(merged)} dòng).")

    if args.visual_frames:
        imgs = export_visual_comparisons(
            video_path, models, args.visual_frames, cfg_base, device, Path(args.visual_dir)
        )
        for img_path in imgs:
            print(f"Đã xuất ảnh đối chiếu: {img_path}")


if __name__ == "__main__":
    main()
