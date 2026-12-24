"""ITS-39 | TV2
Thí nghiệm có kiểm soát nhằm cải thiện nhận diện xe máy nhỏ: chỉ đổi 1 biến (`imgsz: 640 -> 960`)
trên cùng checkpoint `models/yolo11n_vn_best.pt` và cùng tập test 8.033 ảnh (`ITS-38`).

Hỗ trợ:
- Đánh giá mAP50, mAP50-95, Precision, Recall theo lớp giữa `base_imgsz` và `exp_imgsz`.
- Đo tốc độ (FPS, latency mean/p95) trên CPU hoặc GPU cho cả `detect` và `track` (ByteTrack).
- Xuất ảnh đối chiếu 1×2 (`640` vs `960`) để kiểm tra trực quan bằng mắt.
- Áp quy tắc quyết định giữ hay bỏ (`KEEP` / `DROP`) theo ngưỡng định lượng rõ ràng.
"""

from __future__ import annotations

import argparse
import platform
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv

from its.classes import CLASSES
from its.config import ModelCfg, load_config
from its.evaluation.detection import METRIC_COLS, per_class
from its.inference.detector import Detector
from its.inference.tracking import track
from its.inference.video import read_frames
from its.paths import CONFIGS_DIR, DATA_DIR, MODELS_DIR, OUTPUTS_DIR, ROOT

SPEED_COLUMNS = (
    "device",
    "hardware",
    "mode",
    "model",
    "imgsz",
    "clip",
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

MERGE_KEYS = ["device", "mode", "model", "imgsz", "clip"]
DEFAULT_COMPARE_OUT = DATA_DIR / "metadata" / "its39_imgsz_compare.csv"
DEFAULT_SPEED_OUT = DATA_DIR / "metadata" / "its39_speed_tradeoff.csv"
DEFAULT_VISUAL_DIR = OUTPUTS_DIR / "its39_small_moto"

CLASS_COLORS_BGR = {
    0: (0, 255, 100),   # motorcycle - xanh lá nổi bật
    1: (255, 160, 0),   # car - xanh dương
    2: (220, 80, 220),  # bus - tím
    3: (0, 140, 255),   # truck - cam
}


def compare_imgsz(
    exp_df: pd.DataFrame,
    base_df: pd.DataFrame,
    exp_imgsz: int = 960,
    base_imgsz: int = 640,
) -> pd.DataFrame:
    """Ghép 2 bảng `per_class` của cùng model ở 2 mức `imgsz`, thêm cột chênh lệch `exp - base`."""
    out = exp_df.add_suffix(f"_{exp_imgsz}").join(base_df.add_suffix(f"_{base_imgsz}"), how="outer")
    out = out.reindex([c for c in (*CLASSES, "all") if c in out.index])
    for col in METRIC_COLS:
        out[f"{col}_delta"] = out[f"{col}_{exp_imgsz}"] - out[f"{col}_{base_imgsz}"]
    return out.round(3)


def decide_keep_or_drop(
    compare_df: pd.DataFrame,
    *,
    exp_imgsz: int = 960,
    base_imgsz: int = 640,
    min_moto_recall_gain: float = 0.02,
    max_map50_drop: float = 0.005,
    gpu_track_fps: float | None = None,
    min_gpu_fps: float = 30.0,
) -> dict:
    """Đưa ra quyết định `KEEP` hoặc `DROP` dựa trên Recall xe máy, mAP50 tổng và FPS GPU."""
    moto_r_base = float(compare_df.loc["motorcycle", f"recall_{base_imgsz}"])
    moto_r_exp = float(compare_df.loc["motorcycle", f"recall_{exp_imgsz}"])
    moto_r_delta = round(moto_r_exp - moto_r_base, 3)
    moto_map50_delta = round(
        float(compare_df.loc["motorcycle", f"mAP50_{exp_imgsz}"])
        - float(compare_df.loc["motorcycle", f"mAP50_{base_imgsz}"]),
        3,
    )
    all_map50_delta = round(
        float(compare_df.loc["all", f"mAP50_{exp_imgsz}"]) - float(compare_df.loc["all", f"mAP50_{base_imgsz}"]),
        3,
    )

    recall_improved = (moto_r_delta >= min_moto_recall_gain) or (
        moto_r_base < 0.80 <= moto_r_exp and moto_r_delta > 0
    )
    overall_safe = all_map50_delta >= -max_map50_drop
    speed_ok = True if gpu_track_fps is None else float(gpu_track_fps) >= min_gpu_fps

    decision = "KEEP" if (recall_improved and overall_safe and speed_ok) else "DROP"
    reasons: list[str] = []
    if not recall_improved:
        reasons.append(f"recall xe máy chỉ đổi {moto_r_delta:+.3f} (ngưỡng +{min_moto_recall_gain:.3f})")
    if not overall_safe:
        reasons.append(f"mAP50 tổng giảm {all_map50_delta:+.3f} (vượt ngưỡng -{max_map50_drop:.3f})")
    if not speed_ok:
        reasons.append(f"GPU track FPS={gpu_track_fps:.2f} < {min_gpu_fps:.1f}")

    summary = (
        f"GIỮ imgsz={exp_imgsz}: recall xe máy {moto_r_base:.3f} -> {moto_r_exp:.3f} ({moto_r_delta:+.3f}), "
        f"mAP50 tổng {all_map50_delta:+.3f}"
        if decision == "KEEP"
        else f"BỎ imgsz={exp_imgsz}: " + "; ".join(reasons)
    )
    return {
        "decision": decision,
        "checks": {
            "recall_improved": recall_improved,
            "overall_safe": overall_safe,
            "speed_ok": speed_ok,
        },
        "metrics": {
            "moto_recall_base": round(moto_r_base, 3),
            "moto_recall_exp": round(moto_r_exp, 3),
            "moto_recall_delta": moto_r_delta,
            "moto_map50_delta": moto_map50_delta,
            "all_map50_delta": all_map50_delta,
            "gpu_track_fps": None if gpu_track_fps is None else round(float(gpu_track_fps), 2),
        },
        "summary": summary,
    }


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _detect_hardware(device: str) -> str:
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


def evaluate_test_imgsz(
    weights: Path,
    data_yaml: Path,
    *,
    base_imgsz: int = 640,
    exp_imgsz: int = 960,
    batch: int = 16,
    workers: int = 2,
    device: str = "cuda",
    out_csv: Path | None = None,
    run_dir: Path | None = None,
) -> pd.DataFrame:
    """Chấm cùng 1 checkpoint trên tập test tại 2 mức `imgsz` và trả bảng so sánh."""
    from ultralytics import YOLO

    actual_device = _resolve_device(device)
    model = YOLO(str(weights))
    project_dir = str(run_dir) if run_dir else str(OUTPUTS_DIR / "its39_val")

    tables: dict[int, pd.DataFrame] = {}
    for size in (base_imgsz, exp_imgsz):
        print(f"Đang chấm tập test tại imgsz={size} (batch={batch}, device={actual_device})...", flush=True)
        metrics = model.val(
            data=str(data_yaml),
            split="test",
            imgsz=size,
            batch=batch,
            workers=workers,
            device=actual_device,
            project=project_dir,
            name=f"test_imgsz_{size}",
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        tables[size] = per_class(metrics.box, model.names)

    comp = compare_imgsz(tables[exp_imgsz], tables[base_imgsz], exp_imgsz=exp_imgsz, base_imgsz=base_imgsz)
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        comp.to_csv(out_csv, encoding="utf-8")
    return comp


def measure_speed(
    video_path: Path,
    weights: Path,
    *,
    cfg_base: ModelCfg,
    clip_name: str,
    imgsz: int,
    mode: str = "detect",
    warmup_frames: int = 10,
    max_frames: int = 100,
    device: str = "cpu",
    hardware: str | None = None,
) -> dict:
    """Đo FPS, latency mean/p95 và detection/frame cho 1 mức `imgsz` và 1 chế độ (`detect`/`track`)."""
    if mode not in ("detect", "track"):
        raise ValueError(f"mode chỉ hỗ trợ 'detect' hoặc 'track', nhận {mode!r}")
    if warmup_frames < 0 or max_frames <= 0:
        raise ValueError("warmup_frames phải >= 0 và max_frames phải > 0")

    actual_device = _resolve_device(device)
    hw = hardware or _detect_hardware(actual_device)
    detector = Detector(replace(cfg_base, weights=str(weights), imgsz=imgsz))
    detector.options["device"] = actual_device

    latencies_s: list[float] = []
    class_totals = dict.fromkeys(CLASSES, 0)
    target_total = warmup_frames + max_frames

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
        raise ValueError(f"Không đo được frame nào trên {video_path}")

    ms = np.asarray(latencies_s, dtype=float) * 1000.0
    n = len(latencies_s)
    fps = round(n / float(sum(latencies_s)), 2)
    return {
        "device": actual_device,
        "hardware": hw,
        "mode": mode,
        "model": weights.stem,
        "imgsz": imgsz,
        "clip": clip_name,
        "warmup_frames": warmup_frames,
        "measured_frames": n,
        "fps": fps,
        "latency_mean_ms": round(float(ms.mean()), 2),
        "latency_p95_ms": round(float(np.percentile(ms, 95)), 2),
        "avg_det_per_frame": round(sum(class_totals.values()) / n, 2),
        "avg_motorcycle": round(class_totals["motorcycle"] / n, 2),
        "avg_car": round(class_totals["car"] / n, 2),
        "avg_bus": round(class_totals["bus"] / n, 2),
        "avg_truck": round(class_totals["truck"] / n, 2),
    }


def merge_speed_csv(out_path: Path, new_df: pd.DataFrame) -> pd.DataFrame:
    """Gộp kết quả tốc độ mới vào CSV hiện có, giữ nguyên các dòng của device/imgsz khác."""
    new_df = new_df.reindex(columns=list(SPEED_COLUMNS))
    if out_path.is_file():
        old_df = pd.read_csv(out_path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df.copy()
    combined = combined.drop_duplicates(subset=MERGE_KEYS, keep="last")
    combined = combined.sort_values(["device", "mode", "imgsz", "clip", "model"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False, encoding="utf-8")
    return combined


def _draw_half(frame: np.ndarray, title: str, det: sv.Detections, tile_size: tuple[int, int]) -> np.ndarray:
    canvas = frame.copy()
    counts = _count_by_class(det)
    total = sum(counts.values())
    if len(det) > 0 and det.xyxy is not None:
        cids = det.class_id if det.class_id is not None else np.zeros(len(det), dtype=int)
        for box, cid in zip(det.xyxy, cids, strict=False):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            idx = int(cid)
            color = CLASS_COLORS_BGR.get(idx, (0, 255, 255))
            thickness = 3 if idx == 0 else 2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            if idx == 0:
                cv2.putText(canvas, "mc", (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    resized = cv2.resize(canvas, tile_size, interpolation=cv2.INTER_AREA)
    cv2.rectangle(resized, (0, 0), (tile_size[0], 32), (20, 24, 31), -1)
    banner = (
        f"{title} | total={total} (mc={counts['motorcycle']}, car={counts['car']}, "
        f"bus={counts['bus']}, trk={counts['truck']})"
    )
    cv2.putText(resized, banner, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 255, 160), 1, cv2.LINE_AA)
    return resized


def render_side_by_side(
    frame: np.ndarray,
    det_base: sv.Detections,
    det_exp: sv.Detections,
    out_path: Path,
    *,
    base_imgsz: int = 640,
    exp_imgsz: int = 960,
    tile_size: tuple[int, int] = (640, 360),
) -> Path:
    """Ghép ảnh đối chiếu 1×2 (`base_imgsz` bên trái, `exp_imgsz` bên phải -> tổng 1280×360)."""
    left = _draw_half(frame, f"imgsz={base_imgsz}", det_base, tile_size)
    right = _draw_half(frame, f"imgsz={exp_imgsz}", det_exp, tile_size)
    canvas = np.hstack([left, right])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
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


def export_side_by_side(
    video_path: Path,
    weights: Path,
    frame_indices: list[int],
    cfg_base: ModelCfg,
    *,
    base_imgsz: int,
    exp_imgsz: int,
    device: str,
    visual_dir: Path,
) -> list[Path]:
    if not frame_indices:
        return []
    det_base_model = Detector(replace(cfg_base, weights=str(weights), imgsz=base_imgsz))
    det_exp_model = Detector(replace(cfg_base, weights=str(weights), imgsz=exp_imgsz))
    det_base_model.options["device"] = device
    det_exp_model.options["device"] = device

    outputs: list[Path] = []
    for idx in frame_indices:
        frame = _read_specific_frame(video_path, idx)
        out_path = visual_dir / f"compare_{base_imgsz}_vs_{exp_imgsz}_frame_{idx}.png"
        outputs.append(
            render_side_by_side(
                frame,
                det_base_model(frame),
                det_exp_model(frame),
                out_path,
                base_imgsz=base_imgsz,
                exp_imgsz=exp_imgsz,
            )
        )
    return outputs


def main() -> None:
    ap = argparse.ArgumentParser(description="Thí nghiệm ITS-39: so sánh imgsz 640 vs 960 cho xe máy nhỏ")
    ap.add_argument("--weights", default=str(MODELS_DIR / "yolo11n_vn_best.pt"))
    ap.add_argument("--base-imgsz", type=int, default=640)
    ap.add_argument("--exp-imgsz", type=int, default=960)
    ap.add_argument("--eval-data", default=None, help="Đường dẫn data.yaml để chấm tập test")
    ap.add_argument("--speed-config", default=None, help="Config clip JSON để đo tốc độ")
    ap.add_argument("--modes", nargs="+", default=["detect", "track"])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--compare-out", default=str(DEFAULT_COMPARE_OUT))
    ap.add_argument("--speed-out", default=str(DEFAULT_SPEED_OUT))
    ap.add_argument("--visual-frames", nargs="*", type=int, default=[])
    ap.add_argument("--visual-dir", default=str(DEFAULT_VISUAL_DIR))
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = ROOT / weights
    device = _resolve_device(args.device)
    hardware = _detect_hardware(device)
    print(f"ITS-39 | weights={weights.name} | device={device} ({hardware}) | {args.base_imgsz} -> {args.exp_imgsz}")

    comp_df: pd.DataFrame | None = None
    if args.eval_data:
        comp_df = evaluate_test_imgsz(
            weights,
            Path(args.eval_data),
            base_imgsz=args.base_imgsz,
            exp_imgsz=args.exp_imgsz,
            batch=args.batch,
            workers=args.workers,
            device=device,
            out_csv=Path(args.compare_out),
        )
        print("\n=== So sánh trên tập test ===")
        print(comp_df.to_string())

    gpu_track_fps: float | None = None
    if args.speed_config:
        cfg_path = Path(args.speed_config)
        if not cfg_path.is_absolute() and not cfg_path.exists():
            cfg_path = CONFIGS_DIR / cfg_path.name
        clip_cfg = load_config(cfg_path)
        video_path = ROOT / clip_cfg.video
        speed_rows: list[dict] = []
        for mode in args.modes:
            for size in (args.base_imgsz, args.exp_imgsz):
                print(
                    f"  -> speed mode={mode:<6} imgsz={size} (warmup={args.warmup}, frames={args.frames})",
                    flush=True,
                )
                row = measure_speed(
                    video_path,
                    weights,
                    cfg_base=clip_cfg.model,
                    clip_name=cfg_path.stem,
                    imgsz=size,
                    mode=mode,
                    warmup_frames=args.warmup,
                    max_frames=args.frames,
                    device=device,
                    hardware=hardware,
                )
                print(
                    f"     FPS={row['fps']:.2f} | mean={row['latency_mean_ms']:.2f}ms | "
                    f"avg_mc={row['avg_motorcycle']:.2f}",
                    flush=True,
                )
                speed_rows.append(row)
                if device.startswith("cuda") and mode == "track" and size == args.exp_imgsz:
                    gpu_track_fps = float(row["fps"])

        merged = merge_speed_csv(Path(args.speed_out), pd.DataFrame(speed_rows))
        print(f"\nĐã lưu {args.speed_out} ({len(merged)} dòng).")

        if args.visual_frames:
            imgs = export_side_by_side(
                video_path,
                weights,
                args.visual_frames,
                clip_cfg.model,
                base_imgsz=args.base_imgsz,
                exp_imgsz=args.exp_imgsz,
                device=device,
                visual_dir=Path(args.visual_dir),
            )
            for p in imgs:
                print(f"Đã xuất ảnh đối chiếu: {p}")

    if comp_df is not None:
        verdict = decide_keep_or_drop(
            comp_df,
            exp_imgsz=args.exp_imgsz,
            base_imgsz=args.base_imgsz,
            gpu_track_fps=gpu_track_fps,
        )
        print(f"\nKết luận: [{verdict['decision']}] {verdict['summary']}")


if __name__ == "__main__":
    main()
