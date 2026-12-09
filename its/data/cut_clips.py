"""ITS-13 | TV1 (kèm tải nguồn của ITS-11, ITS-12)
Cắt đoạn video bằng ffmpeg, đồng bộ fps và độ phân giải, lưu vào data/clips/.

Cắt 1 video có sẵn:
    python -m its.data.cut_clips --src data/raw/videos/a.mp4 --start 00:01:00 --duration 300 --out data/clips/a.mp4
Tạo lại toàn bộ clip từ bảng nguồn (tự tải Google Drive / YouTube rồi cắt):
    python -m its.data.cut_clips --sources data/metadata/sources.csv [--clip drone_vongxoay]
Cần ffmpeg trong PATH (Colab có sẵn; Windows: winget install Gyan.FFmpeg).
"""

import argparse
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

from its.paths import CLIPS_DIR, RAW_VIDEOS_DIR

DEFAULT_FPS = 30
DEFAULT_WIDTH = 1280


def to_seconds(t: str) -> float:
    """'01:30' hoặc '00:01:30' hoặc '90' -> 90.0"""
    secs = 0.0
    for part in str(t).strip().split(":"):
        secs = secs * 60 + float(part)
    return secs


def ffmpeg_cmd(src: Path, out: Path, start: str = "0", duration: float | None = None,
               fps: float = DEFAULT_FPS, width: int = DEFAULT_WIDTH) -> list[str]:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(to_seconds(start)), "-i", str(src)]
    if duration:
        cmd += ["-t", str(duration)]
    # scale=W:-2 giữ tỉ lệ khung, chiều cao chẵn cho H.264; bỏ âm thanh
    cmd += ["-vf", f"fps={fps},scale={width}:-2", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-an", str(out)]
    return cmd


def cut(src: Path, out: Path, start: str = "0", duration: float | None = None,
        fps: float = DEFAULT_FPS, width: int = DEFAULT_WIDTH) -> Path:
    if shutil.which("ffmpeg") is None:
        sys.exit("Không tìm thấy ffmpeg trong PATH.")
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(ffmpeg_cmd(src, out, start, duration, fps, width), check=True)
    return out


def drive_id(url: str) -> str | None:
    m = re.search(r"(?:/d/|id=)([-\w]{25,})", url)
    return m.group(1) if m else None


def download(row: dict) -> tuple[Path, str]:
    """Tải nguồn của 1 dòng sources.csv về data/raw/videos/. Trả về (file, mốc bắt đầu cần cắt)."""
    url, clip = row["url_or_path"], row["clip"]
    RAW_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    if fid := drive_id(url):
        import gdown

        dst = RAW_VIDEOS_DIR / f"{clip}_src.mp4"
        if not dst.exists():
            gdown.download(id=fid, output=str(dst), quiet=False)
        return dst, row["start"]
    if "youtu" in url:
        # Chỉ tải đúng đoạn cần (--download-sections) để không phải tải cả video dài
        dst = RAW_VIDEOS_DIR / f"{clip}_src.mp4"
        if not dst.exists():
            s = to_seconds(row["start"])
            cmd = [sys.executable, "-m", "yt_dlp", "-f", "bv*[height<=1080][ext=mp4]/bv*[height<=1080]",
                   "--download-sections", f"*{s}-{s + float(row['duration_s'])}", "--force-keyframes-at-cuts",
                   "--remux-video", "mp4", "-o", str(dst), url]
            if shutil.which("node"):
                cmd[3:3] = ["--js-runtimes", "node"]
            subprocess.run(cmd, check=True)
        return dst, "0"
    return Path(url), row["start"]


def from_sources(csv_path: Path, only: str | None = None) -> None:
    with open(csv_path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if not only or r["clip"] == only]
    if not rows:
        sys.exit(f"Không có clip nào trong {csv_path}" + (f" tên '{only}'" if only else ""))
    for row in rows:
        out = CLIPS_DIR / f"{row['clip']}.mp4"
        if out.exists():
            print(f"bỏ qua {out.name} (đã có)")
            continue
        src, start = download(row)
        width = int(row["resolution"].split("x")[0]) if row.get("resolution") else DEFAULT_WIDTH
        cut(src, out, start, float(row["duration_s"]), float(row.get("fps") or DEFAULT_FPS), width)
        print(f"xong {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", type=Path, help="Bảng nguồn CSV: tải và cắt mọi clip trong bảng")
    ap.add_argument("--clip", help="Chỉ làm 1 clip trong bảng nguồn")
    ap.add_argument("--src", type=Path, help="Video đầu vào (khi cắt lẻ)")
    ap.add_argument("--out", type=Path, help="File clip đầu ra (khi cắt lẻ)")
    ap.add_argument("--start", default="0", help="Mốc bắt đầu, vd 00:01:00 hoặc 60")
    ap.add_argument("--duration", type=float, help="Số giây cần cắt; bỏ trống = tới hết video")
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS)
    ap.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    a = ap.parse_args()
    if a.sources:
        from_sources(a.sources, a.clip)
    elif a.src and a.out:
        cut(a.src, a.out, a.start, a.duration, a.fps, a.width)
    else:
        ap.error("cần --sources, hoặc cả --src và --out")


if __name__ == "__main__":
    main()
