"""Bảng theo dõi từng nhánh đường. Chạy từ gốc bằng python -m streamlit run app/dashboard.py."""

import pandas as pd
import streamlit as st

from its.classes import CLASS_NAMES_VI, CLASSES
from its.config import load_config
from its.evaluation.evaluate import evaluate
from its.paths import CONFIGS_DIR, EVAL_DIR, OUTPUTS_DIR

CAMERAS = {
    "cctv_dl_dinhtienhoang_pm": "Đinh Tiên Hoàng · Chiều",
    "cctv_dl_dinhtienhoang": "Đinh Tiên Hoàng · Sáng",
    "cctv_dl_phanhuychu": "Phan Huy Chú",
    "cctv_dl_ymoan": "Y Moan",
}


def display(clip):
    folder = OUTPUTS_DIR / clip
    config = CONFIGS_DIR / f"{clip}.json"
    cfg = load_config(config)
    st.title(CAMERAS[clip])
    st.caption("ĐẮK LẮK   /   Nhánh gần camera   ·   L1 hai chiều   ·   Một cửa sổ đo 60 giây")
    if not all((folder / name).is_file() for name in ("summary.csv", "events.csv", "loops.csv")):
        st.info("Chưa có đủ kết quả cho clip này. Dùng lệnh dưới đây để xử lý video.")
        st.code(f"python -m its.inference.pipeline --config configs/clips/{clip}.json "
                "--weights models/yolo11n_vn_best.pt")
        return
    summary = pd.read_csv(folder / "summary.csv")
    events = pd.read_csv(folder / "events.csv")
    incoming = int((events.direction == "in").sum())
    metrics = st.columns(4)
    metrics[0].metric("Tổng lượt qua L1", len(events))
    metrics[1].metric("IN · đi lên", incoming)
    metrics[2].metric("OUT · đi xuống", len(events) - incoming)
    metrics[3].metric("Tổng PCU", f"{summary.flow_pcu.sum():.1f}")
    trend, footage, audit = st.tabs(["Diễn biến", "Video và từng lượt xe", "Đối chiếu và tải dữ liệu"])
    with trend:
        by_minute = summary.set_index("window_start_s")
        by_minute.index = pd.Index(by_minute.index.astype(int) // 60 + 1, name="Phút")
        left, right = st.columns(2)
        left.subheader("Lượt xe theo loại")
        left.bar_chart(by_minute[list(CLASSES)].rename(columns=CLASS_NAMES_VI), stack=True)
        right.subheader("Độ chiếm dụng hai vòng (%)")
        right.line_chart(by_minute.occupancy_pct.rename("Trung bình hai vòng"), color="#00897B")
        st.dataframe(by_minute.rename(columns={**CLASS_NAMES_VI, "flow_total": "Lượt xe",
                     "flow_pcu": "PCU", "occupancy_pct": "Chiếm dụng (%)", "level": "Mức ước tính"}))
        st.caption("Các ngưỡng " + " / ".join(f"{v}%" for v in cfg.level_thresholds)
                   + " chỉ áp dụng cho vùng đo. Xe chờ đèn đỏ cũng có thể làm tăng độ chiếm dụng.")
    with footage:
        video = folder / "web.mp4"
        if video.exists() and video.stat().st_mtime >= (folder / "summary.csv").stat().st_mtime:
            st.video(str(video))
        elif (folder / "annotated.mp4").exists():
            st.info("Mở annotated.mp4 bằng trình phát video hoặc chuyển sang H.264 để xem tại đây.")
            st.code(f"ffmpeg -i outputs/{clip}/annotated.mp4 -c:v libx264 -movflags +faststart outputs/{clip}/web.mp4")
        direction = st.radio("Hướng qua vạch", ["Cả hai", "in", "out"], horizontal=True)
        rows = events if direction == "Cả hai" else events[events.direction == direction]
        st.dataframe(rows.assign(cls=rows.cls.map(CLASS_NAMES_VI)), hide_index=True)
    with audit:
        gt = EVAL_DIR / clip
        if (gt / "counts_ground_truth.csv").is_file():
            try:
                scores = evaluate(folder, gt, cfg.window_s)
                st.subheader("So với những phút đã đếm tay")
                st.dataframe(scores["counts"], hide_index=True)
                if scores["occupancy"] is not None:
                    st.dataframe(scores["occupancy"], hide_index=True)
            except (ValueError, KeyError, TypeError) as exc:
                st.error(f"Kiểm tra dữ liệu đếm tay. {exc}")
        else:
            st.warning("Chưa có số đếm tay. Chưa thể kết luận độ chính xác.")
            st.code(f"data/evaluation/{clip}/counts_ground_truth.csv")
        for col, name in zip(st.columns(3), ("summary", "events", "loops"), strict=True):
            col.download_button(f"Tải {name}.csv", (folder / f"{name}.csv").read_bytes(),
                                f"{clip}_{name}.csv", "text/csv")


st.set_page_config(page_title="ITS · Đắk Lắk", layout="wide")
st.sidebar.header("Lưu lượng giao thông")
display(st.sidebar.selectbox("Camera và thời điểm", list(CAMERAS), format_func=CAMERAS.get))
