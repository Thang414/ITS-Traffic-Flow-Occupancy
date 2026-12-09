"""ITS-54..61 | TV4 (khung, chạy pipeline, ROI) · TV3 (biểu đồ, KPI, video) · TV1 (xuất file) · TV2 (so sánh model)
Streamlit dashboard. Chỉ đọc kết quả trong outputs/<clip>/ và gọi its.inference.pipeline.run.
Lệnh: streamlit run app/dashboard.py
"""

import streamlit as st

st.set_page_config(page_title="ITS – Lưu lượng & Độ chiếm dụng", layout="wide")
st.title("ITS – Lưu lượng & Độ chiếm dụng giao thông")
st.info("Đang xây dựng – xem các task ITS-54 đến ITS-61 trên Jira.")
