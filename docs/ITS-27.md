# ITS-27 · Kiểm tra đếm hai chiều

So sánh bộ đếm tại `acebaae` và bản ITS-27 bằng cùng chuỗi phát hiện sau ByteTrack và lọc ROI.
Dùng `yolo11n_vn_best.pt`, cấu hình từng clip trong `configs/clips`, 30 fps.
Mỗi bộ đếm khởi tạo lại khi đổi video. Dữ liệu dưới đây là kết quả máy, chưa có Ground Truth.

| Clip | Frame | Cũ | Mới | IN | OUT | Cặp ID được nối |
|---|---:|---:|---:|---:|---:|---:|
| Đinh Tiên Hoàng sáng | 7.200 | 131 | 129 | 78 | 51 | 2 |
| Đinh Tiên Hoàng chiều | 14.400 | 298 | 297 | 130 | 167 | 3 |
| Phan Huy Chú | 9.000 | 67 | 67 | 31 | 36 | 1 |
| Y Moan | 7.200 | 109 | 109 | 60 | 49 | 0 |
| Tổng | 37.800 | 605 | 602 | 299 | 303 | 6 |

## Các lượt cần đối chiếu bằng mắt

- Đinh Tiên Hoàng sáng, frame 4389 và 6897. Hai lượt IN cũ bị loại khi khung xe thu ngắn đột ngột. Cần xem cả đoạn trước và sau để đánh giá có bỏ sót lượt thật hay không.
- Đinh Tiên Hoàng chiều, frame 10202. Xe hai bên đoạn cắt cảnh khác nhau nhưng cùng ID 7020. Bộ đếm mới loại lượt OUT tại điểm nối.
- Phan Huy Chú, ID 506. Lượt IN chuyển từ frame 4196 sang 4204, vẫn trong cùng phút.
- Sáu cặp ID được nối là dự đoán theo hình học. Chưa có nhãn ID để khẳng định cả sáu là cùng xe.
- Không thấy lượt quay lại được xác nhận trong bốn clip. Kiểm tra quy tắc này bằng quỹ đạo giả.

## Cách kiểm tra lại

1. Chạy `python -m pytest tests/test_counting.py -v`. Kiểm tra xe đi xuống, lên, xuống cho đúng một OUT và một IN, xe rung hoặc chỉ chạm vạch không tạo lượt ngược, hai xe sát nhau không bị ghép tùy ý.
2. Chạy pipeline như README cho từng phiên bản, cùng clip và weights, dùng `--out` riêng. Đối chiếu `events.csv` theo frame, ID, vạch và hướng. ID có thể thay đổi khi chạy lại tracker.
3. Không dùng ràng buộc duy nhất theo cặp ID và vạch của bản cũ. Kiểm tra trùng theo bộ ba `track_id, line_id, direction`.
4. Khi có dữ liệu đếm tay theo quy tắc mới, so sánh trên đúng các phút được gán nhãn. Không suy ra độ chính xác từ chênh lệch tổng lượt.
