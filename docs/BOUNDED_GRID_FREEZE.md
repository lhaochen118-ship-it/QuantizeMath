# V5.1 · thăm dò sau V5

Đã xem V5, phép co phổ ở rel=1 làm tăng lỗi hữu hạn. Kiểm một cách thay cơ chế, chứng chỉ trên chênh lỗi thật, không chuyển bảo đảm dither sang INT. Không thay endpoint V5.

Dùng payload V4.1 đã lưu và xác minh hash, 6 layer, offset 8192, 3/4 bit. Giữ nguyên rotation, scale, số byte. Từ cùng mã gốc, hai sweep tọa độ giảm dần cho từng rel 0.1, 0.3, 1. So bốn cách ghép hàng cùng định dạng.

- strong = chỉ rel 1. Đối chứng chi phí tìm kiếm bằng nhau cho hai quy tắc tiếp theo là nominal = hàng có loss thấp nhất ở rel 0.1 kể cả gốc.
- endpoints = như nominal nhưng yêu cầu không tăng ở cả hai đầu 0.01 và 1 so với gốc.
- robust = như endpoints nhưng yêu cầu cho cả nón cond tương đối ≤ 1.02 quanh mỗi đầu. Đây là endpoint chính V5.1.

Dự đoán robust giảm trung vị ít nhất 0.5% so với sign và thắng ≥ 8/12 mỗi sách. Kiểm thêm robust so với strong và nominal, chỉ kết luận lợi ích riêng của chứng chỉ nếu thắng ≥ 8/12 và trung vị dương trên cả hai sách trước từng đối chứng. PPL thăm dò cần ≥ 3/4 so với sign. Đo cùng mẫu V4, dùng lại toàn bộ số sign đã lưu. Đánh dấu PARTIAL nếu chỉ tốt hơn sign. Không xem đây là holdout mới. Chứng chỉ số học bắt buộc trên payload sau giải mã với sai số ≤ 1e-9 lần trace loss gốc. Báo cả tỷ lệ hàng đổi. Không chọn lại siêu tham số theo test.
