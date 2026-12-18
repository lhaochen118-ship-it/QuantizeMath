# V7.2 · Đối chứng cùng bit sau khi xem V7.1

Cố định full block d=4, K=K0=4, 128 ma trận có phổ geomspace và cơ sở Haar mới. So cùng ngân sách địa chỉ B=32,44,56,68 bit. Pivots tính đủ 23 bit overhead và 3h bit nhị phân. Baseline GMD full precision của repo, mã hóa bằng 6 góc Givens, chia đều B bit (có phần dư), góc modulo pi nhờ đổi dấu hàng miễn phí. Thêm phiên bản thử ±1 mức cho mỗi góc trong 2 sweep để giảm trace thực sau mã hóa. Không dùng target ngoài proxy để chỉnh mã. Tất cả đều giải lại feedback tại rotation đã giải mã. Kiểm điều kiện trực giao và đối chiếu số bit từ bitstream.

Giả thuyết là median excess của mã pivot giảm nhanh hơn theo B khi biết target, thắng trên 50% trước Givens đã tinh chỉnh tại B=68. Ở B=32 có thể thua do overhead. Kiểm bổ sung cùng dữ liệu khi chỉ có n=256 Gaussian, dùng projection cond≤4 chung. Dự đoán lợi ích giảm ở n hữu hạn. Không nhận bất cứ so sánh nào là PPL hoặc số byte của trọng số lượng tử. Ghi mọi cấu hình.
