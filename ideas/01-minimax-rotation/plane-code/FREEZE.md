# V8 · Khóa trước khi thử, 18/12/2026

Giả thuyết. Nếu m ≤ 4 và cond ≤ 4 thì có một vector chỉ dùng hai trục với Rayleigh quotient bằng trung bình nhân trị riêng. Lặp trên Schur complement cho bộ mã plane. Địa chỉ ba mặt phẳng cần 3+2+0 bit. Các bit còn lại chia đều cho ba góc modulo pi. Bản chính chọn mặt phẳng cho pivot gần mục tiêu nhất sau làm tròn góc, không dùng target sau calibration.

1. Kiểm trace, determinant, bracket, giải mã, trực giao, cả trường hợp phổ trùng và ma trận vô hướng. Dùng dấu biên, phổ đều log, cơ sở Haar ở chiều 2–4 và phản ví dụ cond lớn. Tolerance 1e-8. Điều kiện toán phải chứng minh độc lập với mô phỏng.
2. Dùng lại nguyên control.json, seed, thứ tự sinh S và X của V7.2. Chỉ đo bộ mã mới. Chính tại 32 bit, full d=4, K=4, thắng Givens đã refine và pivot V7.2 trên > 64/128 target biết covariance, trung vị thấp hơn từng baseline. Báo cả 44, 56, 68 và n=256. Đếm hòa nếu chênh lệch tuyệt đối ≤ 1e-13. Không chọn pivot theo test.
3. Với cùng activation và byte V7.3 chỉ chạy codec plane mới. Kiểm decoder độc lập, W3 và W4 absmax, step dither chung và cận chặt. Báo MSE trên 6 lớp, không gộp các bit. Dự đoán chưa thắng ổn định vì chỉ có 512 token và lưới hữu hạn. Nếu absmax yếu, thử biến thể được tách nhãn, chọn một trong các chỉ mục hợp lệ theo lỗi trọng số trên calibration. Không truyền thêm bit hoặc seed ngoài header cũ. Không sửa endpoint.
4. PASS kỹ thuật khi kiểm hết bất biến và byte, PARTIAL khi chỉ đạt vùng biết covariance, NOT YET nếu giới hạn số học. FAIL khoa học chỉ sau kiểm lại mã và setup khác theo RULES.
