# V6.2 · Chốt sau G32 Smol, trước điểm G32 Qwen

Mục tiêu là xác định lợi ích riêng của hai cập nhật Tyler và kiểm tra độ nhạy với damping GPTQ mặc định. Không thay các endpoint V6, V6.1. Chỉ thêm W3 G32. Dùng lại activation calibration, scale, zero point nguyên và bytes gốc V6.1. Không chấm lại một cặp model × test × phương pháp nào đã có.

1. Thêm signCov rel=0.1 và raw01 rel=0.01 trên Alice và Frankenstein V6.1 của cả hai model. Dự đoán Tyler2 giảm delta NLL trung bình so với signCov nhưng lợi ích nhỏ hơn bước chuẩn hóa đầu. Chỉ xem hai cập nhật là cần thiết nếu thắng ≥3/4 và delta trung bình âm trên từng model.
2. Kiểm tra trên cửa sổ WikiText-2 test khác, offset 32768, 2048 token, 8 chuỗi dài 256. Dùng nguyên payload W3 G32 từ calibration Pride and Prejudice. Đối chiếu raw10, signCov và Tyler2, không dùng test để lựa chọn siêu tham số. Dự đoán Tyler2 thắng raw10 trên từng model. Báo trung bình NLL và chênh lệch theo chuỗi. Đây là kiểm tra độ nhạy theo đoạn văn và độ dài, không phải toàn bộ WikiText. Không đưa vào lựa chọn sau khi xem kết quả V6.1.
3. Kiểm đối chứng factor, activation và phép giải mã. Dùng lại NLL đã lưu, kiểm lại hash của các payload cũ trước khi chấm cửa sổ mới. Không gộp so sánh qua tokenizer. Nếu lợi ích chủ yếu do chuẩn hóa thì ghi rõ, không nhận đó là chứng minh cho tối ưu Tyler.
