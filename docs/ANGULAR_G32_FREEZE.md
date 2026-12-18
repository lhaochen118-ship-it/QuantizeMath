# V6.1 · Chốt sau khi xem V6

PPL W3 nhóm 128 còn rất cao. Kiểm xem lợi ích khi dùng hướng có còn khi lưới mạnh hơn, đổi cả calibration lẫn test. Không nhập vào kết quả V6.

- SmolLM2-135M và Qwen2.5-0.5B base. Calibration Pride and Prejudice offset 32768, 512 token. Test Alice và Frankenstein offset 24576 theo tokenizer tương ứng, mỗi sách 1024 token, chia chuỗi 128. Không thêm BOS. Không dùng test để chọn layer, scale hay tham số.
- W3 là chính vì đây là trường hợp yếu ở V6. Cả hai checkpoint dùng raw10 (rel=0.1), raw100 (rel=1), Tyler2 (rel=0.1). Trên SmolLM2 thêm sqrtCov và W4 cho cả bốn. Cùng mọi ma trận trong các block, giữ nguyên bias và norm. Dự đoán Tyler2 giảm NLL trung bình so với raw10 trên mỗi model ở W3 và thắng ít nhất 3/4 cặp W3 qua hai sách và hai model. So riêng trước raw100. W4 thăm dò. Giữ mọi kết quả âm.
- Mã bất đối xứng theo nhóm 32, zero point nguyên 1 byte, scale FP16, thử 5 hệ số 0.80, 0.90, 0.95, 1.00, 1.05 nhân range rồi chọn theo lỗi trọng số sau rounding. Cùng scale và zero point giữa mọi phương pháp đối chứng trong một cell. Full feedback không cắt tại biên nhóm. Cắt tile chỉ để tính nhanh. Kiểm đối chiếu công thức nghịch đảo kích thước nhỏ và decoder độc lập.
- Nếu kết quả nhạy với dữ liệu, đánh dấu PARTIAL. Không so tuyệt đối PPL giữa tokenizer, corpus hoặc thay đổi đồng thời nhiều yếu tố. Tổng hợp dùng delta NLL từng chuỗi. Không coi cặp là những lần lặp huấn luyện độc lập.
