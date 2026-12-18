# V6 · Chốt trước khi xem số

Hướng 1. Câu hỏi là có thể lượng tử hóa khi calibration có norm từng token không đáng tin nhưng hướng vẫn hữu ích hay không. Giữ nguyên V5. Không dùng dữ liệu test để chọn tham số.

## Lý thuyết

- Với hàng iid có hướng angular central Gaussian (ACG), bán kính dương độc lập trước biến đổi tuyến tính, dự đoán minimax bằng thí nghiệm chỉ có hướng tại mọi n, kể cả khi đòi moment hai hữu hạn. So với kết quả B1 có khối lượng tại 0.
- Dự đoán hệ số bậc nhất khi d, K cố định bằng (d+2)/d lần B3, mọi partition. Kiểm expansion loss, covariance score, nghiệm số và mô phỏng trên ba partition. Ngưỡng cho hệ số mô phỏng là 5 SE cộng 5% hệ số, không thay ngưỡng gốc.
- Kiểm bất biến theo phép nhân từng hàng, singular Gram, đối chiếu GPTQ từng cột với bản tính nhanh, payload giải mã chính xác và cùng số byte, đối chiếu nhân quả prefix và GQA.

## Kiểm tra ngoài mô hình toán học

SmolLM2-135M, BF16 đọc chính xác rồi FP64, 30 lớp, cả q/k/v/o/gate/up/down, giữ nguyên embedding, lm_head và norm. W3 và W4 absmax đối xứng nhóm 128 cột (nhóm cuối có thể ngắn), scale FP16, feedback GPTQ xuyên nhóm thứ tự tăng, một lượt, không act-order, không refit. Cùng teacher input. Không điều chỉnh clipping riêng cho phương pháp mới. Chấm PPL sau giải mã toàn bộ. 512 token calibration từ Pride and Prejudice offset 16384, mỗi test 1024 token từ WikiText-2 test và Tiny Shakespeare offset 4096 theo tokenizer mới, không thêm BOS, chuỗi 128. Các chuỗi không phải mẫu iid. Đây là kiểm tra chuyển kiến trúc.

- Đối chứng Gram gốc, damping trace 0.01, 0.1 và 1. Dùng 0.1 làm đối chứng ghép cặp chính.
- signCov chuẩn hóa norm từng hàng, sqrtCov chia mỗi hàng cho căn norm, và Tyler2 gồm signCov rồi hai lần cập nhật Tyler có ridge 0.1. Cả ba dùng damping cuối 0.1. signCov là spatial sign, không liên quan đến bit dấu V4.
- Chính là Tyler2. Đạt về PPL tự nhiên nếu thắng Gram 0.1 ít nhất 3/4 cặp bit × corpus và trung bình delta NLL âm. Báo cả so sánh với từng damping khác, không chọn baseline yếu nhất. Chỉ kết luận ổn định trước damping mạnh nếu cũng đạt trước Gram 1.
- Stress phụ ở W3. Nhân norm mỗi token số 0,32,... của từng đầu vào calibration với 32, không làm thay đổi teacher forward, giữ nguyên test. Dự đoán hai quy tắc chỉ dùng hướng giữ nguyên payload, Gram 0.1 tệ hơn Tyler2 trên cả hai sách. Thí nghiệm này cô lập độ nhạy, không xem như hiệu quả tự nhiên. Nếu kết quả tự nhiên yếu, báo sqrtCov và từng corpus riêng.
- Lưu NLL từng chuỗi, SHA-256, bytes và lệnh chạy. Không thử lại benchmark V1–V5. Chỉ kết luận FAIL sau khi kiểm tra implementation và phương án thay thế.
