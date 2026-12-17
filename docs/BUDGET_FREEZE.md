# V4 · 17/12/2026 · chốt trước khi chạy

Pythia-31M, sáu MLP up [1024,256], calibration Pride and Prejudice tại offset token 8192,32768,65536, n=512, đánh giá 1024 token tại 8192 trên Alice và Frankenstein. Chuỗi riêng 128 token. 3 và 4 bit. So MSE teacher trước GELU ở 36 cell/corpus. PPL thay đồng thời 6 up tại offset calibration đầu tiên, 4 cặp. FP64 CPU. Không chấm lại V3.

- Chuyển mô hình. Lặp phương pháp block16 khởi tạo I, 6 bước sau 4 sweep và refit, rel 1, so matched 1 scale. Dự đoán giảm trung vị ít nhất 1%, thắng ít nhất 24/36 trên mỗi sách.
- Ngân sách chính. So một scale và 16 khối 16×16 FP16 với không quay 5 scale FP16 mỗi hàng (chia đều nhất có thể). Dự đoán nhiều scale sẽ tốt hơn.
- Kiểm phương án nhẹ hơn. Quay dạng Cayley lưu 120 hệ số skew INT8 và 4 scale FP16 mỗi khối, đổi đúng một scale/hàng. So 1+quay với 2 scale, 4+quay với 5 scale. Dự đoán 4+quay có khả năng cạnh tranh cao nhất. Ngưỡng thắng MSE như trên, PPL tốt hơn đối chứng ít nhất 3/4. Không tuyên bố độc lập các cell. Mọi so sánh cùng byte phải giải mã từ payload thật, có cùng header. Không đổi ngưỡng. Tách positive transfer và ưu thế cùng byte.
