# QuantizeMath

Đọc [quy tắc dự án](docs/RULES.md) và [mục lục ý tưởng](ideas/README.md) trước khi phát triển. Khi có ý tưởng mới, tạo ngay một thư mục có README.md tiếng Việt theo [mẫu](ideas/TEMPLATE.md), thêm vào mục lục và liên kết từ hướng cha. Áp dụng cả cho biến thể có giả thuyết riêng, kết quả âm và ý tưởng chưa chạy. Ghi công thức, cách suy luận và đoạn bàn giao đủ cho một phiên mới.

Kiểm toán dữ liệu hiện có trước khi chạy. Chốt dự đoán, đối chứng và tiêu chí trong FREEZE.md trước khi mở kết quả mới. Không chạy lại benchmark hợp lệ. Trước khi đẩy thay đổi, chạy `python experiments/ideas_check.py`, các audit liên quan và kiểm tra diff. Giữ dữ liệu thô, không ghi thông tin xác thực vào repo. Giao kết quả qua GitHub.
