# Thử thêm V9.2 sau khi biết kết quả kiểm cùng cơ sở

R thua nhẹ J ở Qwen Alice, thắng ba cặp sách còn lại nhưng trung vị sát ngưỡng. Giữ nguyên cả hai payload, không sửa tham số. Chuyển sang hai tiểu thuyết chưa dùng, đoạn 256 token thay cho 128 trên sách cũ. Lấy Project Gutenberg từ https://www.gutenberg.org/cache/epub/ID/pgID.txt theo byte đúng dưới đây.

- 2701 Moby Dick b5e88b71a1cda068e9ab1d94344c9d932338ba6da1a66def97a1aecd9cfcc87d
- 35 The Time Machine 2892e919000e17c83e1dac51b30f4675db50536b644d7579fe8a89bb399a9bdc

Mỗi sách [16384,18432) theo từng tokenizer, tám chuỗi, không BOS. Đo R và J trên cả hai model, giữ SHA, ghi loss từng chuỗi. Dự đoán R thắng ≥3/4 với trung vị giảm PPL ≥2%. Báo leave-one-sequence-out và số chuỗi thắng. Đây là kiểm tra bổ sung sau V9.2, không gộp để đổi ngưỡng chính, không chọn lại cửa sổ.
