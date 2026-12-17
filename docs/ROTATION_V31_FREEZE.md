# V3.1 · kiểm bổ sung sau V3

Trên V3, đối chứng Procrustes full có median gain so matched nhỉnh hơn full ridge. Do đó cần so block16 với Procrustes block16 tại cùng chi phí lưu. Chạy lại chỉ phần chuẩn bị chung của matched, khóa giá trị MSE khớp V3 rồi chấm Procrustes block16 và bản block16 có hệ số quay, scale lưu ở FP16. Phân biệt định dạng lưu với precision tính. Không thay endpoint V3.

Dự đoán chênh lệch MSE giữa polar ridge và Procrustes block16 nhỏ, không nhận ưu thế nếu median giảm dưới 1% trên bất kỳ corpus nào hoặc số trận thắng dưới 48/72 mỗi corpus. Giữ điều kiện V3 với bản lưu FP16. Chấm PPL Procrustes full và block16 cùng giao thức V3. Không tuning.
