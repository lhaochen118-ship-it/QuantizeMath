# V3.2 · biến thể sau kết quả full kém Procrustes về MSE

Chỉ thực hiện phép chấm mới. Khởi tạo R bằng Procrustes toàn chiều trên nghiệm matched, sau đó giữ 6 bước polar với backtracking và cùng damping. Cùng khóa V3, dùng số Procrustes đã ghi trong V3 và V3.1. Giả thuyết là điểm xuất phát tốt cho isotropic term giúp phần cập nhật tập trung vào activation. Đòi hỏi ít nhất 48/72 cell có MSE thấp hơn Procrustes và giảm median ít nhất 1% mỗi corpus. Kiểm PPL với cùng 4 cặp, kỳ vọng có ích trên ít nhất 3 cặp. Không thay endpoint của block16. Đây là thăm dò sau khi đã nhìn cùng tập test.
