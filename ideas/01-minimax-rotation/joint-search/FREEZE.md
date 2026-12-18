# V8.2 · Sau khi thấy V8.1

V8.1 chỉ thắng Givens 7/12 và Givens có 5.743 chỉ mục khác nhau trên 7 lượt. Tách hai câu hỏi tiếp theo. Thứ nhất, giữ đủ 7 từ mã khác nhau cho cả hai bộ giải. Thứ hai, đang bỏ qua các tích chéo giữa lỗi của hai nhóm, thử tối ưu tổng loss theo toàn bộ Gram có damping.

Dùng lại đúng 6 lớp và mẫu V8.1. Với Givens chỉ giữ ID mới, thử tiếp hoán vị cơ sở theo thứ tự từ điển và lân cận ±1 nếu thiếu. Plane giữ nguyên bảy ID. Cùng group4, cùng byte, seed, codebook và khởi tạo lựa chọn độc lập. Không chấm lại baseline Plane độc lập cũ, dùng SHA và kết quả đã lưu để đối chiếu. Với Givens chỉ chấm cấu hình ID khác biệt. Không dùng test chọn thuật toán.

Dùng H=S+0.1 tr(S)/d I. Khởi tạo bằng nghiệm từng nhóm trên S, thực hiện 2 sweep theo thứ tự tăng rồi giảm trên H. Ở mỗi nhóm chọn một trong 7 ứng viên, các nhóm khác giữ nguyên. Kiểm không tăng toàn hàm bằng tính lại trực tiếp, kiểm qua decode. Ưu tiên giữ nghiệm cũ khi hòa. Dự đoán điều chỉnh tương quan giúp giảm MSE khi có cùng cơ sở như nhau ở ≥8/12 và trung vị dương. Kiểm plane so với Givens-7 sau cùng quy trình, yêu cầu ≥8/12 và trung vị ≥0,5%. So riêng từng bit. Sau lần thăm dò này, không coi các lớp đã mở là test xác nhận.
