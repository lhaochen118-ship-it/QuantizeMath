# V7.1 · Kiểm tổng quát hóa sau V7

Mục tiêu là kiểm định mệnh đề cho d và K0 cố định, r = d trừ số khối, excess do giới hạn B bit có bậc (K−1)^2 2^(-2B/r) nếu r>0. Lưới công khai dùng đường cung giữa các đường thẳng liên tiếp trên vỏ lập phương, bisection cục bộ, mỗi pivot một chỉ mục cung và h bit nội suy. Không mã hóa định hướng do mẫu quy định ngoài các bit đó.

Trước khi chạy, khóa K0 = 4, K = 1.01, 2, 4. Partition (3), (4), (2,1,3), (1,1,1). 64 covariance ngẫu nhiên cho mỗi cấu hình, có tương quan xuyên khối, cùng input giữa h=1,3,5,7,9. Đo excess proxy tại oracle biết covariance để cô lập storage. Kiểm số bit, giải mã lại R từ bitstream, trực giao, determinant từng khối về trị tuyệt đối, metric normalized bằng oracle, log prefix theo spike rank một, sai số tối đa 1e-8. Với r>0 dự đoán hồi quy log2 trung vị excess theo h trên 4 mức cuối có slope trong [-2.5,-1.5]. Giữ cả cấu hình lệch. Không suy cận dưới mọi codebook từ dữ liệu.
