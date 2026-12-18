# V7–V7.2 · Một chỉ mục phép quay cần bao nhiêu bit?

## Trực giác

Biết chính xác ma trận hiệp phương sai vẫn chưa đủ nếu bộ giải mã chỉ có danh sách hữu hạn các phép quay. Sau hồi tiếp tối ưu, lỗi phụ thuộc vào các phương sai còn dư (pivot). Trong khối rộng 4, tích bốn pivot đã cố định. Do đó thử mã hóa ba lựa chọn thay vì sáu góc của một ma trận trực giao chung.

## Công thức

Với $d$ chiều, $k$ khối cố định, $s=d-k>0$, $1\le K\le K_0$, $\eta=K-1$, $n$ mẫu và $B$ bit cho toàn bộ chỉ mục, [định lý P](../../../docs/PIVOT_THEOREM.md) cho

$$V-1\asymp_{d,K_0}\min(\eta^2,1/n)+\eta^2 2^{-2B/s}.$$

Định nghĩa $V$ dùng cùng oracle của cùng phân hoạch, dither trừ liên tục, lưới vô hạn và hồi tiếp tam giác thực tính offline. Nếu $s=0$ bỏ hạng thứ hai. Khi $n\eta^2\ge 1$, cân hai hạng cho $B\approx s\log_2(n\eta^2)/2$. Đây là quy tắc theo tốc độ, chưa gồm hằng số địa chỉ. Gaussian hoặc lấy supremum trên cả lớp bán kính dương chưa biết. Xem [phản ví dụ](../AI_REVIEW.md) nếu bán kính cố định đã biết.

Cận dưới dùng nhiễu hạng một, khối nào cũng đòi khối lượng bình phương của vector riêng trong từng prefix ở gần giá trị xác định. Xác suất cùng đúng đủ nhỏ để chặn bằng hợp trên danh sách công khai. Cận trên chọn cung kẹp trung bình nhân ở từng bước Schur rồi chia đôi. [Bản theo cặp](../../../docs/ROTATION_BITS.md) còn giữ hằng số đều theo số cặp trong họ hẹp hơn.

## Bằng chứng

[Bảng số](../../../experiments/results/angular/summary.md) cho thấy 9/9 độ dốc V7.1 trong khoảng chốt. Tại 32 bit biết target, chỉ thắng Givens tinh chỉnh 13/128. Tăng lên 68 bit thắng 127/128, nhưng nếu dùng 256 mẫu chỉ còn 64/128. Đây là lý do thử [mã mặt phẳng](../plane-code/README.md).

## Thực thi

Ước lượng shape, chiếu về miền phổ, tìm và đóng gói địa chỉ bằng [pivot_code.py](../../../qcalib/pivot_code.py), giải mã chỉ từ ID rồi tính lại hồi tiếp. Kiểm định thức khối, trực giao, số bit, khớp loss trực tiếp và độ dốc. Xem [lệnh và đặc tả](../../../docs/ANGULAR_REPRO.md) cùng [đối chứng](../../../docs/PIVOT_CONTROL_FREEZE.md).

## Điều kiện quyết định

PASS kiểm số nếu decoder độc lập target, chặn ngân sách và độ dốc đúng miền. PARTIAL ứng dụng vì hằng số có thể lớn. Vô hiệu kết luận nếu cho decoder biết proxy hoặc thay mẫu số giữa các phương pháp. Kiểm thêm chứng minh và ưu tiên học thuật trước khi nhận tính mới.

## Bàn giao

> Đọc lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback tại ideas/01-minimax-rotation/index-budget và AI_REVIEW.md của thư mục cha. Rà P2, P3 và P4 với các phân hoạch không đều, kiểm sự phụ thuộc d và K. Dùng dữ liệu V7 có sẵn.
