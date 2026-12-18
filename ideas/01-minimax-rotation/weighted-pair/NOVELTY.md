# Kiểm tra tiền lệ V10–V13 ngày 18/12/2026

**Kết luận tạm thời.** Chưa tìm được phát biểu trùng công thức V10.1 trong nhóm nguồn đã rà. Không có phản biện chuyên gia bên ngoài hoặc bằng chứng loại trừ mọi tiền lệ. Kiểm tra độc lập bằng thuật toán Voronoi xác nhận phép tính trong các ca đã nêu. Nó không xác nhận quyền ưu tiên. Không đề xuất đưa riêng V10.1 thành đóng góp chính.

## Tiêu chuẩn nhận diện cùng định lý

Tìm cả cách phát biểu tương đương không dùng từ lượng tử hóa. Điều kiện cần so gồm hai vector đơn vị trong mặt phẳng, cùng một pha tự do, tập hướng là tia từ điểm nguyên chạm biên hình vuông, mất mát bình phương dây cung và trường hợp xấu nhất theo hai vector. Kết quả tương đương có thể chỉ nói về khe lớn nhất trong tập hiệu của các góc. Nếu đã có công thức khe, phần suy ra minimax bằng cộng pha có mức mới thấp.

| Nguồn | Phần gần nhất | Câu hỏi còn khác trong phạm vi nội dung đã rà |
|---|---|---|
| [Farey Sequences and Discrete Radon Transform Projection Angles](https://www.sciencedirect.com/science/article/pii/S1571065304004822) | Khoảng cách các hướng chiếu trên lưới | Phải tách khe tập gốc với khe tập hiệu, tách biên và toàn hộp |
| [TurboQuant](https://arxiv.org/abs/2504.19874) | Rate–distortion, lượng tử hóa vector sau quay | Tối ưu một pha chung cho cặp đầu vào trường hợp xấu nhất là lượng từ khác |
| [Rotation Invariant Quantization](https://arxiv.org/abs/2303.03106) | Sai lệch góc, chọn độ rộng bin | Chưa thấy phép phủ tập hiệu của lưới biên |
| [SpinQuant](https://arxiv.org/abs/2405.16406) | Chọn phép quay cho mạng | Mục tiêu thực nghiệm và tương đương mô hình, không đủ để xác nhận hay phủ định cận cặp |
| [Quantizing With Randomized Hadamard Transforms](https://arxiv.org/abs/2605.06014) | Bảo đảm với đầu vào xấu nhất | Họ phép biến đổi ngẫu nhiên khác pha chung tối ưu nhìn thấy cả hai hàng |

Tìm theo web, tóm tắt và chỉ mục toàn văn arXiv. Cụm từ đã dùng gồm “Farey maximum gaps difference set lattice directions square grid”, “shared orthogonal matrix minimax quantization angular distortion”, “quantization rotated codebook common phase two vectors”, “simultaneous rotation square lattice” và “rotation invariant quantization”. Phần lớn chỉ đọc tóm tắt hoặc đoạn liên quan. Chưa rà hết các công trình hình học rời rạc, bằng sáng chế và tài liệu ngoài arXiv. Điểm quan trọng tiếp theo là truy vết trích dẫn nghiên cứu về các tập hiệu góc hữu hạn, tìm công thức dưới tên khác và xin phản biện người có chuyên môn khi được phép liên hệ.
