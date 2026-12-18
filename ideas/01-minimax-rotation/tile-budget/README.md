# V11 · Hàng đợi thử chia sẻ chỉ mục dưới ngân sách thật

**NOT YET, chưa có số thực nghiệm.** Tiếp nối [R và J](../shared-control/README.md). Tách riêng bài toán tăng tốc ở decoder. Không thay đổi kết quả V9.

## Trực giác

R có lợi về chất lượng nhưng phải lấy basis theo hàng. J rẻ hơn nếu nén ID. Có thể đa số hàng cùng dùng được một basis, chỉ một số vùng cần tách. Dùng phân hoạch nhị phân để giữ vùng đều ở dạng chung và tiêu bit ở vùng không đồng nhất. Nếu bit cờ tốn quá nhiều, dùng một mode phẳng cho toàn tile làm dự phòng.

## Công thức

Tại một nhóm 32 cột của một projection, cố định trạng thái hiện tại và chia các hàng liên tiếp thành tile 32 hàng. Gọi $c_{ri}$ chi phí ứng viên đã tối ưu clipping. Với nút A, đặt $D_A=\min_i\sum_{r\in A}c_{ri}$. Nút lá cây tiêu một cờ 0 và hai bit ID. Nút chia tiêu cờ 1 rồi hai con theo thứ tự cố định. Khi hết chiều sâu vẫn ghi cờ lá. Với b bit tối đa, phương án cây tối ưu thỏa
$$
F_A(b)=\min\left\{D_A\ \text{khi } b\ge3,\quad
\min_{x+y+1\le b} F_{A_L}(x)+F_{A_R}(y)\right\}.
$$
Giá trị không khả thi là vô cùng. Không chia nút một hàng. Ở đầu tile thêm một bit mode chọn cây hoặc danh sách phẳng 64 bit cho 32 ID. Mọi bit cờ, header, padding và chỉ mục truy cập ngẫu nhiên đều phải tính vào byte thật. Quy nạp theo độ sâu chứng minh công thức do mọi cây hợp lệ hoặc dừng ở A, hoặc chi tiêu đúng một bit cộng chi phí hai con. Độ phức tạp $O(|A|b^2)$, giảm bằng loại trạng thái đắt hơn nhưng lỗi không thấp hơn. Đây là tối ưu **tại một bước** vì hồi tiếp đổi đầu vào nhóm sau.

## Bằng chứng

Dữ liệu V9.2 cho thấy R đôi khi chỉ nhỉnh hơn J. Chưa có số cho tile trung gian. Thuật toán cây và quy hoạch động có tiền lệ trong mã hóa truyền thống. Không khẳng định tính mới khi chưa đối chiếu.

## Thực thi

Thứ tự hàng cố định. Tạo bảng chi phí chung một lần cho mỗi trạng thái. Vét cạn mọi cây trên 8 hàng để đối chiếu với quy hoạch động. Mã hóa bằng bitstream, giải mã chỉ từ gói, so lại ma trận rồi mới cập nhật trạng thái. Chạy song song theo checkpoint, lớp và tile cùng nhóm, giữ thứ tự các nhóm cột. So với chia đều thành cụm cùng số bit, R phẳng và J đóng chặt. Không dùng số byte dự kiến của J làm phép đo kernel.

## Điều kiện quyết định

Trước khi chạy cần khóa ngân sách, model, văn bản chưa mở, dung sai PPL và mức throughput. Ưu tiên phép kiểm Pareto nén và PPL. Nếu kernel tốn nhiều hơn do truy cập không đều, ghi PARTIAL và kiểm tác động riêng của bộ giải mã. Không đánh FAIL từ một cấu hình.

## Bàn giao

> Repo lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback, đọc ideas/01-minimax-rotation/tile-budget, shared-control, compact-coset. Viết FREEZE.md trước khi chấm. Chạy đầu tiên các kiểm thử byte và tối ưu trên tile nhỏ, rồi thử checkpoint mới. Không chạy lại V9.
