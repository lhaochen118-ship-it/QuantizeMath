# V12 · Qwen2.5-1.5B

[Kế hoạch](FREEZE.md) · [Mã](../../../experiments/scale_transfer.py) · [Số liệu](../../../experiments/results/angular/schur/scale.json)

## Trực giác

Thử thay cả chiều ẩn lẫn chiều head và giữ cơ chế chọn basis. Dùng các tầng đầu, giữa, cuối để tránh kết luận từ một lớp thuận lợi. Phép đo này cô lập lỗi của một projection ở cùng input teacher.

## Công thức

Với mỗi projection up, gọi $W$ là 512 hàng đã chọn của ma trận 8960 × 1536. Với activation X và trọng số giải mã $\hat W$ dùng $E=\|X(\hat W-W)^\top\|_F^2/\|XW^\top\|_F^2$. Ghi mức giảm $1-E_R/E_J$. R và J đều áp dụng cùng vòng lặp Schur. Chia từng hàng riêng hoặc buộc một basis cho toàn bộ 512 hàng tại mỗi nhóm. J được tối ưu trên đúng mẫu chấm.

## Bằng chứng

Trên hai cửa sổ mới Moby Dick và The Time Machine, R giảm lỗi ở 12/12 cặp lớp × sách, trung vị 21,8740%, nhỏ nhất 18,7073%, lớn nhất 24,4591%. Các mẫu dùng chung một checkpoint và cùng teacher. J lặp ID trong định dạng SB09. Nếu nén ID chung, J cần ít bit hơn. Chưa đánh giá PPL của bản lượng tử 1.5B.

## Thực thi

Xác nhận SHA, đọc từng lớp BF16 sang FP64. Tách 12 query head và 2 KV head rộng 128. Kiểm prefix causal ở lớp đầu. Dùng activation sau post-attention norm. Chỉ chọn basis và clip từ calibration. Giữ cùng chỉ số hàng trên hai sách. Không thay W trong đường teacher. Kiểm tổng chi phí dự đoán với sai số giải mã trong shared.

## Điều kiện quyết định

PASS trên metric đã chốt. Cần phân biệt mức cải thiện cục bộ này với hiệu quả trên toàn mạng khi các lỗi tương tác.

## Bàn giao

> Đọc lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback tại ideas/01-minimax-rotation/scale-transfer. Giữ số đã có. Tiếp theo kiểm PPL tất cả projection của 1.5B trên cửa sổ chưa dùng với đối chứng cùng bit.
