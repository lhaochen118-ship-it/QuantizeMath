# V15 · Chọn từ hai hoặc ba phép quay

[Chốt](FREEZE.md) · [Kiểm toán](../../../experiments/audit15.py)

## Trực giác

Khi một số ít hướng có lỗi đặc biệt cao, một cơ sở bổ sung có thể hữu ích cho từng hàng. Cơ sở tốt nhất của cả ma trận phải thỏa hiệp.

## Công thức

Với $e_{ki}$ là sai số bình phương khi hàng i dùng phép quay k, so sánh $\operatorname{mean}_i\min_k e_{ki}$ và $\min_k\operatorname{mean}_i e_{ki}$. Nếu hai bên cùng danh sách, vế trái không thể lớn hơn. Chốt khó hơn với d≥3 chỉ cho vế trái hai ID, vế phải thử ba. Lý do chọn số ID là điều kiện $K(d-1)>2$ trong [B15](../fixed-bank/README.md).

## Bằng chứng

20/20 cấu hình thắng, giảm trung vị 42,11% khi gộp theo cấu hình. Tập thử không trả chi phí bit nên không suy ra đường cong chất lượng trên mỗi byte.

## Thực thi

[Kaggle CPU](../../../experiments/kaggle/qm15_bank.py) và [kết quả](../../../experiments/results/angular/schur/bank15.json) khóa group. Duyệt mẫu và làm tròn, chọn lỗi dây cung nhỏ nhất, chưa chắc là hàng tối ưu chính xác theo dây cung. Mỗi dòng lưu shared2, shared3, local2, local3 theo thứ tự. Tính tỷ lệ trên trung bình tám bộ 512 hàng.

## Điều kiện quyết định

PASS dự đoán thực nghiệm. Các phép quay ngẫu nhiên dùng chung trong mỗi bộ, chưa kiểm cùng một danh sách qua mọi bộ. Kiểm lân cận chính xác được tách ở fixed-bank.

## Bàn giao

> QuantizeMath, nhánh research/minimax-rotation-feedback. So B15 với thử nghiệm này, giữ riêng trường hợp d=2 và kế toán bit ID.
