# V14 · Minimax nhiều chiều với cùng một phép quay

[Chốt](FREEZE.md) · [Kaggle CPU](../../../experiments/kaggle/qm14_dim.py) · [Số liệu](../../../experiments/results/angular/schur/dim.json) · [Trường hợp hai chiều](../full-box/README.md)

## Trực giác

Một hướng có d−1 tỷ số độc lập sau khi chọn tọa độ lớn nhất. Cùng một mẫu số phải xấp xỉ được tất cả tỷ số của hàng đó. Phép quay chung giúp các hàng đồng thời tránh miền mẫu số quá nhỏ. Ngược lại, d tia nguyên độc lập không thể tạo cụm quá hẹp vì định thức trước chuẩn hóa là số nguyên khác 0. Ta đặt d hàng đích sát nhau nhưng vẫn cách đủ xa mọi ma trận suy biến.

## Công thức

Cố định số nguyên $r\ge d\ge2$. Với $q\ge1$ nguyên, đặt $A_q=\{z/\|z\|_2:z\in\mathbb Z^d,\ 0<\|z\|_\infty\le q\}$. Cho
$$D_{d,r}(q)=\sup_{x_1,\ldots,x_r\in S^{d-1}}\min_{U\in SO(d),\,a_i\in A_q}\frac1r\sum_i\|Ux_i-a_i\|_2^2.$$
**Mệnh đề V14.** Có $D_{d,r}(q)=\Theta_{d,r}(q^{-2d/(d-1)})$. Cận trên còn đúng với một danh sách công khai $O_{d,r}(1+\log q)$ phép quay. Tất cả hàng dùng cùng U. Mã nguyên và chuẩn hóa được chọn riêng cho từng hàng. Không có ràng buộc phải chạm biên.

**Cận trên.** Đặt $n=d-1$, $\rho=q^{-1-1/n}$. Chọn U Haar. Xét từng hàng, đổi dấu và hoán vị để tọa độ lớn nhất về trị tuyệt đối ở đầu và mọi tọa độ không âm. Các tỷ số $s\in[0,1]^n$ có mật độ tỷ lệ với $(1+\|s\|^2)^{-d/2}$ theo Jacobian của $(1,s)/\sqrt{1+\|s\|^2}$. Cụ thể, ma trận Gram vi phân có trị riêng $1/(1+\|s\|^2)$ bội n−1 và $1/(1+\|s\|^2)^2$ theo s. Do đó mật độ chuẩn hóa không vượt $d^{d/2}$.

Chia khối đơn vị thành $M^n$ ô bằng nhau với $M=\lfloor q^{1/n}\rfloor$. Hai trong $q+1$ điểm phần lẻ của $js$ cùng ô. Lấy hiệu, có $1\le b\le q$, $a\in\{0,\ldots,b\}^n$ với $\|bs-a\|_\infty\le1/M$. Xác suất tồn tại nghiệm như vậy với $b<\eta q$ không quá
$$d^{d/2}\sum_{1\le b<\eta q}(b+1)^n(2/(Mb))^n\le d^{d/2}8^n\eta.$$
Chọn $\eta=(4r d^{d/2}8^n)^{-1}$. Chặn hợp cho cả r hàng cho xác suất thành công ít nhất 3/4, không cần độc lập. Mỗi hàng có $\|s-a/b\|_2\le2\sqrt n\,\rho/\eta$. Ánh xạ chuẩn hóa trên lát cắt này là 1-Lipschitz theo Gram ở trên. Hoàn nguyên các dấu và hoán vị trên mã nguyên. Lấy bình phương thu được cận trên. Lưới bán kính $\rho$ trên mặt cầu có nhiều nhất $(1+2/\rho)^d$ phần tử bằng lập luận đóng gói quả cầu. Chọn k pha độc lập với $4^k>(1+2/\rho)^{dr}$. Chặn hợp trên mọi bộ r điểm lưới cho danh sách tồn tại, làm tròn chỉ tăng sai số chuẩn mỗi hàng thêm $\rho$.

**Cận dưới.** Lấy $\epsilon=\rho/(4d)$, ma trận X có hàng đầu $e_1$ và hàng i còn lại $(e_1+\epsilon e_i)/\sqrt{1+\epsilon^2}$. Đường kính các hàng không quá $\sqrt2\epsilon$. Để giải $Xv=y$, có $v_1=y_1$, $v_i=(\sqrt{1+\epsilon^2}y_i-y_1)/\epsilon$. Do đó $\epsilon^2\|v\|^2\le(2d-2+\epsilon^2)y_1^2+2(1+\epsilon^2)\sum_{i>1}y_i^2\le4d\|y\|^2$. Suy ra $\sigma_{\min}(X)\ge\epsilon/(2\sqrt d)$, bất biến qua U.

Giả sử tổng bình phương sai số dưới $\epsilon^2/(16d)$. Khi đó chuẩn phổ nhiễu nhỏ hơn $\epsilon/(4\sqrt d)$, nên ma trận tia chuẩn hóa A khả nghịch. Từng lỗi cũng dưới $\epsilon/(4\sqrt d)$, nên mọi hàng A cách hàng đầu dưới $2\epsilon$. Trừ hàng đầu rồi áp dụng bất đẳng thức Hadamard, nhưng định thức nguyên cho cận ngược
$$1\le|\det A|(\sqrt d q)^d\le(2\epsilon)^{d-1}(\sqrt d q)^d=2^{1-d}d^{1-d/2}<1.$$
Mâu thuẫn. Với r=d rủi ro trung bình ít nhất $\epsilon^2/(16d^2)$. Lặp toàn bộ khối d hàng $\lfloor r/d\rfloor$ lần rồi thêm hàng tùy ý cho r lớn hơn.

## Bằng chứng

Kaggle CPU, d từ 3 đến 5, q là năm lũy thừa hai từ 4 tới 64, mỗi cấu hình 64 bộ ngẫu nhiên r=d. Tất cả 15/15 cấu hình đạt chốt. Lỗi lớn nhất sau chia cho $\rho$ dưới 0,812 trên 960 bộ. Kiểm riêng 15 cụm đích, trị kỳ dị và bất đẳng thức định thức. Đây là phép thử hữu hạn cho thuật toán khả thi, không tính supremum chính xác hay xác nhận tính mới.

## Thực thi

Sinh 16 ma trận Haar cho từng bộ bằng QR Gaussian, sửa dấu đường chéo và định thức. Với mỗi hàng đã quay, chia cho trị tuyệt đối lớn nhất. Thử mẫu từ 1 tới q, làm tròn từng tọa độ rồi chuẩn hóa, giữ lỗi nhỏ nhất cho từng hàng. Chọn U tối thiểu hóa lỗi lớn nhất. Với cụm đối kháng còn kiểm rủi ro bình phương trung bình. Danh sách trong thử nghiệm sinh riêng cho từng bộ, chưa kiểm danh sách phổ dụng trong định lý.

## Điều kiện quyết định

PASS số. Bản chứng minh cần phản biện độc lập. Công cụ [Dirichlet đồng thời](https://www1.cmc.edu/pages/faculty/lenny/papers/GNT_lecture_notes.pdf) và nguyên tắc định thức kiểu [simplex lemma](https://arxiv.org/abs/1808.07070) đã có tiền lệ. Chưa xác nhận ưu tiên cho tổ hợp lượng từ ở đây. Khác với kiểm tra PPL, mô hình này cho phép chuẩn hóa chính xác. Không ngoại suy hằng số khi d hoặc r tăng, không tuyên bố cận dưới cho r nhỏ hơn d. Với d=32 hằng số trên quá lớn để suy ra lợi ích W3.

## Bàn giao

> Đọc dimension-box và phase-list trong nhánh research/minimax-rotation-feedback của QuantizeMath. Ưu tiên phản biện giả thiết r≥d, cận hữu hạn cho q nhỏ và giới hạn của phép quay Hadamard có dấu. Đối chiếu tài liệu xấp xỉ hướng hữu tỉ trước khi tuyên bố tính mới.
