# V15 · Một phép quay chung và K cơ sở công khai

[Chốt](FREEZE.md) · [Kiểm toán](../../../experiments/audit15.py)

## Trực giác

Đây là cách nối cận nhiều hàng với lựa chọn ID riêng. Thay vì cho mỗi hàng tự do truyền một phép quay, ta công bố K cơ sở trước khi thấy dữ liệu. Cả ma trận được thêm đúng một phép quay chung U tùy theo dữ liệu. Mỗi hàng chỉ chọn một ID. Điểm quan trọng là trong ba chiều, hai lựa chọn đã đủ để bỏ thừa số log của một phép quay duy nhất.

## Công thức

Dùng $n=d-1$, $\rho=q^{-d/n}$ và $A_q$ như [M15](../many-rows/README.md). Chọn trước $V_1,\ldots,V_K\in SO(d)$, đặt $A=\bigcup_j V_j A_q$. Định nghĩa $D(q,K)$ là inf theo danh sách V của rủi ro ở M15, nghĩa là sup trên mọi số hàng và mọi ma trận đầu vào chuẩn hóa, min theo một U chung, rồi chọn mã gần nhất trong A cho từng hàng. Dữ liệu và mã đều là hướng đơn vị.

**Mệnh đề B15.** Với $Kn>2$, hằng số chỉ phụ thuộc d, đồng đều theo q,K,
$$D(q,K)\asymp_d(q^d K)^{-2/n}.$$
Do đó với d=3, K=1 có bậc $q^{-3}\log(2q)$ theo M15 nhưng K=2 chỉ còn bậc $q^{-3}$. Với d=2, ba ID đủ để đạt $q^{-4}$ với K cố định. Trường hợp d=2,K=2 chưa được giải ở đây.

**Cận dưới.** M15 cho đúng tích phân trên cầu với từng bảng mã đã chốt. Số hướng không quá $K(2q+1)^d$. Hợp chỏm bán kính $c_d(q^dK)^{-1/n}$ chiếm không quá một nửa cầu với hằng số đủ nhỏ. Phần còn lại cho cận dưới.

**Cận trên, vùng gần.** Đặt $T=\operatorname{dist}(X,A_q)/\rho$ cho X đều. Từ (5.7) của [Marklof](https://arxiv.org/pdf/2310.11251#page=13) như M15, $\Pr(T>t)\le C_dt^{-n}$. Chọn $b\ge1$ đủ lớn để $\Pr(T\le b)\ge1/2$. Lấy tập con cực đại các điểm mã cách nhau ít nhất $\rho$. Các chỏm bán kính $(b+1)\rho$ quanh chúng phủ ít nhất nửa cầu. Do đó có ít nhất $c_d\rho^{-n}$ điểm như vậy, kể cả khi bán kính lớn bằng cách giảm hằng số. Với $0<t\le1/3$, các chỏm bán kính $t\rho$ quanh các điểm này rời nhau, suy ra $\Pr(T\le t)\ge c'_dt^n$.

**Ghép K cơ sở.** Với một x cố định, các $V_j$ độc lập Haar cho K bản độc lập của T. Chọn $B\ge b$ để $C_d B^{-n}\le1/2$. Tích phân đuôi của bình phương min trên ba khoảng có các cận sau.
- Từ 0 tới 1/3, tích phân $2t\exp(-c'_dKt^n)$ có bậc trên $K^{-2/n}$ bằng đổi biến.
- Từ 1/3 tới B dùng đơn điệu cho cận $B^2(1-c'_d3^{-n})^K$.
- Từ B tới vô cùng, tích phân $2t(C_dt^{-n})^K$ bằng $2B^2(C_dB^{-n})^K/(nK-2)$.

Vì n,K nguyên và $nK>2$, hai cận cuối cũng là $O_d(K^{-2/n})$. Tích phân qua x và lấy kỳ vọng qua danh sách, tồn tại một danh sách công khai duy nhất có lỗi tích phân không lớn hơn cận này nhân $\rho^2$. M15 chuyển nó thành cận cho mọi r và mọi đầu vào với U tối ưu sau khi có dữ liệu. Không cần chọn lại danh sách cho từng ma trận.

**Hạch toán.** Với $\epsilon=(q^dK)^{-1/n}$, một lưới U trong chuẩn Frobenius phủ $SO(d)$ bán kính $\epsilon$ có không quá $(C_d/\epsilon)^{d^2}$ phần tử theo đóng gói trong không gian ma trận. Thay U bằng điểm gần nhất tăng chuẩn lỗi mỗi hàng nhiều nhất $\epsilon$, giữ bậc cận. Tốn $O_d(\log(2qK))$ bit chung, $\lceil\log_2K\rceil$ bit ID mỗi hàng và mã nguyên riêng. Bảng V cố định được xem như công khai. Không bỏ qua chi phí lưu bảng nếu triển khai cho K lớn. Cận trên chỉ chứng minh tồn tại, chưa cho thuật toán tối ưu U nhanh.

## Bằng chứng

Kaggle CPU kiểm bằng cKDTree trên toàn bộ hướng nguyên nguyên thủy. Cả 9/9 cấu hình qua ngưỡng hệ số góc. Tại d=3, q=4,8,16, hệ số lần lượt −0,948, −0,986, −0,992 so dự đoán −1. Đây là phép đo tích phân cho danh sách ngẫu nhiên.

## Thực thi

[Mã](../../../experiments/kaggle/qm15_fixed.py) và [kết quả](../../../experiments/results/angular/schur/fixed15.json). Dùng 5 danh sách ngẫu nhiên lồng nhau mỗi cặp d,q, mỗi danh sách 2048 hướng. Tìm lân cận chính xác theo chuẩn Euclid cho các hướng đã quay. Fit từ K=4 tới 32 trên MSE trung bình.

## Điều kiện quyết định

PASS kiểm số. B15 là kết quả đề xuất, cần phản biện tính mới của phép kết hợp. Công cụ thống kê Farey đã có tiền lệ. Không đồng nhất U chung có thể tối ưu và lưới toàn hộp với implementation dùng bốn Hadamard/identity cố định và scale hữu hạn.

## Bàn giao

> QuantizeMath, nhánh research/minimax-rotation-feedback. Ưu tiên xác minh trường hợp tới hạn nK=2, giải thuật chọn U và cận cùng ngân sách khi scale cũng phải mã hóa.
