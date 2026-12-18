# Phản biện toán học độc lập bằng AI

Đây là một lượt đọc và tìm phản ví dụ do AI thực hiện độc lập với lập luận của bản thảo. Chưa có xác nhận của nhà nghiên cứu bên ngoài hay kiểm chứng hình thức. Lượt này xét chứng minh, không chạy lại thí nghiệm hoặc xác nhận quyền ưu tiên công bố.

**Kết luận về [Định lý P](../../docs/PIVOT_THEOREM.md).** Tôi chưa tìm thấy phản ví dụ cho số mũ $2/(d-k)$ khi giữ cố định $d,K_0$, dùng đúng mẫu số oracle của phân hoạch đã chọn và chỉ tính bit chỉ mục phép quay. Điểm dễ làm sai phát biểu nhất là thứ tự lấy supremum theo luật bán kính. Hai đoạn nên bổ sung vào bản thảo là phản ví dụ dưới đây và bước nhận dạng metric ở P4.

## Giả thiết có thể làm thay đổi kết quả

**Luật bán kính.** Cận thống kê hai phía áp dụng riêng cho mô hình Gaussian, hoặc cho minimax trên **cả lớp** luật bán kính dương chưa biết của A1. Cận trên dựa trên hướng đúng đồng thời cho từng luật. Cận dưới thống kê dùng việc lớp có chứa Gaussian.

Có thể bác bỏ cách hiểu rằng cận dưới đúng riêng cho từng luật cố định khi quan sát cả độ dài. Chọn $R_i=\sqrt d$ chắc chắn. Mỗi hàng thỏa $x_i^\top\Sigma^{-1}x_i=d$. Từ $d(d+1)/2$ hàng, hệ tuyến tính theo các phần tử đối xứng của $\Sigma^{-1}$ có nghiệm duy nhất hầu chắc chắn. Thật vậy, các tích ngoài của $e_j$ và $(e_j+e_l)/\sqrt2$ với $j<l$ sinh toàn bộ không gian ma trận đối xứng. Vì thế định thức của hệ là đa thức không đồng nhất bằng không khi thay các hướng bởi vector Gaussian trước chuẩn hóa. Chuẩn hóa hàng và phép đồng dư khả nghịch bảo toàn hạng. Khi mọi khối là singleton, có thể đạt oracle đúng ngay với $B=0$. Nếu $s=d-k>0$, dùng P3 với ma trận thật vừa khôi phục rồi cho $B$ tăng cũng loại được mọi sàn dương do lấy mẫu ở $n$ này.

**Ngân sách.** Danh sách công khai phải độc lập với cả ma trận thật lẫn mẫu, chọn một phần tử cho toàn bộ ma trận. Nếu danh sách được thiết kế lại sau khi biết đích và truyền miễn phí, chỉ một phần tử đã đủ chứa phép quay tối ưu. Hồi tiếp tam giác đơn vị được chọn sau hiệu chuẩn, trước dither. Không cho phép kênh khác mang phép đổi cơ sở tới bộ giải mã. Tại $K=1$ dùng đồng nhất. Tại $s=0$ bỏ hẳn hạng bit ở mọi bước, kể cả P4.

## Thử bác bỏ từng mắt xích của V7.1

### P1–P2 · Khối khác độ rộng và mã ghép

Với $H=R\Sigma R^\top=LL^\top$, ma trận $CL$ giữ nguyên đường chéo của $L$. Tổng bình phương ngoài đường chéo triệt tiêu tại $C=\operatorname{diag}(L_{ii})L^{-1}$. Hồi tiếp xuyên khối đã nằm trong phép tối ưu này. Khử một khối trước đó chỉ phụ thuộc không gian sinh bởi các tọa độ của nó.

Để tránh nhầm chuẩn hóa, nên bắt đầu bằng đích thật $I_b+\eta uu^\top$ ở **mọi** khối. Chỉ chia pivot cho $g_J=K^{1/b}$ khi tính sai lệch. Chuẩn hóa định thức từng khối ngay từ lúc chọn đích có thể vi phạm trần điều kiện chung. Nếu excess tối ưu sau hồi tiếp không vượt $x$, thì

$$
\sum_J g_J\sum_{i\in J}(z_i-1-\log z_i)
\le x\sum_J b g_J,\qquad z_i=p_i/g_J.
$$

Trên $[1/K_0,K_0]$ mỗi số hạng trong ngoặc ít nhất bằng $(z_i-1)^2/(2K_0^2)$. Lấy hiệu hai định thức tiền tố liên tiếp như P2, tọa độ bình phương cần xấp xỉ có tâm

$$
w_i=\frac{K^{(i-1)/b}}{\sum_{j=0}^{b-1}K^{j/b}}\ge\frac1{bK_0}.
$$

Vậy toàn bộ tâm cách xa biên simplex một khoảng đều, kể cả khi $K\downarrow1$. Phải giữ cả tọa độ cuối trong lân cận khi chặn mật độ Dirichlet. Mỗi khối đóng góp $b-1$ chiều, singleton đóng góp không chiều. Độc lập chỉ cần giữa các hướng của prior khi cố định một từ mã. Có thể lấy cận hợp trên danh sách ghép tùy ý rồi lấy trung bình theo ngẫu nhiên công khai. Điều này cho cận trên xác suất thành công ngay cả khi bộ mã hóa biết đích chính xác.

### Cận thống kê ngắn, độc lập với hằng số của B2

Đặt $\delta=(\sqrt K-1)/(\sqrt K+1)$, $h=\min(\delta,n^{-1/2})/4$. Lấy $\theta=\pm h$ đồng xác suất, $T=I+\theta e_2e_1^\top$, $\Sigma=TT^\top$. Các trị kỳ dị của $T$ nằm trong $[1-h,1+h]$, mọi $g_J=1$, nên $O=d$ với mọi phân hoạch. Ở mô hình Gaussian, hồi quy tọa độ hai theo tọa độ một cho KL giữa hai thí nghiệm bằng $2nh^2$. Pinsker cho khoảng cách biến phân toàn phần tối đa $1/4$. Đoán sai dấu bằng trung bình hậu nghiệm tốn ít nhất $h^2$, do đó $v=\operatorname{Var}(\theta\mid X)$ thỏa $\mathbb E v\ge3h^2/8$.

Ma trận trung bình hậu nghiệm có định thức $1+v$. Vì mọi quyết định có định thức tuyệt đối bằng một, AM–GM cho excess hậu nghiệm ít nhất $(1+v)^{1/d}-1\ge v/(2d)$ với $v\le1$. Như vậy đã thu được cận dưới thống kê cần cho P vì $\delta=\eta/(\sqrt K+1)^2$. Hai prior khác nhau được phép dùng cho hai cận dưới. Lấy cực đại rồi chặn dưới bằng nửa tổng.

### P3 · Vì sao bộ giải mã không cần biết ma trận

Lưới đường thẳng hữu hạn bao hai hướng cực trị với sai số Rayleigh tối đa $(u-l)/(2mK_0)$. Hai bất đẳng thức về $g$ trong P3 đủ để có đổi dấu khi $u>l$. Có thể công khai quy tắc lấy cặp kề đầu tiên đổi dấu, coi bằng không là không âm, và dùng cung đầu tiên nếu ma trận vô hướng. Đổi dấu đầu mút thứ hai khi tích vô hướng âm. Chuẩn dây cung ít nhất $1/\sqrt2$ nên đạo hàm của hướng chuẩn hóa có chuẩn tối đa 2. Trừ $lI$ trước khi đạo hàm thương Rayleigh cho hệ số $4(u-l)$. Chia đôi chỉ cần giữ hai dấu, không cần đơn điệu.

Nếu $\epsilon=4\eta 2^{-h}$, chuẩn hóa phổ vào $[1,K]$ cho $|\log p-\log g|\le\epsilon$. Mỗi lần giảm từ $m$ xuống $m-1$ chiều, trung bình log dịch tối đa $\epsilon/(m-1)$. Mọi sai số log so với trung bình ban đầu vì thế không quá $(1+\sum_{j=1}^{b-1}1/j)\epsilon$. Tổng sai số log bằng không, nên khai triển hàm mũ chỉ còn chi phí bậc hai.

Với $N_m$ đường thẳng có $N_m-1$ cung, mỗi bước cần $\lceil\log_2(N_m-1)\rceil+h$ bit. Các phép Householder chỉ dùng chỉ số cung và ô nhị phân, theo thứ tự công khai. Khi $B<A_0$, chi phí đồng nhất $O(\eta^2)$ được hấp thụ nhờ $2^{2A_0/s}$ là hằng số theo $d,K_0$. Hằng này có thể rất lớn. Số mũ tiệm cận tự nó chưa bảo đảm lợi ích ở ngân sách cụ thể.

### P4 · Kiểm tra metric so sánh và hạng chéo

Viết $Q=TT^\top$, $D=D_Q$ và $U=D^{-1}F_*T$. Từ $F_*QF_*^\top=D^2$ suy ra $U$ trực giao. Đồng thời $U$ tam giác khối dưới, nên $U^{-1}=U^\top$ vừa tam giác khối dưới vừa tam giác khối trên. Vậy $U$ chéo theo khối và giao hoán với $D$. Suy ra trực tiếp

$$
F_*^\top F_*=T^{-\top}D^2T^{-1}=B_Q^\top B_Q.
$$

Dòng này tránh phải giả định phép co hàng cũng thực hiện được bằng từ mã đã chọn. Đặt $M=F^\top F$, $M_*=B_Q^\top B_Q$. Đồng nhất thức cần dùng là

$$
\langle M,\Sigma\rangle-O(\Sigma)=
[\langle M,Q\rangle-O(Q)]+
[\langle M_*,\Sigma\rangle-O(\Sigma)]+
\langle M-M_*,\Sigma-Q\rangle .
$$

A2 cần được dùng ở mức sai số ma trận của ước lượng moment, trước bước chọn quy tắc theo cận rủi ro. Chuẩn hóa định thức một cho $\mathbb E\|Q-\Sigma\|_F^2\lesssim_{d,K_0}\min(\eta^2,1/n)$ từ A2 và đường kính miền phổ. Trên miền này $\|F\|_{\rm op}^2\le K$ và $\|M-M_*\|_F\lesssim_{d,K_0}\eta 2^{-B/s}$. Bất đẳng thức tích hai số chặn hạng chéo bằng tổng hai bình phương. Không cần độc lập giữa phép quay và ước lượng.

## Các kết quả liên quan và giới hạn

- [V7 theo cặp](../../docs/ROTATION_BITS.md). Cận trên góc phải lấy phía $t\ge t_*$. Tại $t=0$, $D=\rho/2$ trong khi $t_*^2\to0$ khi $K$ tăng. Không thể áp dụng cận bậc hai cùng hằng số phổ quát đối xứng qua nghiệm. Phép cộng rủi ro chỉ cần kỳ vọng theo từng cặp. Mô hình giữ định thức từng cặp bằng một và hiệp phương sai chéo bằng không.
- [A1–A5](../../docs/ANGULAR_THEORY.md). A1 lấy giới hạn độ rộng log bán kính tại $n,K$ cố định. A3 dùng thông tin Fisher trên phần bù trực giao của các ma trận vô hướng theo khối. Hệ số $(d+2)/d$ chỉ so hằng số tiệm cận ở độ chính xác quay không hạn chế. A4 viện dẫn T2 cho chiều cần thiết. A5 dùng mẫu số oracle riêng của phân hoạch singleton. Không suy ra thứ tự MSE giữa hai phân hoạch.
- [B1–B6](../../docs/BOUNDED_THEORY.md). Hỗn hợp có khối lượng tại không ở B1 nằm ngoài A1. Ở B2 nên ký hiệu riêng phép chiếu $Q_{\rm proj}=0$ khi $S=0$ và quyết định dự phòng $B=I$. Bất đẳng thức không giãn áp dụng cho phép chiếu. B3 mang giới hạn với $K>1$ cố định. Chứng chỉ B6 kiểm tra sai số tuyến tính của hai bộ trọng số đã giải mã, không xác định perplexity.
- [Mệnh đề F](../../docs/FINITE_GUARD.md). Điều kiện tổng quát là $|a_j|/\Delta+\tfrac12\sum_{i>j}|C_{ij}|\le k$ với mọi $j$. Trường hợp biên $m_j=0$ đòi $a_j=0$, còn $m_j<0$ là bất khả thi. Công thức chia cho $m_j$ trong bản thảo đã giả sử dương. Khi hồi tiếp xuyên khối, cận chung phải dùng toàn chiều $d$. Nếu bước lượng tử phụ thuộc từ mã, hệ số $\Delta^2$ vẫn ở trong mục tiêu khi so các phép quay. Hạt giống hữu hạn không cho luật dither liên tục độc lập chính xác.

## Đối chiếu tính mới ở phạm vi hẹp

[Jiang, Hager và Li](https://doi.org/10.1016/j.laa.2004.09.018) đã xây dựng GMD với đường chéo bằng trung bình nhân. [Keung và cộng sự, Mệnh đề 1 và mục 4.1](https://arxiv.org/abs/2610.18139) đã cho tối ưu quay và hồi tiếp khi biết metric, đồng thời bàn về bước lượng tử hữu hạn. [Dai, Liu và Rider](https://arxiv.org/abs/0705.2272) đã nghiên cứu cận tốc độ và biến dạng cho không gian con phân bố đều dưới bình phương khoảng cách dây cung. Do đó cả GMD lẫn lập luận thể tích cho mã hữu hạn đều có tiền lệ.

Phần đáng đối chiếu tiếp là **cặp cận minimax cho tổng pivot sau tối ưu hồi tiếp**, dùng cùng một danh sách hữu hạn cho mọi ma trận, có sai số do hiệu chuẩn. Chỉ trùng số mũ với mã hóa đường thẳng ở một khối chưa đủ để kết luận hai bài toán tương đương. Cần kiểm tra thêm các công trình MIMO dùng GMD với phản hồi hữu hạn, đặc biệt hàm mất mát và cách chọn danh sách, trước khi tuyên bố tính mới.
