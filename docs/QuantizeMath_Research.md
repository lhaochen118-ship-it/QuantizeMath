# Cái giá của việc học phép quay trong lượng tử hóa có hồi tiếp

**QuantizeMath · 17/12/2026 · Bản nghiên cứu kèm chứng minh**
Tên bài dự kiến *Learning Rotations for Error-Feedback Quantization Near the Interpolation Threshold*. Đặc tả thực thi đi kèm trong `Research_Execution_Specification.md`. Mốc đối chiếu là commit `d84d8ab6fa4ba1a7c6be8a641f9fc97b93d50084` của [nhánh GPTQ](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/d84d8ab6fa4ba1a7c6be8a641f9fc97b93d50084).

**Kết luận để ra quyết định.** Ưu tiên một bài lý thuyết. Khi có đúng $d+1$ mẫu Gaussian cho $d$ chiều, thiết kế tối ưu trên covariance mẫu có tổn thất kỳ vọng so với oracle tăng như $d^2/(2e)$. Một hiệu chỉnh đường chéo Cholesky cho giá trị minimax tiến đến $e$. Nếu chỉ cho quay trong các khối có bề rộng cuối cố định, ngay cả minimax cũng tăng ít nhất tuyến tính. Đây là các kết quả dẫn xuất dưới mô hình xác định ở Part III. Hằng số lớn liên quan đến đuôi nặng, không dự báo trung vị hay perplexity. Thử nghiệm nhỏ xác nhận có vấn đề khi dùng metric mẫu trực tiếp nhưng chưa cho lý do thay GPTQ có damping tốt.

## Part I · Research landscape

### Những gì repo thực sự có

Đọc trực tiếp các đầu nhánh trên [GitHub](https://github.com/lhaochen118-ship-it/QuantizeMath/branches). `main@838af7e` chỉ có tiêu đề. `claude/elegant-sagan-r990hq@f8c7e04` đã chuyển dữ liệu bảng sang dự án khác.

| Nhánh | Kế thừa | Điểm yếu quyết định |
|---|---|---|
| [GPTQ](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/d84d8ab) | `docs/RESEARCH.md` III–IV, `qcalib/core.py`, kiểm chứng trên Granite, OLMoE, Qwen, luật Wishart cho thứ tự cố định | Định lý 2 cố định pivots, không giải phép quay học trên chính X. §5.6 trong HANDOFF cho thấy fixed rel=1 thắng CV ở 8/11 cặp WikiText‑2 và 6/11 C4. Đã tái tạo từ JSON, không chạy lại GPU. |
| [Rotation](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/fc66512) | `docs/RESEARCH.md` và `experiments/rotation_limits.py` nghiên cứu cực đại tọa độ sau quay, absmax và hạng | Thang thay đổi theo phép quay. Định lý về trace với bước cố định không tự giải absmax. |
| [CASS-Q](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/67ee02b) | `research/cassq/{HANDOFF,NEXT_RUNS,PRIOR_ART_AUDIT}.md`, proof ledger và pipeline certificate | Khoảng cách giữa certificate trạng thái và readout, overhead, rủi ro trùng DSQ theo audit. Giữ quy trình kiểm chứng và đối chứng, không nhập kết quả của SSM vào bài GPTQ. |

**Phát hiện kiểm toán.** `qcalib/torch_ops.py::stein_factors` không bảo vệ mẫu số $n-p+3\le0$ như phiên bản GPU. Khi $p=n+4$ và $0<R^2<1$, hệ số CPU có thể lớn hơn 1. Khi $p=n+3$, phép chia có thể tạo vô hạn. Bản GPU chỉ chặn mẫu số, vẫn áp dụng một heuristic khi $p\ge n$ nhưng $n-p+3>0$. Cả hai đều không được gọi là OLS trong miền này. Thuật toán mới dùng module tách riêng, không sửa âm thầm baseline cũ.

### Câu hỏi đã được giải đến đâu

Các số trong ngoặc vuông trỏ đến Part IX. Đã đối chiếu công thức trong toàn văn [1–7,10–11], gồm cả giả định, thay vì chỉ so tiêu đề.

- **PTQ từ 2023.** GPTQ [1] giảm $\|(W-Q)X^\top\|_F^2$ qua bù từng cột trên Gram làm việc. QuIP [2, Thm 1] chứng minh tính tối ưu LDLQ cho proxy đã cố định trong lớp làm tròn hồi tiếp tuyến tính. QuaRot [3] dùng tính bất biến hàm mạng và Hadamard để hạn chế outlier. Chi phí biến đổi tại inference là một phần của bài toán.
- **Sai số lan truyền và calibration.** GPTQv2 [8] xét target từ mạng gốc khi đầu vào đã bị lượng tử hóa. MaCa [4] cho thấy thống kê phụ thuộc chiều dài chuỗi. Chen–Yeh [9] đã nối hồi tiếp với hồi quy ridge và chọn damping. Đổi cách chọn fold hay thêm lưới không đủ tạo luận điểm mới ở đây.
- **Bảo đảm.** George–Saab [5, Thm 3.1] kiểm soát đồng thời cả vector lỗi phụ thuộc mẫu bằng empirical regularized loss nếu đầu vào bị chặn và regularization đủ lớn. Gaussian của bài này có support không bị chặn. Ta hỏi chính xác về kỳ vọng của một lớp quyết định bị ràng buộc, không suy ra bound xác suất cao của họ.
- **Đối thủ gần nhất.** Keung và cộng sự [6, Prop 1, §4.1] đã cho $d\det(H)^{1/d}$ và cách đạt bằng GMD với metric đã biết, cả cách thay $H$ bằng $H+\lambda I$ và vấn đề scale. Li [7, Thm 1–3] đã phân tích pivot Haar và khoảng cách rate ở high rate. Cần rà lại nhãn mới của Định lý 3 trong repo. Ta thay đổi thứ tự các lượng từ thành $\inf_{\delta(X)}\sup_\Sigma\mathbb E_X$ trên một partition cố định. Phép quay và hồi tiếp dùng chung mẫu.
- **Thống kê cổ điển.** Dicker [10, §8.2, (20)] ghi rõ hệ số Baranchik và khoảng trội OLS. Huber–Leeb [11] phân biệt tổn thất điều kiện và vô điều kiện. Minimax tam giác cho Wishart, averaging và GMD đều có lịch sử [12–15]. Phần cần kiểm tính mới là loss chia cho oracle theo khối, biên mẫu hữu hạn và hệ quả thay đổi bậc theo độ rộng khối.

## Part II · Research problem selection

Bảng xếp hạng định tính. Các cột lần lượt xét tính mới, chiều sâu, ý nghĩa, tổng quát, thực dụng, lợi thế lý thuyết và triển vọng bài độc lập. “Mới” ở đây là mức ưu tiên rà soát, chưa xác nhận quyền ưu tiên.

| Ưu tiên | Vấn đề và công cụ | Mới | Sâu | Ý nghĩa | Phạm vi | Thực dụng | Bảo đảm | Triển vọng |
|---|---|---|---|---|---|---|---|---|
| 1 | Học quay theo khối dưới thiếu mẫu. Wishart, GMD, minimax | khá | cao | cao | lớp tuyến tính | đang yếu | hằng số chính xác | cao nếu qua rà soát |
| 2 | Khép khoảng cách ridge và scale hữu hạn. Ước lượng shape, tối ưu robust | chưa rõ | cao | cao | PTQ | cao | mới có chẩn đoán | nối tiếp 1 |
| 3 | CASS-Q. Chiếu sai số trạng thái qua readout, xét Gram quan sát thay cho norm lớn nhất | chưa rõ | khá | khá | SSM | phụ thuộc kernel | chưa có cận đủ chặt | tách bài |
| 4 | Stein trên từng bước OLS. Lý thuyết quyết định | thấp | vừa | khá | Gaussian | hạn chế | đóng được conjecture | phụ lục |

Hướng 2 có mục tiêu cụ thể là ước lượng $\Sigma$ để chọn metric cho rủi ro ngoài mẫu khi có ridge. Tối ưu trên $S+\lambda I$ vô tình coi dữ liệu giả là mẫu ngẫu nhiên. Hướng 3 cần cận cho $\|\sum_t C_t e_t\|^2$ có cross-term và chi phí lưu Gram chấp nhận được. Không có cơ sở chuyển kết quả Gaussian dưới đây sang scan phụ thuộc trạng thái. Hướng 4 được giải quyết riêng ở cuối Part IV.

## Part III · Novel mathematical framework

### Định nghĩa và phạm vi

$X\in\mathbb R^{n\times d}$ gồm các hàng độc lập $\mathcal N(0,\Sigma)$, $\Sigma=TT^\top\succ0$, $T$ Cholesky dưới đường chéo dương. Dữ liệu đánh giá mới độc lập có moment hai $\Sigma$. Dùng **Gram chưa trừ trung bình** $S=X^\top X=LL^\top$. Với $n\ge d$ ma trận này khả nghịch hầu chắc chắn. Khi nhân Gram bởi hằng số dương, phương pháp không đổi.

Chia $1{:}d$ thành các khoảng $J=(a+1,\ldots,a+b)$ cố định liên tiếp, kích thước $b$. $R$ trực giao block diagonal, $C$ tam giác dưới, đường chéo 1, **cho phép hồi tiếp xuyên khối**. Quyết định $(C,R)$ đo được theo toàn bộ $X$, có thể dùng seed độc lập. Dùng vector hàng $w$, quay thành $wR^\top$, xử lý $d,d-1,\ldots,1$. Ở bước $j$, đặt $\epsilon_j=q_j-v_j$ và cộng $\epsilon_j C_{jk}$ vào $v_k$ với $k<j$. Đảo cả chỉ số khi ghép mã GPTQ của repo.

Lưới vô hạn với dither trừ độc lập $u_j\sim U[-1/2,1/2]$, $q_j=\Delta(\mathrm{round}(v_j/\Delta+u_j)-u_j)$, $\Delta>0$ cố định. Không dùng seed dither để chọn quyết định. Bước có thể riêng từng hàng nhưng được cố định trước và không phụ thuộc quyết định. Không giả định đặc tính này cho int3 hay int4 thật.

Ký hiệu $F=CR$, $F_J$ là **dải hàng** và $F_{JJ}$ là khối vuông. Đặt $g_J(T)=|\det T_{JJ}|^{2/b}$ và $O(T)=\sum_J b g_J(T)$. Loss chuẩn hóa và bài toán là

$$
\ell_T(F)=\frac{\|FT\|_F^2}{O(T)},\qquad
V_{\mathcal P}(n)=\inf_{\delta}\sup_{T}\mathbb E_{X,\delta}\ell_T(F_\delta(X)).
$$

Oracle biết $\Sigma$, tuân thủ cùng partition. Mẫu số thay đổi khi đổi partition. So sánh hai tỷ số không tự cho thứ tự của hai MSE tuyệt đối. $V$ là kỳ vọng trước khi nhìn calibration, không phải supremum có điều kiện trên từng mẫu. Không giới hạn condition number. Không cho chọn partition, hoán vị xuyên khối hay nén phi tuyến sau khi thấy dữ liệu.

## Part IV · Theoretical development

### L1 · Hình học của tập quyết định

**Mệnh đề.** Loss đầu ra một hàng sau khi lấy kỳ vọng dither bằng $\Delta^2\|FT\|_F^2/12$. Có thể tối ưu trên mọi $B$ tam giác dưới theo khối thỏa $|\det B_{JJ}|=1$. Mỗi $B$ cho một $(C,R)$ sao cho $F^\top F=B^\top B$. Giá trị oracle chưa chuẩn hóa là $O(T)$.

**Chứng minh.** Có điều kiện trên quá khứ, phần lẻ của $v_j/\Delta+u_j$ đều modulo 1. Sai số đều, trung bình 0 và phương sai $\Delta^2/12$, độc lập quá khứ bằng quy nạp. Cộng các cập nhật cho $qR-w=\epsilon CR$. Lấy trace sau khi nhân với moment hai của test thu được công thức. Đây là bước đã biết [1,2,6,9,16].

Mọi $CR$ nằm trong lớp $B$. Ngược lại theo GMD thực [12], mỗi $B_{JJ}$ khả nghịch có hai nhân tử trực giao $P_J,U_J$ để $P_JB_{JJ}U_J$ tam giác dưới với đường chéo bằng trung bình nhân singular values, tức 1. Lấy tổng trực tiếp $P,U$, đặt $C=PBU,\ R=U^\top$. Các khối dưới vẫn tùy ý, $CR=PB$. Bởi $P^\top P=I$ nên đúng metric. Có thể chọn cơ sở của mỗi eigenspace lặp bằng chiếu các vector chuẩn rồi Gram–Schmidt theo chỉ số, bảo đảm lựa chọn đo được.

Vì $BT$ tam giác khối, bình phương norm ít nhất bằng tổng norm bình phương các khối chéo. AM–GM trên bình phương singular values cho mỗi khối ít nhất $b g_J(T)$. Đặt $B=\mathrm{diag}_J(\sqrt{g_J(T)}I_b)T^{-1}$. Khi đó định thức từng khối chéo là 1, mọi khối ngoài đường chéo của $BT$ bằng 0 và cận đạt được. ∎

### L2 · Phân rã bất định của calibration

Viết $A=T^{-1}L$. Theo phân rã Bartlett, các $A_{ij},i>j$ là chuẩn tắc độc lập và $A_{ii}^2\sim\chi^2_{n-i+1}$ độc lập với nhau và phần dưới. Thật vậy, QR mỏng của $XT^{-\top}$ chuẩn tắc với đường chéo dương cho $A^\top$. Ở cột $i$, chiếu lên $i-1$ trục trước cho chuẩn độc lập, phần dư là chuẩn đẳng hướng trên $n-i+1$ chiều. Luật này không tùy quá khứ. Từ $S=TAA^\top T^\top$ suy ra $L=TA$.

Với $D(L)=\mathrm{diag}_J(\sqrt{g_J(L)}I_b)$, mọi quyết định $B$ cho
$H=D(L)^{-1}BL$, vẫn khả thi. $g_J(L)=g_J(T)g_J(A)$. Thế $BT=D(L)HA^{-1}$ vào L1 cho **đẳng thức từng mẫu**

$$
\ell_T(B)=\sum_J \omega_J(T) \frac{g_J(A)}b \|H_J A^{-1}\|_F^2,\qquad
\omega_J(T)=\frac{b g_J(T)}{O(T)}.
$$

Ở đây $H$ có thể tương quan với $A$. Chỉ được thay tích bằng kỳ vọng tách rời khi $H$ hằng hoặc ở bước chứng minh cận dưới riêng. Đây là lý do cần T2.

### L3 · Moment có trọng số

Với $n\ge d+1$, đặt $m=n-a$, $z=m+2/b$ và

$$
c_J=2\prod_{k=m-b+1}^{m}\frac{\Gamma(k/2+1/b)}{\Gamma(k/2)},\quad
h_{J,j}=\frac{n-1}{m-1}\frac{z-1}{(z-j)(z-j-1)},\quad
\bar h_J=\left(\prod_{j=1}^b h_{J,j}\right)^{1/b}.
$$

Trên chỉ số $1{:}(a+b)$, $K_J=\mathbb E[g_J(A) A^{-1}A^{-\top}]$ chéo, có đường chéo thuộc $J$ bằng $c_J h_{J,j}$. Chỉ lấy ma trận con đầu, không cần các hàng sau khối.

**Chứng minh.** Đổi $A\mapsto EAE$ với $E$ chéo dấu giữ luật và $g_J$. Chọn một dấu âm để triệt từng phần tử ngoài đường chéo. Tích $g_J(A)=\prod_{i\in J}(A_{ii}^2)^{1/b}$. Từ mật độ $\chi_k^2$, nhân $x^{1/b}$ rồi chuẩn hóa đổi bậc tự do thành $k+2/b$, nhân hằng $2^{1/b}\Gamma(k/2+1/b)/\Gamma(k/2)$. Tích các hằng bằng $c_J$.

Trong luật mới, đặt $r_i=\mathbb E\|(A^{-1})_{i,:}\|^2$, $s_i=1+\sum_{l\le i}r_l,\ s_0=1$. Hàng $i$ của nghịch đảo bằng $(e_i^\top-\sum_{l<i}A_{il}(A^{-1})_{l,:})/A_{ii}$. Chiếu lên tọa độ $i$ cho thành phần vuông góc các hàng trước. Kỳ vọng bình phương phần tổng triệt mọi tích chéo do độc lập, trung bình 0 và phương sai 1. Moment nghịch đảo $\mathbb E[1/\chi_k^2]=1/(k-2)$ khi $k>2$, vô hạn nếu không. Vậy

$$
r_i=\frac{s_{i-1}}{n-i-1+(2/b)\mathbf1_{i\in J}},\qquad s_i=s_{i-1}+r_i.
$$

Tích rút gọn cho $s_a=(n-1)/(m-1)$ rồi $s_{a+j-1}=s_a(z-1)/(z-j)$, nên $r_{a+j}=h_{J,j}$. Các mẫu số dương với giả thiết đã nêu. ∎
### T1 · Quy tắc hiệu chỉnh và rủi ro chính xác

Với $n\ge d+1$, chọn $H_*$ chéo dương với $(H_*)_{a+j,a+j}=\sqrt{\bar h_J/h_{J,j}}$. Đặt
$$
B_*(S)=D(L)H_* L^{-1},\quad
\kappa_J=c_J\bar h_J,\qquad
\pi_J=\frac{c_J}b\sum_{j=1}^b h_{J,j}.
$$

Khi đó $\mathbb E\ell_T(B_*)=\sum_J\omega_J(T)\kappa_J$. Quy tắc plug-in $B_0=D(L)L^{-1}$ tối ưu trên mẫu có kỳ vọng $\sum_J\omega_J(T)\pi_J$. Với mọi $\Sigma\succ0$, corrected trội ngặt plug-in nếu có ít nhất một khối $b>1$.

**Chứng minh.** Với $H$ cố định, L2–L3 cho kỳ vọng thành phần $J$ bằng $\mathrm{tr}(H_J K_J H_J^\top)/b$, ngầm bỏ cột sau $a+b$. Do $K_J$ chéo dương, các cột trước $J$ trong dải hàng này chỉ thêm số không âm và tối ưu khi đặt bằng 0. Phần còn lại là $\|H_{JJ}\mathrm{diag}(\sqrt{c_J h_{J,j}})\|_F^2/b$. Ràng buộc định thức và AM–GM cho cận $\kappa_J$, đạt bởi $H_*$. Thay $H=I$ cho $\pi_J$. Dãy $h_{J,j}$ tăng ngặt khi $b>1$. Với $b=1$ hai quy tắc trùng. Mọi trọng số đều dương. ∎

### T2 · Minimax trên mọi hàm của mẫu, kể cả quay thích nghi

**Định lý chính.** Nếu $d\ge2$ thì
$$
V_{\mathcal P}(n)=
\begin{cases}
\max_J\kappa_J,&n\ge d+1,\\
+\infty,&n\le d.
\end{cases}
$$
Nếu $d=1$, giá trị bằng 1 ngay cả khi không có mẫu. Với $n\ge d+1$, T1 đạt minimax. Phần khó là loại cả các quy tắc không bất biến và các phép quay chọn sau khi xem $X$.

**Chứng minh chi tiết.**

1. T1 cho cận trên. Với $n\ge d$, phân rã $X=Q L^\top$ theo QR. $Q$ có cột trực chuẩn, độc lập $L$ và luật không phụ thuộc $T$. Thật vậy QR của chuẩn tắc cho hướng của mỗi phần dư đều trên mặt cầu trực giao, độc lập độ dài và các hệ số chiếu. Nhân phải $T^\top$ vẫn giữ QR có đường chéo dương. Do đó có thể coi $Q$ và random seed là phụ trợ độc lập, tích phân trên chúng sau cùng. Không cần giả định quyết định đã được Rao–Blackwell hóa.
2. Cố định khối đích $J_0$. Viết $T=U\mathrm{diag}(e^{v_i})$, $U$ unit lower. Chọn prior hữu hạn chuẩn hóa Lebesgue trong tọa độ $(v_i,U_{ij})$ trên hộp $\mathcal B_k$ với
$$
|v_i-k^2\mathbf1_{i\in J_0}|\le k,\qquad
|U_{ij}|\le W_{ij}=\exp(4k^2(i-j)),\quad i>j .
$$
Trên cả hộp $\omega_{J_0}(T)\to1$ đều vì tỷ lệ mỗi $g_J/g_{J_0}$ khác khối bị chặn bởi $\exp(-2k^2+4k)$. Bỏ các thành phần khác trong L2 chỉ giảm loss.
3. Cố định $A$ trong tập compact $\mathcal A_m$ với đường chéo thuộc $[1/m,m]$ và trị tuyệt đối các phần dưới không quá $m$, $m>1$. Đổi biến $T\mapsto L=TA$. Ta có $v'_i=v_i+\log A_{ii}$ và
$$
U'_{ij}=U_{ij}+\sum_{r=j+1}^i U_{ir}e^{v_r-v_j} A_{rj}/A_{jj},\quad U_{ii}=1.
$$
Theo thứ tự khoảng cách $i-j$ tăng dần, Jacobian tam giác có đường chéo 1. Trên hộp, độ dịch phần dưới chia $W_{ij}$ tối đa $d m^2\exp(k^2+2k-4k^2)$. Để có **miền chung** dùng phép nghịch $L\mapsto LA^{-1}$. Tập nghịch đảo vẫn compact, nên có cùng cận với hằng thay đổi. Thu mỗi khoảng $v'$ ở hai đầu một độ dài cố định lớn hơn $\sup|\log (A^{-1})_{ii}|$ và mỗi khoảng $U'$ một tỉ lệ $C_m e^{-3k^2+2k}$. Hộp trong $\mathcal I_{k,m}$ nằm trong mọi $\mathcal B_k A$ và tỷ lệ thể tích tiến đến 1 với $m,d$ cố định.
4. Trong tích phân rủi ro prior, giữ $A\in\mathcal A_m$, đổi sang $L$, giới hạn $L$ trong hộp trong. Tất cả hạng bỏ đi không âm, dùng Tonelli. Ở $L,Q$, seed cố định, $H=D(L)^{-1}B(X)L$ **không còn phụ thuộc $A$** trong tích phân trong. Bởi vậy tích phân đối với $A$ của thành phần $J_0$ bị chặn dưới bởi
$$
\left[\prod_{i\in J_0}
\mathbb E\left[\mathbf1_{\mathcal A_m}g_{J_0}(A)\|(A^{-1})_{i,:}\|^2\right]\right]^{1/b_0}.
$$
Thật vậy compact bất biến qua đổi dấu nên ma trận moment cắt vẫn chéo dương. Áp dụng đúng AM–GM ở T1. Không chia cho xác suất compact. Nhân với $\inf_{\mathcal B_k}\omega_{J_0}$ và tỷ lệ thể tích là cận dưới cho supremum rủi ro của mọi quy tắc.
5. Lấy $k\to\infty$ trước, sau đó $m\to\infty$. Hội tụ đơn điệu từng moment đường chéo cho $\kappa_{J_0}$ khi hữu hạn. Chọn $J_0$ bất kỳ suy ra cận dưới max. Lập luận này cho phép trọng số oracle phụ thuộc $T$ nên không cần giả định loss toàn bài bất biến theo nhóm tam giác.
6. Khi $n=d$, lấy khối cuối. Nếu $b\ge2$ thì bậc tự do sau đổi luật của hàng $d$ là $1+2/b\le2$. Nếu $b=1$ thì hàng $d-1$ ngoài khối có bậc 2, kỳ vọng vô hạn lan vào hàng $d$ qua truy hồi L3. Các moment khác dương. Cận ở bước 4 tăng vô hạn. Nếu $n<d$, quy tắc tốt hữu hạn sẽ cho quy tắc ở $n=d$ bằng bỏ hàng, mâu thuẫn. Với $d=1$ không có hồi tiếp, mọi phép quay là dấu. ∎

**Điều cần phản biện độc lập.** Hộp prior cho phép covariance cực kỳ ill-conditioned. Kết luận vô hạn không đúng cho lớp có $\mathrm{cond}(\Sigma)\le K$ cố định vì RTN đã có $\ell\le K$. T2 không chứng minh GPTQ với ridge tệ trên activation thật.

### T3 · Chuyển pha ở $n=d+1$ và chi phí hạn chế bề rộng

Một khối duy nhất, $z=n+2/d$, $c=c_{1:d}$. Ta có
$$
\pi=c/(z-d-1),\qquad
\kappa=c(z-1)\Big[\prod_{j=1}^d(z-j)(z-j-1)\Big]^{-1/d}.
$$
Tại $n=d+1$, $\pi/d^2\to1/(2e)$ và $\kappa\to e$. Với khối cuối rộng $b$ cố định, $V_{\mathcal P}(d+1)\ge(d/b)\,\kappa_{\rm full}(b+1,b)$. Nếu $b=1$ vế phải bằng $d$.

**Chứng minh.** Viết $1/[u(u-1)]=1/(u-1)-1/u$ cho tổng tính $\pi$ và nhân trực tiếp để có $\kappa$. Từ khai triển Stirling có phần dư cho log Gamma, hoặc tích phân $\psi(x)=\log x+O(1/x)$ đều trên $x\ge1$, ta có
$$
\log c=\frac1d\sum_{k=2}^{d+1}\log k+O(\log d/d)=\log d-1+O(\log d/d).
$$
Cụ thể, tích phân digamma từ $k/2$ đến $k/2+1/d$ sai khác $\log(k/2)/d$ nhiều nhất $C/(dk)$ do chặn trên và định lý giá trị trung bình cho log. Hệ số 2 trong $c$ triệt $\log2$. Tích trong $\kappa$ tại ngưỡng là $\prod_{r=0}^{d-1}(r+1+2/d)(r+2/d)$. Hạng $r=0$ đóng góp $O(\log d)$ vào log. Các số hạng còn lại khác log của $d!(d-1)!$ tổng cộng $O(\log d/d)$ theo $\log(1+x)\le x$. Log tích chia $d$ bằng $2\log d-2+O(\log d/d)$. Thay vào và dùng $z-d-1=2/d$ cho hai giới hạn. Ở khối cuối $m=b+1$, chỉ thừa số $(n-1)/(m-1)=d/b$ thay đổi so với bài một khối b chiều. ∎

**T3b · Cảnh báo variance.** Với full block, $n\ge d$ và $d\ge2$, cho cả $B_*$ (khi xác định) và $B_0$, moment bậc $s>0$ của loss sau kỳ vọng dither hữu hạn đúng khi
$$ n-d+1>2s(1-1/d). $$
Phần tử cuối của $A^{-1}$ là $1/A_{dd}$. Tích với $g(A)$ cho điều kiện cần qua tích phân mật độ gần 0. Ngược lại, khai triển mỗi phần tử nghịch đảo theo đường đi chỉ số giảm nghiêm ngặt, mỗi đường dùng mỗi phần tử chéo ở mẫu nhiều nhất một lần. Với hữu hạn số hạng, $|\sum x_i|^{2s}\le N^{\max(2s-1,0)}\sum|x_i|^{2s}$. Độc lập Bartlett, mọi moment dương của các chuẩn hữu hạn, bậc tự do nhỏ nhất ở $d$, nên điều kiện cũng đủ. Tại $n=d+1$ kỳ vọng hữu hạn nhưng variance vô hạn. Không lấy bootstrap hay SE thông thường làm xác nhận trị kỳ vọng ở đây.

### T4 · Đối xứng hóa toàn khối

Lấy các $P_l$ trực giao cố định. Mỗi $M_l=P_l^\top B_*(P_l S P_l^\top)^\top B_*(P_l S P_l^\top)P_l$ có định thức 1. Đặt $\bar M=\sum_l w_lM_l$ cho trọng số dương cố định tổng 1 và $M_s=\bar M/\det(\bar M)^{1/d}$. Do logdet lõm ngặt trên SPD (đạo hàm hai theo $Z$ là $-\|M^{-1/2}ZM^{-1/2}\|_F^2$), $\det\bar M\ge1$. L1 thực hiện được $M_s$ qua một căn bậc hai. Với mọi $\Sigma$, $\mathrm{tr}(\Sigma M_s)$ không lớn hơn trung bình có trọng số, ngặt nếu metric khác nhau. Lấy kỳ vọng cho full block vì mỗi luật quay lại có cùng risk T1. Do T2, luật mới vẫn minimax. Với cặp $I$ và đảo thứ tự, tại $S=I$ hai metric khác nhau khi $d>1$, do $h$ tăng. Tính liên tục và mật độ Wishart dương trên SPD cho xác suất khác nhau dương với mọi $\Sigma$. Trội từng điểm không kéo supremum xuống. Với ridge chỉ giữ bất đẳng thức so với trung bình từng mẫu, không suy ra trội từng estimator. Không chuẩn hóa một determinant toàn cục cho partition nhiều khối.

### T5 · Đóng Conjecture 1 có sửa điều kiện

Trong ký hiệu của repo và $d\ge4$, $n\ge d+1$, Gaussian iid, thứ tự cố định, không damping, (Q), hệ số $c=(p-2)/(n-p+3)$ với $p\ge3$ và bỏ co nếu $p<3$, Stein dương trội ngặt OLS về tổng risk vô điều kiện. Với $d\le3$ hai quy tắc đồng nhất, phản ví dụ cho phát biểu ngặt không có điều kiện chiều. Kết quả **dựa trên Baranchik**, không nhận định lý thống kê này là mới.

**Chứng minh.** Dùng kết quả đã biết [10, §8.2, (20), dẫn Baranchik 1973] cho hồi quy không intercept, thiết kế có hàng Gaussian độc lập, nhiễu Gaussian độc lập phương sai dương, loss dự báo theo covariance population. Khi $p\ge3,n-p\ge2$, $(1-c\,\mathrm{RSS}/\|Z\hat\beta\|^2)\hat\beta$ có risk nhỏ hơn OLS nếu $0<c<2(p-2)/(n-p+2)$. Hồi quy cột hiện tại theo các cột tự do thỏa do công thức conditional Gaussian. $c$ ở trên nằm nghiêm trong khoảng.

Để kiểm phần dương, đặt $W=Z^\top Z$, $y=W^{1/2}\hat\beta$, $\mu=W^{1/2}\beta$. Có điều kiện theo $Z$, $y\sim N(\mu,D I)$, độc lập RSS. Quay đồng thời $y,\mu$ vào cơ sở riêng của $W^{-1/2}\Sigma_{FF}W^{-1/2}$ có trị riêng $\lambda_i>0$. Cho trước $|y_i|$ và RSS, $s=1-c\,\mathrm{RSS}/\|y\|^2$ cố định và $\mathbb E[y_i\mid |y|,\mathrm{RSS},Z]=|y_i|\tanh(|y_i|\mu_i/D)$ do tỷ số xác suất hai dấu. Trên $s<0$, risk của $sy$ trừ risk của 0 có kỳ vọng điều kiện $\sum_i\lambda_i(s^2 y_i^2-2s\mu_i\mathbb E[y_i\mid\cdot])>0$ hầu chắc chắn. Trên $s\ge0$ không đổi. Cộng theo bước bằng L1, không cần các hồi quy độc lập lẫn nhau. Có ít nhất một bước $p\ge3$ đúng khi $d\ge4$. ∎

T5 không áp dụng cho ridge, chọn thứ tự bằng chính calibration, clipping hay perplexity. Nếu dùng kết luận minimax theo Định lý 2 cũ phải giữ lớp cố định pivot của repo, khác bài T2.

### T6 · Biên giới của lý thuyết

Cho $E$ là ma trận sai số tức thời thực, $Y$ dữ liệu test theo hàng, $G=Y^\top Y/N$. Từng phép chạy kể cả clipping thỏa
$$
L_{\rm actual}=\mathrm{tr}(E^\top E FGF^\top),\quad
|L_{\rm actual}-v\,\mathrm{tr}(FGF^\top)|\le \|E^\top E-vI\|_{\rm op}\,\mathrm{tr}(FGF^\top).
$$
Từ đẳng thức telescoping L1 rồi áp dụng $-\|D\|I\preceq D\preceq\|D\|I$ cho $D=E^\top E-vI$ và trace với ma trận PSD. Có thể lấy $v=\sum_r\Delta_r^2/12$ để kiểm. Khi ít hàng hơn cột, cận có thể vô dụng vì $E^\top E$ suy biến. Với $w=(1,0)$, $C=I$, $R=I$ hoặc $R=\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)/\sqrt5$, ta có cùng metric $I$. Lưới 2-bit đối xứng ba mức absmax cho sai số 0 ở cách đầu và bình phương norm $1/5$ ở cách sau vì tọa độ thứ hai nằm giữa hai mức. Không có định lý xếp hạng int4 từ metric duy nhất.
## Part V · Proposed method

**Quy trình chuẩn.** Dùng Cholesky để tách phần đã quan sát của bất định. Hàng cuối của nghịch đảo tam giác dễ khuếch đại nhiễu khi số mẫu sát số chiều. Trước khi quay, nhân từng hàng bởi hệ số cân bằng moment **có trọng số** $\sqrt{\bar h_J/h_{J,j}}$. Tích hệ số trong khối bằng 1 nên có thể hiện thực bằng phép quay và hồi tiếp. Không cần tính Gamma khi tạo thiết kế vì hằng chung triệt tiêu.

```text
L ← lower_cholesky(XᵀX)
for (a,b) in partition:
    z ← n-a+2/b
    u[j] ← log(z-j)+log(z-j-1)             # j = 1..b
    v[J] ← exp(mean(log(diag(L)[J])) + (u-mean(u))/2)
B ← right_solve(diag(v), L)                # B L = diag(v)
P,U ← block GMD of B[J,J]                  # P B U has unit lower diagonal blocks
C ← P B U
R ← Uᵀ
return C,R
```

Gram $O(nd^2)$, Cholesky và solve $O(d^3)$, GMD các khối $O(\sum b^3)$, áp hai ma trận block diagonal vào $B$ dùng $O(d\sum b^2)$ nếu khai thác sparsity. Bản NumPy dùng nhân dense để dễ kiểm. Bộ nhớ thiết kế $O(d^2)$ ngoài dữ liệu. Mỗi token cần $O(\sum b^2)$ để quay khi chưa fuse, lưu tối đa $\sum b^2$ hệ số. Triangular feedback chỉ dùng khi đóng gói. Bản tham chiếu trả $QR$ float để chấm lỗi, không đo tốc độ kernel nén.

## Part VI · Comparison with existing research

| Thành phần | Tình trạng | Thí nghiệm hoặc phép đối chiếu có thể bác bỏ |
|---|---|---|
| Dither, LDLQ, optimal fixed metric, GMD | Đã biết [1,2,6,12,16] | Đặt $H_*=I$ phải khôi phục plug-in. |
| Thống kê Wishart và nhóm tam giác | Công cụ cổ điển [13–15,17] | Tìm biến đổi đưa loss shape có determinant 1 về entropy loss chuẩn. Riêng công thức full block có thể là hệ quả của ước lượng precision chuẩn hóa. |
| T1, T2 cho khối và T3 | Ứng viên đóng góp chính | Cần một kết quả đồng thời xử lý các định thức khối riêng, feedback xuyên khối, trọng số phụ thuộc tham số, inf trên mọi thiết kế học từ cùng mẫu. Nếu trùng, thu hẹp hoặc bỏ tuyên bố. |
| T3b và T4 | Hệ quả hữu ích, không nhận phát minh averaging | So T4 với Takemura [14]. T3b giải thích sai lầm dùng một vài nghìn lần mô phỏng ở ngưỡng. |
| T5 | Baranchik + bước phần dương + phép cộng | Kiểm Dicker (20) trước khi xem đây là câu hỏi mở. |
| T6 | Bất đẳng thức chuẩn và phản ví dụ | Đảo thứ tự xếp hạng trực tiếp trên int hữu hạn. |

**Mức kiểm mới.** Đã tìm theo cơ chế và hiện tượng với các cụm “GPTQ calibration minimax rotation”, “geometric mean decomposition error feedback”, “out-of-sample regression Baranchik”, “normalized determinant shape precision matrix minimax”, “lower triangular equivariant covariance”, “random rotation GPTQ high-rate”. Chưa tìm thấy nguyên bộ T1–T3 cho khối trong nguồn đã rà. Đây là kết luận có giới hạn. Rủi ro lớn nhất là tài liệu thống kê ước lượng shape và thiết kế MIMO có công thức tương đương. Cần kiểm thêm mục lục trích dẫn xuôi và ngược ở [6,7,12–15] và bài về generalized variance trước khi tuyên bố ưu tiên.

## Part VII · Minimal validation và kết quả đã chạy

**Nguồn tái lập.** `experiments/rotation_audit.py --repo` kiểm tra số từ `experiments/results/rotation/` và JSON cũ. Hai file `docs/ROTATION_PREDICTIONS.md` và `docs/ROTATION_FOLLOWUP.md` ghi trước mỗi lượt, không phải đăng ký bên thứ ba. Không có lượt Kaggle mới.

**A. Lý thuyết.** 16 cấu hình, mỗi cấu hình 16.000 mẫu Gram trực tiếp, hai phương pháp trên cùng X. 32/32 trung bình lệch không quá 6 SE cộng dung sai, lớn nhất 1,976 SE. Thắng theo trung bình 12/12 khi được quay, bằng nhau ở 4/4 singleton. Đó là kiểm tra code, không phải chứng minh. Các partition dùng chung mẫu trong từng cặp $n,\rho$.

| $d$ tại $n=d+1$ | Corrected / oracle | Plug-in / oracle |
|---:|---:|---:|
| 2 | 1,73205 | 2,00000 |
| 8 | 3,07888 | 16,02262 |
| 32 | 3,03029 | 206,76533 |
| 128 | 2,84356 | 3.099,65820 |
| 512 | 2,76068 | 48.622,23050 |
| 4096 | 2,72564 | 3.089.989,22070 |

Đây là **kỳ vọng giải tích**, một khối, không ridge. Không diễn giải hàng 4096 là hệ số tăng perplexity hay mức giảm điển hình.

**B. Pilot khác giả định.** Pythia‑14M [18], trọng số MLP up lớp 0, đầu vào là embedding qua post-attention LayerNorm trong kiến trúc parallel residual, tính FP64 từ trọng số FP16. Chỉ xét linear map, cùng bias nên bias triệt tiêu trong hiệu, chuẩn hóa theo năng lượng không bias. Tiny Shakespeare [19], 3 offset × 3 cỡ mẫu × 2 bit, 8.192 token chấm dùng chung cho mỗi lượt. Lặp token, số kênh 128, ridge, absmax từng hàng và làm tròn thực làm mất giả thiết T1. Không chạy forward toàn mô hình. Đây là 18 so sánh ghép cặp mỗi lượt trên **một lớp**, không phải 18 mẫu thống kê độc lập.

| Lượt và cặp A so B | A thắng theo MSE | Trung vị $100(1-L_A/L_B)$ |
|---|---:|---:|
| v1 · corrected so plug-in, cùng rel 0,01 | 18/18 | +20,80% |
| v1 · corrected khối 32 so plug-in khối 32 | 17/18 | +1,59% |
| v1 · corrected so GPTQ rel 0,01 | 0/18 | −6,47% |
| v1 · corrected so GPTQ rel 1 | 0/18 | −60,98% |
| v1 · corrected so RTN | 6/18 | −14,11% |
| v2 · plug-in so corrected, cùng rel 1 | 14/18 | +7,89% |
| v2 · symmetrized so corrected, cùng rel 1 | 17/18 | +6,42% |
| v2 · symmetrized so GPTQ rel 1 | 1/18 | −2,65% |
| v2 · symmetrized so Hadamard + GPTQ rel 1 | 6/18 | −0,59% |

v1 đạt dự đoán hẹp tại $n=160$ với 6/6 nhưng trượt tiêu chí thực dụng 0/18. Ngay cả proxy bước chung của corrected cũng thua fixed1 ở 18/18, trung vị mức tăng 50,84%. Chỉ sửa scale sẽ không giải thích hết. v2 được quyết định sau v1, dùng các đoạn khác, cả hai dự đoán thăm dò đạt. Việc rel 1 đảo ưu thế so với plug-in là bằng chứng chống ngoại suy công thức Wishart sang ridge. Không chọn kết quả đẹp của v2 thay v1.

**C. Phụ thuộc giữa các hàng.** Sau khi chốt protocol tại §7 của đặc tả, thử $X=\mathrm{chol}(K) ZT^\top$, $Z$ chuẩn tắc iid. Khi $K$ SPD đã biết và không tùy tham số, nhân trái nghịch đảo Cholesky là song ánh đưa về thí nghiệm iid. Mọi quy tắc ở một phía có quy tắc hợp thành ở phía kia với cùng risk, nên T2 không đổi nếu được phép tiền xử lý này. Trên 8 cấu hình, cả 8 mean sau whitening khớp trong ngưỡng. Ở 4 cấu hình có tương quan AR(0,7) giữa hàng, dùng Gram thô khiến risk tăng 20,84–26,72% so với dự báo iid. Không giải quyết trường hợp K chưa biết hoặc tương quan khác nhau theo kênh.

## Part VIII · Scientific assessment

**Luận điểm có thể bảo vệ.** Cùng tập calibration có thể tạo một thiết kế tối ưu trong mẫu với kỳ vọng tệ hơn theo cả bậc tăng trưởng. Có thể khắc phục dưới mô hình lý tưởng bằng hiệu chỉnh triệt ảnh hưởng các pivot thiếu bậc tự do. Chi phí hạn chế rotation còn tùy vị trí khối. Giá trị bài nằm ở định lý và phản ví dụ có dự đoán kiểm được.

**Trạng thái.** Chứng minh ở đây là bản thảo tự kiểm, chờ phản biện độc lập. Tín hiệu trên cơ chế có, ưu thế triển khai chưa có. Không dự báo xác suất được nhận từ số smoke test. Mục tiêu 90% được giữ làm mức tham vọng. Không có dữ liệu để hiệu chuẩn nó như một xác suất thực.

**Hướng kế tiếp có thể giải được.** Bỏ giả định Gram có ridge là Wishart. Với prior trên $\Sigma$ và full block, risk hậu nghiệm theo T2 dùng $K(X)=\mathbb E[\Sigma/\det(\Sigma)^{1/d}\mid X]$. Nếu moment hữu hạn SPD, metric Bayes chính xác là $\det(K)^{1/d}K^{-1}$ vì AM–GM trên $K^{1/2}MK^{1/2}$ với $\det M=1$. Kiểm với prior inverse-Wishart có scale $\Psi$ cho posterior scale $\Psi+S$. Thật vậy nếu $\Sigma=V^{1/2}Z^{-1}V^{1/2}$, $V=\Psi+S$, $Z$ Wishart đẳng hướng, thì kỳ vọng $Z^{-1}\det Z^{1/d}$ là vô hướng nhân $I$ khi hữu hạn do bất biến trực giao. Do đó metric Bayes là **plug-in trên $V$**, không thêm T1. Đây là lời giải thích khả dĩ cho v2, chưa xác lập prior mô tả activation. Không được đồng nhất $\Psi$ cố định với ridge chọn theo trace chính mẫu. Hướng bài tiếp theo là phân tích regret giữa lớp prior có kiểm soát condition number và lớp minimax không giới hạn, thay vì tìm rel tốt nhất trên test.

## Part IX · References và dữ liệu

1. Frantar và cộng sự. [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323), ICLR 2023, Algorithm 1.
2. Chee và cộng sự. [QuIP](https://arxiv.org/abs/2307.13304), NeurIPS 2023, Thm 1.
3. Ashkboos và cộng sự. [QuaRot](https://arxiv.org/abs/2404.00456), 2024, phần biến đổi Hadamard.
4. Son và cộng sự. [On the Importance of a Multi-Scale Calibration for Quantization](https://arxiv.org/abs/2602.07465), 2026.
5. George & Saab. [Generalization behavior of OPTQ and the role of regularization](https://arxiv.org/abs/2609.31560), 2026, Thm 3.1, 3.3.
6. Keung và cộng sự. [Revisiting Error Feedback for Model Quantization](https://arxiv.org/abs/2610.18139), 2026, Prop 1, §4.1.
7. Runguo Li. [How Much Does Random Rotation Help GPTQ?](https://arxiv.org/abs/2611.01669), 2026, Thm 1–3.
8. [GPTQv2: Efficient Finetuning-Free Quantization for Asymmetric Calibration](https://arxiv.org/abs/2504.02692), 2025. Dùng để phân biệt target, không dùng làm bổ đề.
9. Chen & Yeh. [Selecting GPTQ Damping from the Calibration Set by Nested-Ridge Leave-One-Out](https://zenodo.org/records/23135543). Theo bản ghi và trích dẫn trong repo, repo cũng ghi [bản 24281200](https://doi.org/10.5281/zenodo.24281200). Chưa kiểm đủ các phiên bản, L1 tự chứng minh.
10. Lee Dicker. [Dense Signals, Linear Estimators, and Out-of-Sample Prediction for High-Dimensional Linear Models](https://arxiv.org/pdf/1102.2952), v3, §8.2, (20). Nguồn đối chiếu Baranchik, *Inadmissibility of Maximum Likelihood Estimators in Some Multiple Regression Problems with Three or More Independent Variables*, Ann. Statist. 1, 312–321, 1973. Chưa đọc toàn văn bản gốc 1973.
11. Huber & Leeb. [Shrinkage estimators for prediction out-of-sample: Conditional performance](https://arxiv.org/pdf/1209.0899), Prop 1, Thm 4.
12. Jiang, Hager & Li. [The geometric mean decomposition](https://people.clas.ufl.edu/hager/files/gmd.pdf), LAA 396, 373–384, 2005.
13. Maruyama & Strawderman. [A Gaussian sequence approach for proving minimaxity: A Review](https://yuzo-maruyama.github.io/Maruyama_Strawderman_2021_JSPI.pdf), JSPI 211, 2021. Đối chiếu phương pháp prior, T2 có chứng minh riêng.
14. Takemura. [An orthogonally invariant minimax estimator of the covariance matrix of a multivariate normal population](https://doi.org/10.21099/tkbjm/1496160048), 1984.
15. James & Stein. *Estimation with quadratic loss*, Fourth Berkeley Symposium, 1961. Dùng làm bối cảnh qua [13–14].
16. Schuchman. *Dither signals and their effect on quantization noise*, IEEE Trans. Communication Technology, 1964. L1 chỉ cần dạng đều chứng minh trực tiếp.
17. Muirhead. *Aspects of Multivariate Statistical Theory*, 1982, Wishart/Bartlett. Các công cụ khác là AM–GM, QR, Tonelli, hội tụ đơn điệu, giải tích Gamma và Stirling. L2–L3 đã dẫn xuất moment cần dùng.
18. [EleutherAI/pythia-14m](https://huggingface.co/EleutherAI/pythia-14m) và [mã GPT-NeoX](https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/models/gpt_neox/modeling_gpt_neox.py).
19. [Tiny Shakespeare, char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare). Checksum của từng đầu vào được chốt trong script pilot.
20. [Q-Mamba](https://doi.org/10.18653/v1/2025.findings-acl.551). Phần DSQ dựa trên audit của nhánh CASS-Q, chưa kiểm tương đương từng công thức.
