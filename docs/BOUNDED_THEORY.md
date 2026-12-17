# Hướng 1 · Minimax khi phổ có giới hạn

17/12/2026 · [Kết quả và cách tái lập](BOUNDED_RESULTS.md) · [T1 và T2 gốc](QuantizeMath_Research.md) · [Mã tham chiếu](../qcalib/bounded_rotation.py)

**Thông điệp.** Kết luận rủi ro vô hạn khi $n\le d$ của T2 phụ thuộc vào việc cho phép phổ xấu tùy ý. Khi biết $\operatorname{cond}(\Sigma)\le K<\infty$, có thể chặn rủi ro ngay cả khi Gram suy biến. Với Gaussian và $d,K$ cố định, có thể xác định cả hằng số bậc nhất. Ngoài Gaussian, chỉ kiểm soát phổ mà không kiểm soát đuôi có thể khiến mọi cỡ mẫu hữu hạn tương đương với không có dữ liệu theo nghĩa minimax. Các kết quả dưới đây là chứng minh của nhóm, đang chờ phản biện độc lập.

## Mô hình và ký hiệu

Giữ nguyên mô hình L1 của bản gốc. Dùng moment hai chưa trừ trung bình $\Sigma\succ0$ cho cả calibration và đánh giá độc lập. Partition có thứ tự $\mathcal P$ gồm các khối $J=a+1{:}a+b$, cố định trước mẫu. Với $Q=LL^\top$ và $L$ Cholesky dưới, viết $g_J(Q)=\det(L_{JJ})^{2/b}$ (đối số ở tài liệu này là SPD). Đặt $D_Q=\operatorname{diag}_J(\sqrt{g_J(Q)}I_b)$,

$$
O(Q)=\sum_J b g_J(Q),\qquad B_Q=D_Q L^{-1},\qquad
\ell_\Sigma(B)=\operatorname{tr}(B\Sigma B^\top)/O(\Sigma).
$$

$B$ tam giác **khối** dưới, $|\det B_{JJ}|=1$. L1 và GMD cho phép hiện thực metric $B^\top B$ bằng phép quay trong khối và feedback xuyên khối. $B_Q$ tối ưu tại $Q$, do AM–GM cho từng khối của $BL$. Đây là loss dither trừ độc lập trên lưới vô hạn, bước cố định. Chỉ B6 bên dưới dùng lỗi sau giải mã hữu hạn. $V$ là inf trên mọi quy tắc đo được, kể cả ngẫu nhiên, của sup kỳ vọng loss với $n$ hàng iid. Không chọn partition theo dữ liệu.

## B1 · Giá trị khi không có dữ liệu và khi đuôi không bị chặn

Với mọi partition, giá trị không có dữ liệu là

$$
1+R_d(K)=\max_{0\le j\le d,\ j\in\mathbb Z}
\frac{1+(K-1)j/d}{K^{j/d}}.
$$

**Chứng minh.** Với $B=I$ (RTN), $O(\Sigma)\ge d\det(\Sigma)^{1/d}$ theo AM–GM. Chuẩn hóa trị riêng nhỏ nhất bằng 1. Log tỷ số AM/GM là log-sum-exp trừ trung bình trên log trị riêng, lồi, nên có cực đại ở đỉnh hộp $[0,\log K]^d$. Để đạt cận, đặt $D$ chéo có trị riêng bằng căn phổ cực trị đã chia cho trung bình nhân của các căn. Khi đó $\det D=1$. GMD toàn chiều cho $C=UDV$ tam giác dưới chéo 1 với $U,V$ trực giao. Chọn $\Sigma=K^{j/d}CC^\top$. Phổ đúng như cần, mọi $g_J$ bằng nhau cho **mọi** partition. Dùng GMD ở đây để dựng đối thủ, không thay partition của quyết định.

Lấy prior hữu hạn trên các liên hợp của $\Sigma$ bởi hoán vị và đổi dấu trong từng khối. $O$ bất biến vì định thức mọi prefix kết thúc ở biên khối bất biến. Trung bình prior có dạng vô hướng từng khối, nên $I$ tối ưu cho trung bình đó. Bayes risk đúng bằng cận trên. Điều này xử lý cả quyết định ngẫu nhiên. ∎

Nếu lớp chứa mọi hỗn hợp $X=Z G/\sqrt p$, $G\sim N(0,\Sigma)$, $Z\sim\mathrm{Bernoulli}(p)$ độc lập, $0<p\le1$, thì $V=1+R_d(K)$ ở **mọi** $n$ hữu hạn. Thật vậy, với prior trên, khi tất cả các hàng bằng 0, không có thông tin nào về đối thủ. Ngoài biến cố đó loss ít nhất 1. Cận dưới cho excess bằng $(1-p)^n R_d(K)$, lấy $p\downarrow0$. Từng phân phối có mọi moment hữu hạn, nhưng không có chặn chung. Đây là phản ví dụ cho suy rộng đồng đều sang scale mixture tùy ý, không phủ định tính nhất quán tại một luật cố định.

## B2 · Tốc độ hai phía, kể cả Gram thiếu hạng

Giả sử $d\ge2$, $1<K\le K_0<\infty$, $\beta\ge3$ và $\mathbb E(u^\top X)^4\le\beta(u^\top\Sigma u)^2$ với mọi $u$. Đặt $\delta=(\sqrt K-1)/(\sqrt K+1)$. Với lớp mọi luật thỏa các điều kiện trên, $n\ge1$,

$$
\frac1{4096}\min\{\delta^2,\beta d/(3n)\}
\ \le\ V-1\ \le\
\min\{R_d(K),\,4K^4(K+1)\beta d/n\}.
$$

Hai phía cùng bậc với hằng số phụ thuộc $K_0$ vì $R_d(K)\le(K-1)^2/(4K)$ theo AM/HM (lấy trung bình $x+K/x\le K+1$). Gaussian riêng thỏa cận dưới với $\beta=3$ và cùng cận trên. Khi $K=1$ hoặc $d=1$, RTN đạt đúng 1. Không khẳng định hằng số đồng đều khi $K$ tăng vô hạn.

### Cận dưới

Đặt $l=\lfloor d/2\rfloor$, $q=d-l$, $T=\left(\begin{smallmatrix}I&0\\ A&I\end{smallmatrix}\right)$ với $A$ cỡ $q\times l$, $\Sigma=TT^\top$. Mọi $g_J=1$. Dùng hỗn hợp B1 với $p=3/\beta$ để đạt moment yêu cầu. Với Gaussian chỉ cần $p=1$. Lấy prior dấu độc lập $\pm t$ cho từng phần tử của $A$, $t=\min\{\delta/\sqrt d,1/\sqrt{np}\}/8$. Điều kiện hóa prior trên $E=\{\|A\|_{\rm op}\le\delta\}$ bảo đảm phổ vì singular value của $T$ nằm trong $[1-\delta,1+\delta]$.

Hai lưới bán kính $1/4$ trên các mặt cầu có tích kích thước tối đa $9^d$. Lấy xấp xỉ hai vector đạt norm mất tối đa nửa norm. Hoeffding cho mỗi dạng song tuyến tính cho
$\Pr(E^c)\le2\,9^d\exp(-\delta^2/(8t^2))<10^{-4}$.
Ở prior chưa cắt, hai dấu lân cận cho KL bằng $2npt^2$ do hàng hoạt động là hồi quy Gaussian với thiết kế chuẩn sau nhân $\sqrt p$. Pinsker cho TV tối đa $1/8$. Ghép các cặp lân cận, xác suất đoán sai từng dấu ít nhất $7/16$. Sai dấu tốn ít nhất $t^2$. Áp dụng bất đẳng thức này cho posterior mean của prior đã cắt, luôn nằm trong hộp dấu (mở rộng bằng 0 nếu cần). Bỏ phần ngoài $E$ mất tối đa $4lqt^2\Pr(E^c)$. MMSE có điều kiện do đó ít nhất $0.4lqt^2$.

Dưới posterior đã cắt, viết $\bar A=\mathbb E[A\mid X]$ và $V_A=\mathbb E[(A-\bar A)(A-\bar A)^\top\mid X]\preceq\delta^2 I$. Schur cho $\det\mathbb E[\Sigma\mid X]=\det(I+V_A)$. Vì $O=d$ trên prior và $|\det B|=1$, AM–GM cho Bayes excess ít nhất $\mathbb E\operatorname{tr}V_A/[d(1+\delta^2)]$ bằng cách dùng $\exp x\ge1+x$ và $\log(1+x)\ge x/(1+\delta^2)$ trên đoạn tương ứng. Thay MMSE, $lq/d^2\ge2/9$ cho cận đã nêu. ∎

### Cận trên

Chiếu $S=X^\top X/n$ theo Frobenius lên nón đóng lồi $\{Q:\exists t\ge0,\ tI\preceq Q\preceq KtI\}$. Giữ vector riêng, chặn trị riêng vào $[t,Kt]$ và tối thiểu tổng bình phương khoảng cách một chiều. Nếu $S=0$ dùng $I$, còn lại dùng $B_Q$. Phép chiếu không giãn nên $\|Q-\Sigma\|_F\le\|S-\Sigma\|_F$.

Với $Y=L^{-1}\Sigma L^{-\top}$, đặt $r_J=g_J(\Sigma)/g_J(Q)=g_J(Y)$. Khi đó

$$
0\le \operatorname{tr}(B_Q\Sigma B_Q^\top)-O(\Sigma)
=\sum_J g_J(Q)(\operatorname{tr}Y_{JJ}-br_J)
\le \lambda_{\max}(Q)(\operatorname{tr}Y-d-\log\det Y).
$$

Mỗi ngoặc không âm do Schur và AM–GM. Dùng $r\ge1+\log r$ rồi cộng, các log định thức triệt tiêu theo prefix. Chuẩn hóa $\lambda_{\min}(\Sigma)=1$. Khi $\|Q-\Sigma\|_F\le\sqrt d/2$, trung bình phổ $Q$ thuộc $[1/2,K+1/2]$, nên $\lambda_{\min}(Q)\ge1/(2K)$ và $\lambda_{\max}(Q)\le K(K+1/2)$. Ngoặc phải là phân kỳ Bregman của $-\log\det$ tại $(\Sigma,Q)$. Hessian dọc đoạn có norm tối đa $4K^2$, do đó ngoặc tối đa $2K^2\|Q-\Sigma\|_F^2$. Chia cho $O(\Sigma)\ge d$. Ngoài biến cố trên, kể cả fallback, $\|B_Q\|_{\rm op}^2\le K$, loss tối đa $K^2$, nên excess tối đa $4K^2\|Q-\Sigma\|_F^2/d$. Cuối cùng $\mathbb E\|S-\Sigma\|_F^2\le\mathbb E\|X\|^4/n\le\beta d^2 K^2/n$ cho một hàng $X$ theo Cauchy–Schwarz. Lấy cận tốt hơn giữa hai quy tắc dựa trên tham số lớp trước khi xem mẫu. ∎

## B3 · Ridge Bayes chính xác và hằng số minimax Gaussian

Giữ $d$, $\mathcal P$ và $K>1$ cố định. Đặt $\alpha_J=a+(b+1)/2-1/b$. Khi đó

$$
\lim_{n\to\infty}n(V-1)=C_{\mathcal P}(K)
=\max_{1\le u_J\le K}\frac{\sum_J b u_J\alpha_J}{\sum_J b u_J}.
$$

Tại full block được $(d+1)/2-1/d$ với mọi $K>1$. Tại singleton, các hệ số là $0,\ldots,d-1$. Giới hạn không đồng đều sát $K=1$. Kết quả này không dùng prior xấu tùy ý của T2.

**Cận trên.** Dùng T1. Với $m=n-a$, khai triển gamma cho $c_J=m-(b-1)/2+1/b-1+O_d(1/n)$. Từ công thức $h_{J,j}$ ở L3, cả trung bình cộng và nhân của các $h_{J,j}$ bằng $m^{-1}[1+(a+b+1-2/b)/m+O_d(m^{-2})]$. Do đó $\pi_J,\kappa_J=1+\alpha_J/n+O_d(n^{-2})$ đều theo $\Sigma$. Các $g_J$ thuộc đoạn phổ của $\Sigma$ do Schur và nghịch đảo. Mọi vector trong hộp đạt được bằng covariance vô hướng theo khối. Tỷ số cực đại chọn $K$ cho hệ số trên trung bình tối ưu và 1 cho phần dưới, vì dấu đạo hàm theo mỗi $u_J$. Chỉ cần sắp xếp và quét các ngưỡng. Lập luận này cũng cho sup chính xác của T1 tại $n>d$ bằng thay $\alpha_J$ bởi $\kappa_J$, không phải khẳng định minimax hữu hạn mẫu.

**Đồng nhất thức Bayes.** Chọn $\Sigma_0$ trong miền trong, $\nu>d+1$ nguyên, $\Psi=(\nu-d-1)\Sigma_0$. Lấy prior cơ sở $P=IW_d(\Psi,\nu)$, nghĩa là nghịch đảo có luật Wishart với scale $\Psi^{-1}$. Dùng prior xác suất $dP_* = O(\Sigma)dP/\mathbb E_P O(\Sigma)$. Tích phân risk chuẩn hóa theo $P_*$ triệt tiêu mẫu số oracle. Dưới $P$, posterior là $IW_d(\Psi+X^\top X,\nu+n)$ bằng nhân mật độ. Vì thế quyết định Bayes cho $P_*$ là $B_{\Psi+X^\top X}$, kể cả $n<d$. Đây là ridge ma trận cố định trước mẫu.

Với $s>d+1$, viết

$$
f_J(s)=\frac{s-d-1}{2}\prod_{i=1}^b
\frac{\Gamma((s-d+a+i)/2-1/b)}{\Gamma((s-d+a+i)/2)}.
$$

Ta có $\mathbb E_P g_J(\Sigma)=g_J(\Sigma_0)f_J(\nu)$. Thật vậy, trong Wishart của precision, lấy Schur theo các tọa độ sau $a+b$ tương đương chiếu thiết kế Gaussian ra khỏi $d-a-b$ cột cuối. Precision của prefix còn $\nu-d+a+b$ bậc tự do và scale bằng nghịch đảo của prefix $\Psi$. Khối cuối của precision này là nghịch đảo Schur cần tính, với scale bằng nghịch đảo Schur tương ứng của $\Psi$. Bartlett cho tích các moment $\chi^2$ mũ $-1/b$ như trên. Cũng áp dụng cho posterior. Lấy kỳ vọng lặp cho từng khối, Bayes risk chính xác là

$$
\mathcal B_*=
\frac{\sum_J b g_J(\Sigma_0) f_J(\nu)/f_J(\nu+n)}
{\sum_J b g_J(\Sigma_0) f_J(\nu)}.
$$

Từ $\Gamma(x+t)/\Gamma(x)=x^t[1+t(t-1)/(2x)+O(x^{-2})]$ được $f_J(s)=1-\alpha_J/s+O_d(s^{-2})$.

**Đưa prior vào lớp.** Chọn $\nu=d+2+\lceil\sqrt n\rceil$. Cắt $P_*$ theo $\operatorname{cond}(\Sigma)\le K$. Quy tắc Bayes sau cắt dùng $B_Q$ với $Q$ là posterior mean của prior **cơ sở đã cắt**, do cùng phép triệt tiêu. $Q$ thuộc nón lồi, nên $\|B_Q\|_{\rm op}^2\le K$. Risk tích phân chưa chuẩn hóa trên phần bỏ đi của quy tắc này tối đa

$$
K\,\mathbb E_P[\operatorname{tr}(\Sigma)\mathbf1_{\rm bad}]/\mathbb E_P O(\Sigma)=o(n^{-1}).
$$

Cụ thể, viết $\Sigma=(\nu-d-1)\Sigma_0^{1/2}W^{-1}\Sigma_0^{1/2}$ với $W$ Wishart chuẩn. Do khoảng cách dương tới biên, bad đòi $\|W/\nu-I\|_{\rm op}>\epsilon$ cố định. Lưới $1/4$ và Chernoff chi-square cho xác suất $O_d(e^{-c\nu})$. Mỗi phần tử chéo $\Sigma_{ii}$ có luật $\Psi_{ii}/\chi^2_{\nu-d+1}$ theo cùng lập luận prefix. Moment hai của trace bị chặn khi $\nu$ đủ lớn. Áp dụng Cauchy–Schwarz, mẫu số tiến tới $O(\Sigma_0)>0$. Vì vậy Bayes risk sau cắt ít nhất $\mathcal B_*-o(n^{-1})$ (khối lượng còn lại không quá 1). Khai triển, lấy liminf rồi supremum trên $\Sigma_0$ trong miền trong. Liên tục cho phép tiến ra biên. Kết hợp cận trên. ∎

## B4 · Giá của damping theo trace

Xét full block, $S=X^\top X/n$, $\mu=\operatorname{tr}(\Sigma)/d$, $Q=S+\lambda_n\operatorname{tr}(S)I/d$. Với $\lambda_n=h/\sqrt n$, $h\ge0$ cố định, Gaussian, $d,K$ cố định,

$$
n\,\mathbb E[\ell_\Sigma(B_Q)-1]\to
(d+1)/2-1/d+\tfrac12 h^2\operatorname{Var}_{i=1}^d(\mu/\lambda_i(\Sigma)).
$$

Phương sai ở đây chia cho $d$. Damping cố định $\lambda>0$ có giới hạn loss lớn hơn 1 với mọi phổ không phẳng. Đây là so sánh trong mô hình full block, không suy ra GPTQ hữu hạn nên dùng damping nhỏ.

**Chứng minh.** Đặt $A=\Sigma^{-1/2}Q\Sigma^{-1/2}=I+F$. Loss bằng $\det(A)^{1/d}\operatorname{tr}(A^{-1})/d$. Khai triển log-det và nghịch đảo quanh $I$ cho excess bằng $\|F-\operatorname{tr}(F)I/d\|_F^2/(2d)+O_d(\|F\|_F^3)$. Viết $W=\Sigma^{-1/2}S\Sigma^{-1/2}$. Trong $L^2$, $\sqrt n F=\sqrt n(W-I)+h\mu\Sigma^{-1}+o(1)$ theo phương sai trace. Hạng chéo kỳ vọng bằng 0 ở phần chính. Với một hàng chuẩn $z$, $\mathbb E\|zz^\top-I\|_F^2=d^2+d$ và $\mathbb E(\|z\|^2-d)^2=2d$, trừ phần trace cho $d^2+d-2$.

Để lấy kỳ vọng, chuẩn hóa phổ vào $[1,K]$. Moment bậc bốn từng phần tử $W-I$ là $O_d(n^{-2})$ do độc lập, nên phần dư trên lân cận cố định là $O_{d,K,h}(n^{-3/2})$. Xác suất ngoài lân cận giảm mũ theo lưới như B3. Với $h>0$, loss bị chặn bởi $\operatorname{cond}(A)\le K(1+d\sqrt n/h)$. Với $h=0$ dùng trực tiếp T1. Nếu damping cố định, thay $W$ bởi giới hạn $I$, dùng cùng cận có $\lambda$ cố định và AM–GM nghiêm với trị riêng nghịch đảo của $I+\lambda\mu\Sigma^{-1}$. ∎

## B5 · Co một action mà không tăng loss trong lớp

Với bất kỳ action khả thi, làm độc lập trên từng dải hàng $H=B_{J,1:a+b}$. Thứ nhất, mỗi hàng viết $(z,u)$ với $z$ trên $a$ tọa độ cũ. Co $z$ theo bán kính tới quả cầu norm $(K-1)\|u\|/(2\sqrt K)$ nếu vượt. Thứ hai, cho SVD mỏng $H=U\operatorname{diag}(\exp x)V^\top$ sau bước đầu. Chặn $x$ vào $[t,t+\log(K)/2]$ với $t$ chọn để bảo toàn tổng. Bỏ qua nếu độ rộng đã đủ nhỏ. Với mọi $\Sigma$ trong lớp, action mới có loss không lớn hơn action cũ, nghiêm nếu có thay đổi thực sự tại một trong hai bước.

**Chứng minh.** Chuẩn hóa $I\preceq\Sigma\preceq KI$. Đặt $v,w$ là các hướng đơn vị của hai phần hàng, trực giao nhờ support. Gọi $s=v^\top\Sigma v$. Từ $(\Sigma-I)(KI-\Sigma)\succeq0$,

$$
|v^\top\Sigma w|^2\le v^\top\Sigma^2v-s^2\le(s-1)(K-s).
$$

Đạo hàm theo norm của $z$ không âm sau bán kính quy định vì $\max_{1\le s\le K}\sqrt{(s-1)(K-s)}/s=(K-1)/(2\sqrt K)$. Khối chéo không đổi. Bước hai nhân trái toàn dải hàng bởi SPD có determinant 1 do tổng log không đổi. Ngưỡng tồn tại theo liên tục. Loss chưa chuẩn hóa của dải hàng bằng $\sum_i e^{2x_i} v_i^\top\Sigma v_i$ với $v_i$ là cột của $V$ đệm 0. Đi theo đoạn thẳng từ log cũ đến log mới. Mọi tọa độ giảm có đạo hàm riêng theo log ít nhất bằng mọi tọa độ tăng vì chênh log luôn ít nhất $\log(K)/2$ và trọng số thuộc $[1,K]$. Trước điểm cuối, bất đẳng thức nghiêm nếu có dịch chuyển. Tổng dịch chuyển bằng 0. Cộng theo dải hàng. ∎

Điều kiện là về **target**. Dù thuật toán nhận dữ liệu calibration tùy ý, việc thêm ridge cho calibration không tự đặt target vào lớp. Đặc biệt, khi $\Sigma=\operatorname{diag}(1,16)$, full block và $B=\operatorname{diag}(2,1/2)$, co tại $K=4$ làm tử số tăng từ 8 lên 10.

## B6 · Chứng chỉ chính xác cho sai số sau giải mã

Với hai ma trận sai số trọng số $E_0,E_1$, đặt $\Delta=E_1^\top E_1-E_0^\top E_0$. Chọn tâm $H=TT^\top\succ0$, $M=T^\top\Delta T$. Khi đó

$$
\sup_{H\preceq G\preceq KH}\operatorname{tr}(\Delta G)
=\operatorname{tr}M+(K-1)\sum_i[\lambda_i(M)]_+.
$$

Thật vậy $G=T(I+(K-1)P)T^\top$ với $0\preceq P\preceq I$. Chọn projector lên không gian riêng dương của $M$. Dấu không dương tương đương an toàn trên mọi bội dương của đoạn, tức $\operatorname{cond}(T^{-1}GT^{-\top})\le K$. Nếu kiểm tại nhiều tâm, còn an toàn trên nón lồi sinh bởi hợp các đoạn do tính tuyến tính.

**Nội suy.** Với $H(t)=S+t\operatorname{tr}(S)I/d$, chứng chỉ tại hai đầu bảo đảm mọi tâm trung gian và các tổ hợp nón của các đối thủ hai đầu. Đối với cả đoạn bất định tại một tâm trung gian, phải kiểm trực tiếp hoặc chứng minh phân rã. Không suy rộng từ phép thử endpoint.

Với một hàng, đặt $p=(e_1-e_0)T$, $q=(e_1+e_0)T$. Khi đó $M=(p^\top q+q^\top p)/2$, hai trị riêng có thể khác 0 là $(p q^\top\pm\|p\|\|q\|)/2$ (đệm 0 ở chiều 1). Công thức này cho phép lọc từng hàng sau phép nhân tam giác. Ghép các hàng thỏa điều kiện là đủ cho toàn ma trận. Điều ngược lại không đúng vì có thể có triệt tiêu. Tất cả các phép kiểm chỉ nói về MSE tuyến tính trên cùng đầu vào, không bao gồm PPL.

## Đối chiếu tài liệu

- [Gerard & Hoff](https://arxiv.org/abs/1408.0424) về equivariance, Bayes và minimax covariance. [Cai, Zhang & Zhou](https://doi.org/10.1214/09-AOS752) về tốc độ ước lượng covariance. Cần phân biệt loss và lớp tham số với B1–B3.
- [Won và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC3667751/) đã nghiên cứu chặn condition number và trị riêng. B2 dùng phép chiếu Frobenius để kiểm soát loss oracle theo khối. B5 tác động lên từng dải của action, không nhận clipping phổ tổng quát là mới.
- [QuIP](https://pmc.ncbi.nlm.nih.gov/articles/PMC11482740/), [Qronos](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8d22a09f18d9fc85dcbe6f482e13e1d7-Abstract-Conference.html) và [DRQ](https://arxiv.org/abs/2610.11226) là các đối chiếu cần thiết. DRQ đã nêu tối ưu worst-case reconstruction. B6 kiểm dấu của **chênh lệch với một payload cố định**. Công thức support function là đại số chuẩn. Chưa đối chiếu đầy đủ DRQ ở cấp định lý hoặc chạy đối chứng DRQ.
- Ưu tiên đánh giá tính mới của B1–B3 cho loss chia oracle theo partition và định lý trội B5. Không nhận ưu tiên phát minh Bayes inverse-Wishart, GMD, phép chiếu phổ, coordinate descent hay robust quantization. Không có chứng nhận độc lập về tính mới.
