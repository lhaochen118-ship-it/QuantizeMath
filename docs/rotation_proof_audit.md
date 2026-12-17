# Phản biện T2 bằng hồi quy có điều kiện

**Kết luận ngày 17/12/2026.** Tôi giữ phát biểu T2 của [bản nghiên cứu](QuantizeMath_Research.md) trong lớp Gaussian định nghĩa ở đó. Dưới đây là chứng minh thứ hai do cùng tác giả thực hiện, độc lập về cách suy luận với lập luận hộp Haar. Chưa có phản biện từ một nhà nghiên cứu khác. Không dùng chứng minh này để gán tính mới cho bài hoặc suy ra tỷ lệ thắng GPTQ thực.

## 1. Bài toán và các điểm cần bác bỏ

$n$ hàng độc lập chuẩn không tâm, $d$ tọa độ, $\Sigma=TT^\top$ với $T$ tam giác dưới đường chéo dương tùy ý. $S=X^\top X=LL^\top$. Partition theo khoảng cố định. Với khối $J$ rộng $b$, $g_J(T)=|\det T_{JJ}|^{2/b}$. Mọi action quay và hồi tiếp cho $B=CR$ tam giác theo khối, $|\det B_{JJ}|=1$. Dùng lớp rộng này cho cận dưới. L1 cho phép hiện thực cận trên. Mục tiêu là minimax của kỳ vọng
$$
\ell_T(B)=\frac{\|BT\|_F^2}{\sum_J b_J g_J(T)}.
$$
Ta phải loại trừ cả quy tắc chọn B từ chính X, kể cả khi $B$ và $T^{-1}L$ tương quan. Không thể chứng minh cận dưới bằng cách tối ưu trên B bất biến rồi khẳng định tối ưu toàn cục. Hai bẫy khác là prior không chuẩn hóa và trọng số oracle phụ thuộc T.

## 2. Chứng minh bằng dãy prior xác suất thật

### A. Tham số hóa

Cho mỗi hàng quan sát, viết
$$
x_i=\beta_i^\top x_{<i}+\tau_i e_i,\qquad e_i\sim N(0,1)
$$
với các nhiễu độc lập, $\tau_i>0$. Gọi $P$ tam giác dưới đơn vị, phần trước đường chéo của hàng $i$ là $-\beta_i^\top$. Khi đó $T=P^{-1}\mathrm{diag}(\tau)$, $T^{-1}=\mathrm{diag}(\tau^{-1})P$. Điều này tham số hóa mọi T và $T_{ii}=\tau_i$. Chọn bất kỳ khối đích $J_0$. Với số nguyên $k\to\infty$ lấy prior độc lập
$$
\log\tau_i=k^2\,1_{\{i\in J_0\}}+kZ_i,\qquad
\beta_i=e^{ik^3}V_i,
$$
với $i$ là **chỉ số nguyên dương**, $Z_i,V_i$ chuẩn tắc scalar và vector $i-1$ chiều. $V_1$ rỗng. Đây là các prior proper. Ghép mọi k bằng cùng Z,V và ma trận nhiễu chuẩn $E$ kích thước $n\times d$, $X=ET^\top$. Không dựng các prior này bằng floating point.

### B. Posterior tại dữ liệu cố định

Xét $n\ge d$. Cho tham số ứng viên có dấu phẩy trên và $A'=T'^{-1}L$. Mật độ dữ liệu nhân theo i. Dùng độ đo tham chiếu $\prod_i d\beta'_i\,d\log\tau'_i$ tạm thời, không dùng nó làm prior xác suất. Trong từng hồi quy, đặt $D=L_{<i,<i}$. Từ phương trình chuẩn,
$$
\hat\beta_i=D^{-\top}L_{i,<i}^\top,\qquad
\|X_i-X_{<i}\beta'_i\|^2
=L_{ii}^2+\|D^\top(\beta'_i-\hat\beta_i)\|^2 .
$$
Đặt $a_i=L_{ii}/\tau'_i$ và $u_i=D^\top(\hat\beta_i-\beta'_i)/\tau'_i$. Chúng chính là $A'_{ii}$ và phần trước đường chéo của hàng $i$ (chuyển vị). Jacobian ở $\beta'$ bằng $(\tau'_i)^{i-1}/\det D$, còn $|d\log\tau'_i|=da_i/a_i$. Likelihood chứa $(\tau'_i)^{-n}\exp[-(a_i^2+\|u_i\|^2)/2]$. Sau đổi biến thu được mật độ tỷ lệ
$$
\prod_i a_i^{n-i}\exp[-(a_i^2+\|u_i\|^2)/2],\qquad a_i>0.
$$
Luật chuẩn hóa $\mu$ là Bartlett với $a_i^2\sim\chi^2_{n-i+1}$. Phép tính này chỉ sử dụng phân tích likelihood, không cần giả định posterior thật là Bartlett.

### C. Bỏ trọng số prior trong giới hạn

Trong phép ghép trên $L=TA_0$, với $A_0=\mathrm{chol}(E^\top E)$ cố định khi thay k. Với mỗi $A'$ thuộc support, đặt $D_0=A'A_0^{-1}$. Từ $T'^{-1}=D_0 T^{-1}$ suy ra $\tau'_i=\tau_i/(D_0)_{ii}$ và
$$
P'_{i,:}=P_{i,:}+
\sum_{r<i}\frac{(D_0)_{ir}}{(D_0)_{ii}}\frac{\tau_i}{\tau_r}P_{r,:}.
$$
Vì vậy $(\log\tau'_i-k^2 1_{i\in J_0})/k\to Z_i$. Đồng thời $\|\beta'_i-\beta_i\|/e^{ik^3}\to0$ vì từng hạng bị chặn bởi hằng số phụ thuộc $(A',E,Z,V)$ nhân $\exp[-(i-r)k^3+k^2+O(k)]$. Do đó tỷ số mật độ prior tại ứng viên so với tham số thật, gọi là $w_k(A')$, tiến tới 1. Hơn nữa
$$
0<w_k(A')\le\exp\left(\frac12\sum_i[Z_i^2+\|V_i\|^2]\right)
$$
với mọi k và $A'$. Ở bước này cố định $(E,Z,V)$, vế phải là hằng hữu hạn, chỉ tích phân theo $\mu$. Hội tụ bị chặn cho $\int w_k\,d\mu\to1$. Posterior thật tại X có mật độ $w_k/\int w_k\,d\mu$ theo $\mu$. Tỷ trọng $\omega_{J_0}(T')=b_0g_{J_0}(T')/\sum_J b_J g_J(T')$ tiến tới 1 cho từng $A'$ do chênh log scale bậc $k^2$. Không cần hội tụ đều trên support.

### D. Cận dưới không phụ thuộc quy tắc

Ở X cố định, viết $H=\mathrm{diag}_J(g_J(L)^{-1/2} I_{b_J})BL$. Lấy thành phần $J_0$ trong tổn thất posterior rồi giới hạn $A'$ vào compact $\mathcal C_m$ có đường chéo thuộc $[1/m,m]$, trị tuyệt đối các phần dưới không vượt m, $m>1$. Mọi hạng bỏ đi không âm. Đặt $q=a_0+b_0$ là cột cuối khối đích,
$$
K_{k,m}=\int_{\mathcal C_m}\frac{w_k}{\int w_k\,d\mu}
\omega_{J_0}(T')g_{J_0}(A')
[A'^{-1}A'^{-\top}]_{1:q,1:q}\,d\mu .
$$
K là SPD. Với $H_{J_0,1:q}=[U,V]$, $|\det V|=1$, phần giữ lại là $\mathrm{tr}([U,V]K_{k,m}[U,V]^\top)/b_0$. Tối thiểu theo U bằng hoàn thành bình phương, $U=-VK_{21}K_{11}^{-1}$. AM–GM cho cận dưới $(\det(K_{22}-K_{21}K_{11}^{-1}K_{12}))^{1/b_0}$. Khi $a_0=0$ dùng $K_{22}$ trực tiếp. Cận này đúng từng X và seed, kể cả khi chưa có quy tắc Bayes đạt infimum.

Trên compact, các entry có chặn nên C cho hội tụ của K đến moment Bartlett cắt. Giới hạn chéo do đối xứng đổi dấu. Schur complement và determinant liên tục trên SPD. Lấy kỳ vọng theo $(E,Z,V)$ rồi áp dụng Fatou cho cận không âm. Sup risk của mọi quy tắc ít nhất bằng risk prior với mọi k nên cận đúng cho inf-sup. Cho $m\to\infty$ bằng hội tụ đơn điệu từng entry chéo. Kết quả là trung bình nhân của $b_0$ moment đường chéo trên khối đích. Không tráo inf với giới hạn. Không giả định moment hữu hạn ở biên.

### E. Kiểm hằng số bằng phép tính khác

Tilt bởi $g_J(A')$ cho thừa số $c_J$ của L3 và thay mỗi bậc trong khối thêm $2/b$. Khai triển hàng $i$ của nghịch đảo theo đường đi nghiêm ngặt qua các chỉ số nhỏ hơn. Hai đường khác nhau trong cùng entry có ít nhất một cạnh Gaussian độc lập xuất hiện một lần, nên cross-term có kỳ vọng bằng 0 khi cố định đường chéo. Đặt $u_l=1/(n-l-1+2\,1_{l\in J}/b)$ khi mẫu số dương. Bình phương hàng có kỳ vọng bằng
$$
u_i\sum_{S\subseteq\{1,\ldots,i-1\}}\prod_{l\in S}u_l
=u_i\prod_{l<i}(1+u_l).
$$
Mỗi tập con xác định duy nhất đường giảm dần và chỉ số kết thúc. Tích rút gọn đúng $h_{J,j}$ ở L3. Suy ra cận dưới $\kappa_{J_0}=c_{J_0}\operatorname{GM}(h_{J_0})$. Chọn khối đạt max. Cận trên T1 trùng cận dưới.

Tại $n=d$, khối cuối rộng ít nhất 2 có moment nghịch đảo đường chéo cuối vô hạn, kể cả trường hợp $b=2$ phân kỳ log. Với $b=1$, đường đi từ d tới $d-1$ có bậc 2 tại $d-1$, làm moment vô hạn. Bỏ dữ liệu cho $n<d$ hoàn tất lý luận. Trường hợp scalar luôn bằng 1. ∎

## 3. Ranh giới và quyết định

- Hai chứng minh dùng chung hình học tập quyết định và Gaussian, nhưng chứng minh trên không dùng hộp bất biến, cận thể tích, tính đều trên nhóm hay định lý Hunt–Stein. Lập luận phụ thuộc prior theo k là hợp lệ vì supremum lấy trên mọi SPD.
- Cận dưới có thể sụp khi giới hạn condition number, dùng scale tùy weight hoặc cho phép cấu trúc khác ngoài feedback tuyến tính. Nếu $\mathrm{cond}(\Sigma)\le K$, RTN có tỷ số tối đa K. Do đó không có phân kỳ kiểu trên trong lớp đó.
- Số liệu đúng nhưng dễ gây ngộ nhận ở $n=d+1$ do variance vô hạn. Cần báo kỳ vọng, không gọi là hành vi điển hình.
- Xếp loại nội bộ **PASS về lập luận T2**. Chưa có kiểm chứng hình thức bằng proof assistant, phản biện bên ngoài hoặc xác nhận ưu tiên công bố. Bài toán thực nghiệm với damping được tách hẳn ở báo cáo V3.
