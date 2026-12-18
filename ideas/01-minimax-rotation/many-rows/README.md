# V15 · Khi số hàng không bị chặn

[Chốt](FREEZE.md) · [Kiểm toán](../../../experiments/audit15.py)

## Trực giác

V14 cố định r hàng trước khi tăng q. Ở một ma trận rộng, r có thể tăng theo q. Điều gì còn đúng nếu đối phương được chọn cả số hàng? Khi đó các hướng trải gần đều trên cầu là đủ khó. Lỗi trung bình của một lưới sau quay do các lỗ thưa chi phối ở chiều thấp.

## Công thức

Đặt $n=d-1$, $\rho=q^{-1-1/n}$, $A_q$ là các hướng chuẩn hóa của vector nguyên khác không trong hộp bán kính q theo chuẩn vô cùng. Với tập mã hữu hạn A, viết $f_A(x)=\operatorname{dist}(x,A)^2$ theo khoảng cách dây cung và $\sigma$ là xác suất đều trên cầu. Khi đó
$$\sup_{r\ge1}\ \sup_{x_1,\ldots,x_r}\ \min_{U\in SO(d)}\frac1r\sum_i f_A(Ux_i)=\int f_A\,d\sigma.$$
Cận trên bằng trung bình theo U Haar. Với cận dưới, chia cầu thành ô đường kính nhỏ, làm tròn khối lượng từng ô thành tỷ lệ nguyên có mẫu chung lớn và lặp điểm đại diện tương ứng. Sai số cầu phương đều theo U bởi mọi hàm $f_A(U\cdot)$ bị chặn bởi 4 và 4-Lipschitz. Cho đường kính và tổng sai số khối lượng về 0. Không trao đổi min và sup tùy ý.

**Mệnh đề M15.** Với $A=A_q$, giá trị trên có bậc
$$\Theta_d\begin{cases}q^{-3}&d=2\\q^{-3}\log(2q)&d=3\\q^{-2d/(d-1)}&d\ge4.\end{cases}$$

**Đổi tọa độ.** Lấy đối xứng dấu và hoán vị, viết $x=(1,s)/\|(1,s)\|$ với $s\in[0,1]^n$. Có thể sắp xếp mã cùng thứ tự tọa độ với x để tăng tích vô hướng, vì vậy đủ xét mã có tọa độ đầu lớn nhất và các tọa độ khác không âm. Đó chính là ảnh của $a/b$ với $1\le b\le q,0\le a_i\le b$. Phép đổi là song Lipschitz với hằng số phụ thuộc d theo đạo hàm và theo nghịch đảo $s_i=x_{i+1}/x_1$, $x_1\ge1/\sqrt d$. Mật độ của s tỷ lệ với $(1+\|s\|^2)^{-d/2}$ bị chặn trên và dưới. Khoảng cách tới tập Farey trên torus bằng khoảng cách tới các phân số trong hộp do tọa độ có thể làm tròn về bội $1/b$ gần nhất ngay trong hộp.

**Cận trên.** Dùng [Marklof, Smallest denominators, §5, (5.7)](https://arxiv.org/pdf/2310.11251#page=13) với miền cả hộp, chuẩn Euclid. Đặt $D=\operatorname{dist}(x,A_q)$. Vì số điểm Farey có bậc $q^{n+1}$, đổi các hằng số theo d cho
$$\Pr(D>t\rho)\le\min(1,C_dt^{-n}).$$
Làm tròn mẫu q cho $D\le C_d/q$. Tích phân $2\rho^2\int_0^{C_d q^{1/n}}t\Pr(D>t\rho)\,dt$ cho ba bậc đã nêu. Proposition 10 của Marklof bao phủ trực tiếp moment bậc hai khi $n>2$ trong tọa độ Farey. Không nhận kết quả đó là mới.

**Cận dưới.** Phủ bởi tối đa $(2q+1)^d$ chỏm bán kính $c_d\rho$ nhỏ để lại ít nhất nửa cầu, đủ khi $n>2$. Khi n=1, khoảng $[1/(4q),1/(2q)]$ cách mọi phân số mẫu không quá q ít nhất $1/(4q)$. Khi n=2, với H nguyên dương xét mọi cặp nguyên dương nguyên tố cùng nhau $h\in[1,H]^2$. Có ít nhất $(2-\pi^2/6)H^2$ cặp do chặn hợp trên ước chung từ 2 trở lên. Dưới độ đo đều trên khối, sự kiện $E_h$ là phần lẻ $h\cdot s$ thuộc $[1/(4q),1/(2q)]$. Các sự kiện độc lập từng đôi do hai hàng nguyên khác nhau không song song tạo tự đồng cấu toàn ánh của torus và đẩy Haar thành Haar. Mỗi sự kiện có xác suất $1/(4q)$. Với $H\le\sqrt q$, Bonferroni cho xác suất hợp ít nhất $cH^2/q$. Trên hợp, với mọi $a/b$, $b\le q$, giá trị $h\cdot(a/b)$ là bội $1/b$. Vì thế sai số Euclid ít nhất $1/(4\sqrt2 qH)$. Lấy H là lũy thừa hai. Tích phân đuôi trên các khoảng rời $[c'/(2qH),c'/(qH)]$ đóng góp ít nhất $c''q^{-3}$ mỗi khoảng, có bậc $\log q$ khoảng. Đổi về cầu giữ bậc.

**Phạm vi.** M15 không thay định lý V14 cho r cố định. Một phép quay chính xác chung được phép tùy theo dữ liệu. Log là log tự nhiên, hằng số không đồng đều theo chiều.

## Bằng chứng

Kaggle CPU, bốn chiều từ 2 tới 5 đều qua ngưỡng. Hệ số góc log–log lần lượt −3,005, −2,832, −2,606 và −2,464. Kiểm số hữu hạn không tách được chắc chắn log với lũy thừa gần nó. Tính mới tổ hợp chưa có xác nhận độc lập.

## Thực thi

[Mã](../../../experiments/kaggle/qm15_moment.py) và [64 trung bình khối mỗi điểm](../../../experiments/results/angular/schur/moment15.json). Với mỗi mẫu b duyệt toàn bộ, xấp xỉ tối ưu trong tọa độ tỷ số bằng làm tròn bs rồi chia b. Dùng 65536 điểm ngẫu nhiên chung qua các q của từng d. Đây là khoảng cách trên tọa độ tỷ số, tương đương đến hằng số với khoảng cách dây cung.

## Điều kiện quyết định

PASS kiểm số 4/4. Chưa có cận chuyển pha theo r hữu hạn. Không áp dụng bậc này cho bộ mã buộc chạm biên hoặc lưới affine có scale học được.

## Bàn giao

> QuantizeMath, nhánh research/minimax-rotation-feedback. Kiểm lại M15 và [fixed-bank](../fixed-bank/README.md), đặc biệt biên moment n=2, chứng minh cận dưới và khác biệt giữa một danh sách công khai với danh sách tối ưu từng đầu vào.
