# V10 · Khi nào chia sẻ phép quay tạo ra sàn sai số?

[Ghi trước](FREEZE.md) · [Bộ mã](../../../qcalib/face_rotation.py) · [Kiểm tra](../../../experiments/face_checks.py) · [Số lưu](../../../experiments/results/angular/schur/face.json) · [Đối chứng J trên mô hình thật](../shared-control/README.md)

## Trực giác

Hai hàng gần như trùng nhau tạo thành một góc rất nhỏ. Quay cả hai cùng lúc giữ nguyên góc. Trên một lưới hữu hạn, hai hướng khác nhau phải cách nhau một khoảng tối thiểu. Chọn khoảng cách thật bằng nửa khoảng tối thiểu đó. Mọi phép quay chung đều gặp thế khó, dù encoder được phép dùng vô hạn bit cho phép quay. Nếu quay riêng từng hàng, có thể mã hóa chính sai lệch nhỏ giữa hướng của hàng và điểm lưới.

## Công thức

**Bài toán.** Với $d\ge2$, $q\ge1$ nguyên, dùng $A_q=\{z/\|z\|_2:z\in\mathbb Z^d,\|z\|_\infty=q\}$. Mỗi hàng đầu vào $v_i$ có chuẩn 1. Phép giải mã là $R_{a_i}u_i$ với $u_i\in A_q$. Danh sách công khai gồm tối đa $2^B$ phần tử của $SO(d)$, chốt trước dữ liệu. Với số hàng $r$, rủi ro là inf trên danh sách, sup trên mọi bộ r hàng, min trên mã khả thi của trung bình bình phương khoảng cách Euclid. Trường hợp riêng cho từng hàng dùng B bit **mỗi hàng**, trường hợp chung áp đặt $a_1=\cdots=a_r$ với B bit **cả nhóm**. Hướng nguyên được truyền riêng. Chuẩn hóa vector là một phần của decoder.

**Mệnh đề F10.** Với hằng số chỉ phụ thuộc d, đồng đều theo q, B và số hàng,
$$
D_{\rm riêng}\asymp_d q^{-2} 2^{-2B/(d-1)},\qquad
D_{\rm chung}\asymp_d q^{-2}\quad(r\ge2).
$$
Phần dưới của kết quả thứ hai vẫn đúng nếu cho encoder truyền cả một phép quay chính xác do nó tự chọn. Đây là cận trường hợp xấu nhất trên **các hướng chạm mặt hộp**. V7 xét các pivot của mô hình dither. Ở đây không cần dither và không giả định Gaussian.

### 1. Cận dưới khi chọn riêng

Số hướng đúng bằng $(2q+1)^d-(2q-1)^d\le C_d q^{d-1}$ do mỗi tia từ gốc chỉ có một giao điểm với mặt hộp. Một danh sách chứa tối đa $2^B C_d q^{d-1}$ hướng giải mã. Một chỏm bán kính dây cung $t\le1$ chiếm tối đa $c_dt^{d-1}$ diện tích tương đối, theo tích phân $\sin^{d-2}$ tới góc $2\arcsin(t/2)$. Muốn phủ cả cầu cần $t\ge c'_d q^{-1}2^{-B/(d-1)}$. Lặp lại cùng hàng khó r lần và bình phương.

### 2. Cận trên xây dựng được, không cần tìm toàn bộ codebook

Với một hàng $v$, chọn $j$ đạt $\|v\|_\infty$. Làm tròn $z=\operatorname{round}(qv/|v_j|)$ và chuẩn hóa $u=z/\|z\|_2$. Tọa độ j chạm biên, cùng dấu với $v_j$. Dùng $\|a/\|a\|-b/\|b\|\|\le2\|a-b\|/\|b\|$ cho $a=z,b=qv/|v_j|$,
$$
\|u-v\|\le\sqrt{d-1}|v_j|/q.
$$
Đặt $w_j=0$ và $w_{-j}=(u-v)_{-j}/(u_j+v_j)$. Khi đó $\|w\|\le\sqrt{d-1}/q$. Đặt $T=e_jw^\top-we_j^\top$. Ta có $T(v+u)=v-u$ ở các tọa độ ngoài j. Tại j, dùng $(v+u)^\top(v-u)=0$ và $v_j+u_j\ne0$. Vậy $R(w)=(I-T)^{-1}(I+T)$ biến u thành v. R thuộc $SO(d)$ do T phản đối xứng và đường liên tục từ 0. Do $T^3=-\|w\|^2T$, chỉ cần $I+2(T+T^2)/(1+\|w\|^2)$.

Tốn $a=\lceil\log_2d\rceil$ bit cho j. Với $B\ge a$, lấy $h=\lfloor(B-a)/(d-1)\rfloor$ bit mỗi tọa độ khác j, lấy tâm ô đều trên đoạn $[-\sqrt{d-1}/q,\sqrt{d-1}/q]$. Sai số vector không quá $(d-1)2^{-h}/q$. Vì $R=2(I-T)^{-1}-I$ và $\|(I-T)^{-1}\|_{\rm op}\le1$, đồng nhất thức hiệu hai nghịch đảo cho $\|R(w)-R(w')\|_{\rm op}\le2\|w-w'\|$. Thu cận cần tìm. Với $B<a$ dùng đồng nhất rồi tăng hằng số theo d. Dùng đồng nhất cũng cho cận trên trường hợp chung. Không có hệ số log q trong số địa chỉ.

### 3. Cận dưới khi chia sẻ

Ánh xạ $f(u)=u/\|u\|_\infty$ trên cầu là $(\sqrt d+d)$-Lipschitz vì $\|u\|_\infty\ge1/\sqrt d$ và chuẩn vô cùng là 1-Lipschitz theo chuẩn hai. Với hai hướng khác nhau trong $A_q$, ảnh cách nhau ít nhất $1/q$. Đặt $\delta=1/((d+\sqrt d)q)$. Chọn hai hàng $x,y$ cách nhau đúng $\delta/2$. Hai hướng giải mã chung cách nhau bằng 0 hoặc ít nhất $\delta$. Tam giác đảo cho tổng hai sai số chuẩn ít nhất $\delta/2$, nên trung bình hai sai số bình phương ít nhất $\delta^2/16$. Với r lẻ lặp $\lfloor r/2\rfloor$ cặp rồi thêm một hàng, cận vẫn ít nhất $\delta^2/24$. Mọi cặp dùng cùng phép quay. Không cần giả thiết độc lập.

### 4. Miền hiệu lực

- Nếu cho phép độ dài tùy ý trên mỗi tia, chiếu lên tia giảm bình phương khoảng cách nhiều nhất hệ số 4 theo bất đẳng thức chuẩn hóa ở trên, kể cả khi chọn vector 0 (sai số 1). Tốc độ giữ nguyên. Không tính bit FP16 hay chi phí số học của chuẩn hóa vào B.
- Nếu đo lỗi bằng metric có phổ trong $[1,K]$, kẹp giữa sai số Euclid và K lần sai số đó. Khi K cố định, cùng tốc độ, không cần biết metric để dùng cận trên.
- Với mã bất đối xứng **không bắt buộc chạm mặt** ở V9, một điểm có thể nằm trên tia của vector nguyên ngắn hơn. Không dùng cận tách $1/q$. Tuy nhiên với hai tia không thẳng hàng, ít nhất một định thức con nguyên cấp hai có trị tuyệt đối từ 1. Công thức diện tích cho $\sin\theta\ge1/(dq^2)$ nếu hai vector có tọa độ trong $[-q,q]$. Hai hướng đối nhau cách 2. Lập luận cặp còn cho sàn $\Omega_d(q^{-4})$ đối với bất kỳ phép quay chung, kể cả cho phép scale riêng. Chưa có cận trên khớp cho họ rộng này. Cận không áp dụng khi được cộng offset thực tùy ý.
- Sàn chỉ nói về họ đầu vào xấu. Nó không dự đoán PPL. Không suy hằng số nhỏ khi d tăng. Cơ sở Hadamard ở V9 và phép Cayley ở đây khác nhau. Tính mới của cặp cận này còn cần phản biện độc lập.

## Bằng chứng

Đã kiểm **18.700** trường hợp mã hóa trên 25 cặp $(d,q)$ và năm độ phân giải. Sai lệch lớn nhất của kiểm tra liên tục là $6.67\cdot10^{-16}$ trở xuống. Với d=2, duyệt **toàn bộ** các hướng giải mã và đo khe góc lớn nhất g. Bán kính phủ bình phương chính xác là $4\sin^2(g/4)$. Độ dốc log cơ số 2 theo h từ 4 đến 8 nằm trong dải đã chốt ở 4/4 q. Tại h=8, bán kính bình phương của danh sách riêng nhỏ hơn cận dưới của trường hợp chung ở cả bốn q. Phép duyệt dùng encoder tối ưu trong danh sách, còn kiểm từng hàng dùng công thức địa chỉ trực tiếp. Không nhầm hai kết quả này.

## Thực thi

Chọn trục lớn nhất, làm tròn về mặt hộp, tính w, lượng tử từng tọa độ, ghép ID và truyền cùng điểm nguyên. Decoder kiểm ID dành riêng và điểm chạm biên. Mã tham chiếu lập ma trận tường minh cho phép kiểm. Có thể dùng hai phép tích với T để áp dụng cho một hàng.

## Điều kiện quyết định

PASS phép kiểm đã chốt. NOT YET cho tối ưu hằng số, lưới không bão hòa, mô hình độ rộng tăng và chi phí triển khai. Lỗi nếu decoder tra lại vector thật hoặc nếu cho phép đổi cơ sở riêng trong đối chứng dùng chung. Rà tài liệu gain–shape, spherical covering, lượng tử hóa qua nhiều lưới và [Hadamard PTQ](https://arxiv.org/abs/2402.04396) trước tuyên bố ưu tiên.

## Bàn giao

> Đọc lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback tại ideas/01-minimax-rotation/sharing-limit. Tấn công cận dưới ở phần 3, đặc biệt phân biệt chạm biên và hộp đầy đủ. Dùng lại face.json. Không áp kết quả tiệm cận để dự đoán PPL.
