# 01A · V8 — Cân bằng phương sai bằng mặt phẳng tọa độ

Paper 1, phụ lục xây dựng mã. [Chốt trước](FREEZE.md) · [Chứng minh tổng quát P](../../../docs/PIVOT_THEOREM.md) · [Mã](../../../qcalib/plane_code.py) · [Kết quả](../../../experiments/results/angular/plane.md).

## Trực giác

Ở V7.1, trong không gian còn $m$ chiều, cần một vector đơn vị $v$ để $v^\top A v$ gần $g=\det(A)^{1/m}$. Bộ giải cũ phải chỉ rõ cung nào trên một lưới cầu, rồi mới mã hóa vị trí trên cung. Với khối 4 và K=4, riêng địa chỉ đã chiếm 23 bit trong số 32. Nếu chỉ cần vector dạng $\cos\theta\,e_i+\sin\theta\,e_j$, địa chỉ là tên một cặp tọa độ. Trong bốn chiều có 6 cặp, trong ba chiều có 3, ở hai chiều chỉ 1. Tổng chi phí địa chỉ giảm xuống $\lceil\log_2 6\rceil+\lceil\log_2 3\rceil+0=5$ bit. Mỗi góc còn được 9 bit thay cho 3.

Không được mặc nhiên lấy hai trị riêng lớn và nhỏ nhất. Vector riêng thường dày đặc, decoder không có cơ sở đó. Bổ đề sau bảo đảm **có cặp trong cơ sở công khai hiện tại**, kể cả khi các phần tử đường chéo đều lớn hơn $g$.

## Công thức

**Bổ đề mặt phẳng.** Với $A\succ0$ không vô hướng, $m\ge2$, $\operatorname{cond}(A)\le K$ và $K>1$, điều kiện đủ là

$$
\frac{\sqrt m}{2}\left(\frac{K\log K}{K-1}-1\right)<1 .
$$

Khi đó có hai chỉ số để ma trận con chính tương ứng của $A-gI$ có định thức âm. Điều kiện đúng cho $m\le4,K\le4$ vì $(4\log4)/3-1<1$. Trường hợp vô hướng chọn trục tùy ý.

**Chứng minh.** Viết $H=A/g-I$ có các trị riêng $y_i=e^{t_i}-1$ với $\sum t_i=0$, độ rộng dãy $t_i$ không quá $\log K$. Dùng $h(t)=1/t-1/(e^t-1)$ và $h(0)=1/2$. Hàm dương, không tăng do $h'(t)=1/(4\sinh^2(t/2))-1/t^2\le0$ và giới hạn ở dương vô hạn là 0. Vì $y_i t_i\ge0$,

$$
\operatorname{tr}H=\sum_i(y_i-t_i)=\sum_i h(t_i)y_i t_i
\le h(-\log K)\|H\|_F\sqrt{\sum_i t_i^2}.
$$

Dãy có trung bình 0 và nằm trong $[a,b]$ nên $\sum_i t_i^2/m\le-ab\le(b-a)^2/4$ bằng cách cộng $(t_i-a)(b-t_i)\ge0$. Suy ra $0\le\operatorname{tr}H<\|H\|_F$ theo điều kiện đủ. Nhưng tổng mọi định thức con chính cấp hai là $((\operatorname{tr}H)^2-\|H\|_F^2)/2<0$. Chọn một hạng âm. Hai trị riêng trên mặt phẳng đó kẹp 0, nên có hướng đạt $g$. ∎

**Kiểm tra chéo riêng cho m ≤ 4.** Có thể tránh hàm $h$. Phổ của $H$ nằm trên $4^{-3/4}-1$. Trên khoảng đó $\log(1+y)>y-y^2$ trừ $y=0$, xét đạo hàm $y(1+2y)/(1+y)$ và giá trị ở đầu trái. Cộng theo trị riêng cho $\operatorname{tr}H<\|H\|_F^2$. Theo cực trị AM/GM của B1, $\operatorname{tr}H\le\max_{j=0,\dots,m}(m+3j)/4^{j/m}-m\le1$ cho $m=2,3,4$. Vậy $(\operatorname{tr}H)^2<\|H\|_F^2$.

**Phản ví dụ.** Với $A=I-(1-1/64)\mathbf1\mathbf1^\top/4$, trung bình nhân bằng $64^{-1/4}$, nhưng trị riêng nhỏ nhất trên mọi mặt phẳng tọa độ bằng $1-(1-1/64)/2$, lớn hơn mức cần tìm. Không áp dụng mã này cho mọi $K$ nếu thiếu fallback. Chặn phổ của proxy có thể đổi hướng tối ưu trên target thật.

**Từ bổ đề sang bộ mã.** Trên cặp $(i,j)$,

$$
q(\theta)=c+a\cos(2\theta)+b\sin(2\theta),\quad
(c,a,b)=((A_{ii}+A_{jj})/2,(A_{ii}-A_{jj})/2,A_{ij}).
$$

Đặt $r=\sqrt{a^2+b^2}$. Nếu $r>0$ và $|g-c|\le r$, hai nghiệm là $(\operatorname{atan2}(b,a)\pm\arccos((g-c)/r))/2$ modulo $\pi$. Thử hai điểm lưới cạnh mỗi nghiệm. Nếu $r=0$ thì dùng 0 khi $g=c$. Ma trận trực giao hoàn thiện bằng vector vuông góc trong cặp rồi các trục còn lại theo thứ tự tăng. Sau Schur complement, phổ vẫn nằm trong khoảng ban đầu nên lặp được đến chiều 2. Hàm $q$ có đạo hàm bị chặn bởi độ rộng phổ. Do đó sai số pivot là $O((K-1)2^{-h})$ với $h$ bit/góc sau chuẩn hóa. Tích pivot cố định triệt hạng tuyến tính, cho cùng số mũ P3 với chi phí địa chỉ mới. Đây là cận đủ, chưa chứng minh 5 bit là nhỏ nhất.

## Bằng chứng

- Kiểm 384 ma trận gồm vô hướng, phổ trùng và phổ đều log ở chiều 2–4. Sai lệch đại số lớn nhất dưới $10^{-14}$. [JSON](../../../experiments/results/angular/plane.json).
- Khi biết ma trận thật ở 32 bit, thắng mã V7.1 trong 128/128 và Givens đã tinh chỉnh trong 126/128. Trung vị excess lần lượt là $1.34\cdot10^{-7}$ của V8, $1.26\cdot10^{-4}$ của V7.1 và $1.14\cdot10^{-5}$ của Givens. Tại 68 bit, gần giới hạn số FP64, chỉ so bằng dung sai đã chốt.
- Với 256 mẫu, ở 32 bit chỉ thắng Givens 66/128 và trung vị excess cao hơn một chút. Có thể hết lợi ích từ độ chính xác rotation khi covariance còn nhiễu.
- Cơ sở liên quan gồm [GMD cổ điển](https://doi.org/10.1016/j.laa.2004.09.018), [k-locally PSD](https://arxiv.org/abs/2012.04031), [lượng tử góc Givens](https://link.springer.com/article/10.1186/1687-1499-2012-200). Không nhận dạng đồng nhất thức minor hay Givens là mới. Cần đối chiếu riêng điều kiện đủ theo K, m và cách dùng nó trong bộ mã.

## Thực thi

```text
normalize SPD proxy and verify condition ≤ 4
for m from d down to 2:
    enumerate coordinate pairs and roots on their projective circles
    select a feasible dyadic angle minimizing absolute pivot error
    append the fixed-width pair address and angle index
    update the Schur complement in the specified residual basis
decode each chosen row from the integer alone and recompute feedback
```

Xem [script](../../../experiments/plane_study.py). Dùng seed của [control.json](../../../experiments/results/angular/control.json) để dựng chính xác cùng đầu vào, chỉ chạy phương pháp mới. Kiểm số liệu đã có bằng lệnh ở [đặc tả](../../../docs/ANGULAR_REPRO.md). Không mất metadata để truyền ma trận ước lượng.

## Điều kiện quyết định

PASS bộ mã ở miền biết target và 32 bit theo kế hoạch. PARTIAL nếu dùng để cải thiện lượng tử hóa mô hình. NOT YET cho K lớn hoặc khối rộng. Dừng claim khi có bit ngầm, pivot sai bracket hoặc thuật toán cần decoder truy cập Gram. Thử fallback P3 hoặc thay cặp bằng không gian con ba chiều trước khi đánh giá thất bại rộng hơn.

## Bàn giao

> Trên lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback, đọc ideas/01-minimax-rotation/plane-code, định lý P và kết quả V8. Tìm điều kiện sắc cho phép chọn mặt phẳng qua các minor hai chiều. So với mã hóa góc GMD có cùng ngân sách. Không chạy lại 128 cell đã báo. Tạo thư mục mới khi mở biến thể.
