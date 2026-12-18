# 05 · V3 · Tối ưu mã và scale rồi mới quay theo khối

**Thuật toán nền của bài 2.** Mục tiêu là tách ba nguồn cải thiện khi lượng tử hóa trọng số. Chúng gồm damping mạnh trong GPTQ, cập nhật lại mã và scale trên lưới hữu hạn, rồi phép quay trực giao khi mã và scale đã cố định. Trên Pythia-14M, bước thứ hai mang lại phần lớn mức giảm MSE. Phép quay khối 16 giúp giảm thêm khoảng 2,7–2,9% so với cùng mã và scale.

## Trực giác

Cho một hàng trọng số $w$ và một activation $x$. Sai số đầu ra tuyến tính là tích vô hướng giữa $x$ và sai số trọng số. Cùng một độ dài sai số có thể cho hậu quả rất khác nhau nếu đổi hướng. Gram hiệu chuẩn cho biết hướng nào cần ưu tiên, nhưng có thể thiếu mẫu ở các hướng khác. Damping mạnh thêm thành phần phạt đều mọi hướng.

GPTQ xử lý xong từng cột rồi chuyển phần sai số sang những cột còn tự do. Khi đã biết toàn bộ mã, ta có thể quay lại từng cột để tối ưu trên residual thật. Bản `matched` thực hiện việc này. Bản `block16` dùng chính `matched` làm đầu vào và chỉ học một phép quay nhỏ dùng chung cho mọi hàng. So hai bản này giúp đo riêng đóng góp của phép quay.

## Công thức

Với $W\in\mathbb R^{m\times d}$ và $X\in\mathbb R^{n\times d}$, đặt

$$
S=X^\top X/n,\quad u=\operatorname{tr}(S)/d,\quad A=S+uI,\quad
J_A(E)=\operatorname{tr}(EAE^\top)=\|XE^\top\|_F^2/n+u\|E\|_F^2.
$$

Cần $u>0$ để dùng $A\succ0$. Đặt $K=2^{b-1}-1$, $Z_{ij}\in[-K,K]\cap\mathbb Z$, $M=\operatorname{diag}(s)Z$. Một scale không âm mỗi hàng. Mốc `fixed1` dùng GPTQ theo thứ tự cột giảm dần, $s_i=\max_j|W_{ij}|/K$, hàng 0 khởi tạo scale 1.

**F1 · Cập nhật mã và scale.** Với một hàng $e=sz-w$, cực tiểu theo scale và theo một mã khi giữ các biến khác cố định lần lượt là

$$
s_*=\max(0,zAw^\top/(zAz^\top)),\qquad
z_j'=\operatorname{clip}_{[-K,K]}\operatorname{round}\left(z_j-\frac{(eA)_j}{sA_{jj}}\right).
$$

Giữ scale nếu $z=0$, giữ mã nếu $s=0$. Đổi mã thêm $t$ làm mục tiêu tăng $2st(eA)_j+s^2t^2A_{jj}$. Làm tròn điểm cực tiểu rồi chặn vào lưới cho mã tốt nhất trên tọa độ đó. Cập nhật $e$ ngay lập tức. Refit một lần trước, sau đó bốn lượt quét mỗi lượt kèm refit.

**F2 · Phép quay có kiểm giảm.** Giữ $M$ cố định, đặt $f(R)=J_A(MR-W)$, $G=M^\top(MR-W)A$ là nửa gradient. Với độ rộng $p$, lấy từng khối chéo của $R-G/L$, tính SVD $U\Sigma V^\top$ và thay bằng $UV^\top$. Đặt các phần ngoài khối bằng 0. Gọi kết quả là $P$, $D=P-R$. Vì $R$ cũng khả thi, phép chiếu gần nhất cho $2\langle G,D\rangle+L\|D\|_F^2\le0$. Kết hợp khai triển

$$
f(P)-f(R)=2\langle G,D\rangle+J_A(MD)
$$

cho thấy nếu $J_A(MD)\le0.9L\|D\|_F^2$ thì giảm ít nhất $0.1L\|D\|_F^2$ trong số học chính xác. Cận này chỉ áp dụng trên calibration. Phương pháp không bảo đảm nghiệm tối ưu toàn cục, MSE ngoài mẫu hay PPL.

**F3 · Kiểm độ bền thứ hạng.** Cho $A=LL^\top$, $T=L^\top(E_0^\top E_0-E^\top E)L$ với $E_0$ là lỗi đối chứng. Trên mọi $H=L(I+U)L^\top$, $U$ đối xứng, $\|U\|_{\rm op}\le r\le1$, chênh nhỏ nhất $J_H(E_0)-J_H(E)$ bằng $\operatorname{tr}T-r\|T\|_*$. Chéo hóa $T$ và chọn $U=-r\operatorname{sign}(T)$ đạt cận. Nếu $T=0$ hai bên hòa. Nếu trace âm thì thua ngay tại tâm. Trường hợp còn lại bán kính bảo toàn thứ hạng là $\operatorname{tr}T/\|T\|_*$. Phải kiểm Gram thật nằm trong miền trước khi viện dẫn cận.

## Bằng chứng

[Thiết kế V3](../../docs/ROTATION_V3_FREEZE.md) dùng Pythia-14M, sáu MLP up $512\times128$, bit 3 và 4, hiệu chuẩn Tiny Shakespeare tại 32768, 49152, 65536, mỗi nơi lấy $n=256,512$. Đánh giá trên 2 048 token Tiny Shakespeare từ 98304 và 2 048 token đầu WikiText-2 raw test. MSE trước GELU dùng activation gốc, chuẩn hóa theo năng lượng đầu ra tuyến tính trước bias. Có $3\times2\times2\times6=72$ cặp mỗi tập, cùng checkpoint và mẫu lồng nhau.

| Mới / đối chứng | Tiny Shakespeare | WikiText-2 |
| --- | ---: | ---: |
| matched / fixed1 | 72/72 · +18,339% | 72/72 · +14,036% |
| block16 / fixed1 | 72/72 · +21,628% | 72/72 · +16,345% |
| block16 / matched | 72/72 · +2,697% | 72/72 · +2,861% |
| block16 / Procrustes 16 | 72/72 · +3,468% | 70/72 · +1,233% |
| store16 / matched | 72/72 · +2,701% | 72/72 · +2,874% |
| corrected / fixed1 | 16/72 · −5,393% | 24/72 · −2,593% |

Các số là số thắng và trung vị $100(1-L_{\rm mới}/L_{\rm mốc})$. Không cộng các trung vị. Hai hàng về Procrustes 16 và store16 là [kiểm bổ sung V3.1](../../docs/ROTATION_V31_FREEZE.md) sau khi xem V3. Store16 làm tròn scale và $R$ sang FP16 rồi tính bằng FP64. Corrected dùng hiệu chỉnh của bài toán Gram chưa thêm ridge. Kết quả yếu của nó nhắc rằng V3 nằm ngoài giả thiết của định lý minimax có dither. F3 bao phủ **0/72** cặp block16 so matched mỗi tập dù MSE thực nghiệm đều giảm.

| Tập | Bit | PPL fixed1 | PPL matched | PPL block16 | Mức giảm so matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | 3 | 465,620 | 317,253 | 317,029 | 0,071% |
| Tiny | 4 | 228,205 | 217,123 | 216,821 | 0,139% |
| Wiki | 3 | 830,030 | 589,938 | 586,182 | 0,637% |
| Wiki | 4 | 346,854 | 328,457 | 326,386 | 0,631% |

PPL lấy exp của NLL trung bình trên 16 chuỗi, 127 target mỗi chuỗi, thay sáu ma trận đồng thời tại $n=512$ và offset 32768. Ba trong bốn khoảng bootstrap ghép theo chuỗi 95% chứa 0. Chi phí giả định lưu khối rộng $p$ bằng FP16 là $16p/512$ bit trên mỗi trọng số, tức 0,5 bit cho block16. [V4](../04-equal-memory/README.md) đã kiểm cùng dung lượng trên mô hình khác.

## Thực thi

Đọc [thuật toán](../../qcalib/finite_rotation.py), [feedback](../../qcalib/core.py), [bước lượng tử](../../qcalib/rotation_risk.py), [pilot](../../experiments/finite_pilot.py) và [đối chứng](../../experiments/finite_controls.py).

```text
S = X.T @ X / n
A = S + mean(diag(S)) * I
C = reverse_both_axes(feedback_matrix(reverse_both_axes(A)))
Q, _, s, _ = quantize(W, C, I, bits=b)
M, history = fit_codes(W, Q, s, A, K)
R = I
base = mean(diag(M.T @ M)) * mean(diag(A))
if base <= 0: return M, R
repeat 6 times:
    G = M.T @ (M @ R - W) @ A
    for j in range(60):
        L = base * 2**j
        P = polar_block(R - G / L, width=16)
        D = P - R
        if loss(M @ D, A) <= 0.9 * L * norm_F(D)**2 + tolerance:
            accept P and break
    if no accepted P: raise backtracking_error
    R = P
return M, R
```

Dung sai là $10^{-14}\max(1,f(R_0))$. Kiểm bước tăng tuyệt đối dưới $10^{-9}$ và $R^\top R\approx I$. Từ gốc repo, chỉ chạy phép kiểm nhỏ và đối chiếu JSON.

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python experiments/finite_smoke.py
python experiments/finite_audit.py | diff -u experiments/results/rotation3/summary.txt -
```

Nguồn để nối khóa `(start,n,bits,layer)` gồm [V3](../../experiments/results/rotation3/v3.json), [V3.1](../../experiments/results/rotation3/v31.json), [coverage](../../experiments/results/rotation3/coverage.json) và [tóm tắt](../../experiments/results/rotation3/summary.txt). [Báo cáo kỹ thuật](../../docs/QuantizeMath_V3.md) ghi môi trường, lệnh dựng đầu vào và giới hạn so với nghiên cứu trước. Các khóa NLL nối tên với bit, chẳng hạn `block163` chỉ block16 ở 3 bit.

## Điều kiện quyết định

**Đã chốt.** Block16 cần thắng ít nhất 48/72 và giảm trung vị ít nhất 2% trước fixed1, 1% trước matched, trên mỗi tập. PPL cần cải thiện trước fixed1 và không kém matched mỗi phép so ít nhất 3/4. Đạt các ngưỡng pilot. Tổng quát hóa còn PARTIAL, bảo đảm F3 ngoài mẫu là NOT YET.

**Giả thuyết mới, chưa chạy.** Phần lớn lợi ích của sáu bước có thể đã xuất hiện sau hai bước. Giữ matched, cùng block16 và định dạng lưu. Trên dữ liệu mới lưu đầu ra tại bước 0, 1, 2 và 6 của cùng quỹ đạo. Dùng phần calibration tách riêng để chọn quy tắc dừng. Chốt trước tỷ số trung vị giảm MSE của bước 2 so với bước 6, chỉ tính khi trung vị bước 6 dương. Đề xuất yêu cầu giữ ít nhất 90% mức giảm trên mỗi tập, PPL không tăng quá 0,2% ở ít nhất 3/4 cặp và thời gian tối ưu giảm. Ghi số lần SVD, số lần tăng $L$, thời gian và RAM. Tách chi phí hiệu chuẩn khỏi thời gian suy luận. So riêng [khởi tạo V3.2](../06-v3-2/README.md) để tránh lẫn tác dụng của số bước.

## Bàn giao

> Mở [lhaochen118-ship-it/QuantizeMath](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/research/minimax-rotation-feedback) nhánh `research/minimax-rotation-feedback`. Đọc `ideas/05-v3/README.md`, `docs/RULES.md`, `docs/HANDOFF.md` và `docs/QuantizeMath_V3.md`. Kiểm lại số từ JSON, không chấm lại pilot đã có. Đối chiếu F1, F2, F3 với mã. Nếu chưa có phép thử dừng sớm, ghi giả thuyết trước, dùng chung quỹ đạo trên tập mới và giữ matched làm đối chứng. Báo riêng MSE, PPL, chi phí và giới hạn bằng tiếng Việt.
