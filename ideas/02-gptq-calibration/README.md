# 02 · Cái giá của calibration trong GPTQ

**Vai trò trong bài báo số 1** — Trường hợp thứ tự cố định cho biết phải trả bao nhiêu sai số khi học hồi tiếp từ mẫu hữu hạn. Dùng nó để dẫn vào bài toán [học phép quay theo khối](../../docs/QuantizeMath_Research.md) và [ngân sách bit cho phép quay](../../docs/ROTATION_PAPER.md). **PASS** cho luật hữu hạn mẫu dưới giả thiết nêu dưới đây. **PARTIAL** khi đem dự báo sang lượng tử hóa tất định trên mô hình thật.

Đọc thêm [hồ sơ bất biến theo hướng và Tyler2](angular/README.md).

## Trực giác

Ở một lớp tuyến tính, làm tròn trọng số thứ $t$ gây ra sai số đầu ra tỉ lệ với activation $x_t$. GPTQ dùng các tọa độ chưa làm tròn để bù sai số này. Nếu $x_t$ gần bằng tổ hợp tuyến tính của các tọa độ còn lại, bù rất hiệu quả. Nếu chúng độc lập, hệ số học từ mẫu hữu hạn chủ yếu khớp nhiễu. Càng nhiều tọa độ được dùng để bù, lỗi đo ngay trên calibration càng dễ đánh lừa ta.

Có hai câu hỏi riêng. Khi giữ nguyên mẫu, mô hình nhiễu làm tròn dự báo sai số tốt tới đâu? Khi đổi mẫu, ước lượng hệ số bù làm tăng sai số ngoài mẫu bao nhiêu? E1 trả lời câu đầu. Định lý 1, S2 và E2 xử lý câu sau ở các mức giả thiết khác nhau.

## Công thức

### Từ hồi tiếp đến hồi quy

Cho $W\in\mathbb R^{m\times d}$, $X\in\mathbb R^{n\times d}$, $\hat H=X^\top X/n$, $\Sigma=\mathbb E[xx^\top]\succ0$. Xét một hàng $w$ và thứ tự $1,\ldots,d$ chọn độc lập với $X$. Đặt $F=\{t+1,\ldots,d\}$, $p_t=d-t$, $S_t=\Sigma_{FF}$. Với một ma trận làm việc $A\succ0$, GPTQ dùng $b_t=A_{FF}^{-1}A_{Ft}$. Với $A=\hat H+\delta I$ đây là ridge, và $\delta=0$ cho bình phương tối thiểu (OLS) khi khả nghịch.

Gọi $\varepsilon_t=Q(\tilde w_t)-\tilde w_t$. Sau cập nhật $\tilde w_F\leftarrow\tilde w_F-\varepsilon_t b_t$, sai số cuối là $e=\sum_t\varepsilon_t c_t$, với $c_t$ có phần tử $t$ bằng 1, phần $F$ bằng $-b_t$ và phần trước bằng 0. Đặt $C$ có hàng $c_t^\top$. Dùng lưới vô hạn với bước cố định $\Delta$ và nhiễu trừ độc lập $u_t\sim U[-1/2,1/2]$, tức $Q(v)=\Delta(\mathrm{round}(v/\Delta+u_t)-u_t)$. Điều kiện theo quá khứ, mỗi sai số vẫn đều, trung bình 0 và phương sai $\Delta^2/12$. Các tích chéo triệt tiêu, nên với ma trận đánh giá $B$ cố định khi lấy kỳ vọng theo dither,

$$
R_B(X)=\frac{12}{\Delta^2}\mathbb E_\varepsilon[e^\top B e\mid X]
=\mathrm{tr}(CBC^\top)=\sum_t c_t^\top Bc_t.
$$

Dùng $B=\hat H$ để đo trong mẫu, $B=\Sigma$ cho tổng thể hoặc $B=X_v^\top X_v/n_v$ cho tập giữ lại. Với nhiều hàng có bước khác nhau, nhân tổng trace với $\sum_r\Delta_r^2/12$. Đây là đồng nhất thức đã biết, xem [Bổ đề 1 và ghi nhận Chen–Yeh](../../docs/RESEARCH.md).

### Giá phải trả để học hệ số

Đặt $\beta_t=S_t^{-1}\Sigma_{Ft}$, $D_t=\Sigma_{tt}-\Sigma_{tF}\beta_t$. Phần dư tổng thể trực giao với $x_F$, do đó

$$
c_t^\top\Sigma c_t=D_t+(b_t-\beta_t)^\top S_t(b_t-\beta_t).
$$

Với các hàng iid $\mathcal N(0,\Sigma)$, viết $y=X_{:t}=Z\beta_t+\eta$, $Z=X_{:F}$ và $\eta\sim\mathcal N(0,D_t I)$ độc lập với $Z$. Sai số OLS có hiệp phương sai điều kiện $D_t(Z^\top Z)^{-1}$. Lấy trace có trọng số $S_t$ và dùng moment nghịch đảo Wishart cho phần tăng thêm $D_t p_t/(n-p_t-1)$. Trong mẫu, phép chiếu phần dư còn $n-p_t$ bậc tự do. Cộng các bước bằng tính tuyến tính của kỳ vọng, với $n\ge d+1$,

$$
\mathbb E_X R_\Sigma=\sum_t D_t\frac{n-1}{n-1-p_t},
\qquad
\mathbb E_X R_{\hat H}=\sum_t D_t\frac{n-p_t}{n}.
$$

Nếu $\Sigma$ chéo thì $\beta_t=0$, RTN đã đạt oracle $\sum_tD_t$, nên OLS làm tăng lỗi ngoài mẫu khi $d>1$. Khi $d$ cố định và $n$ lớn, chi phí dẫn đầu là $\sum_t D_t p_t/n$. Với expert MoE, thay $n$ bằng số token thực sự được định tuyến đến expert ấy. Sự phụ thuộc giữa token làm giả thiết iid cần được kiểm riêng.

### Minimax và phạm vi áp dụng

Trên lớp Gaussian **giữ cố định các pivot $D_t$** và cho $\beta_t$ chạy tự do, giá trị minimax của $R_\Sigma$ chính là kỳ vọng OLS ở trên. Nếu $d\ge2$ và $n\le d$, giá trị vô hạn. Đây là phát biểu về trường hợp xấu nhất. Với phổ bị chặn, các [cận B1–B3](../../docs/BOUNDED_THEORY.md) mô tả một lớp khác.

Cận trên do OLS có cùng rủi ro trên cả lớp. Để thấy cận dưới trong [Định lý 2](../../docs/RESEARCH.md), tham số hóa ngược từ $d$ về 1. Likelihood tách thành tích hồi quy và prior độc lập $\beta_t\sim N(0,\tau_t^2 I)$ cho posterior độc lập. Vì $S_t$ chỉ phụ thuộc các hệ số phía sau, phần tăng Bayes ở bước $t$ bằng

$$
\mathbb E\,\mathrm{tr}\left[S_t D_t(Z^\top Z+D_t I/\tau_t^2)^{-1}\right].
$$

**Điểm cần soát khi viết bài.** Bản cũ dùng một độ rộng prior chung. Khi nó đổi, luật của $S_t$ và $Z$ cũng đổi. Cách làm chặt đề xuất là cho $\tau_1,\tau_2,\ldots,\tau_{d-1}$ lần lượt tiến ra vô hạn. Khi xử lý bước $t$, giữ prior phía sau cố định nên áp dụng được hội tụ đơn điệu. Các bước sau độc lập với $\tau_t$, còn giới hạn của bước hiện tại không phụ thuộc $S_t$ nhờ Wishart. Ở biên $n\le d$ chỉ bước đầu đã đủ cho phân kỳ. Cần phản biện độc lập lập luận này trước khi thay bản chứng minh cũ.

Khi cơ sở riêng là Haar độc lập với mẫu và phổ hội tụ trong một khoảng dương bị chặn, [Định lý 3](../../docs/RESEARCH.md) thay tổng trên bằng tích phân. Đặt $\gamma=d/n\to c\in(0,1)$, $g(s)=\int(x+s)^{-1}d\mu(x)$ và $s_\alpha g(s_\alpha)=1-\alpha$. Profile pivot $D(\alpha)=\alpha/g(s_\alpha)$ giảm theo $\alpha$. Hai trọng số trong và ngoài mẫu lần lượt tiến tới $1-c\alpha$ và $(1-c\alpha)^{-1}$. Bất đẳng thức Chebyshev cho trần tỉ số hai kỳ vọng $\log(1/(1-c))/[c(1-c/2)]$. Trần này không ràng buộc từng ma trận thật hay phép quay học trên chính $X$.

## Bằng chứng

| Kiểm tra | Kết quả đã lưu | Cách đọc |
|---|---|---|
| [S2, Gaussian, $d=20$, $n=40$](../../experiments/results/synthetic_checks_output.txt) | Mô phỏng chia lý thuyết bằng 1.00002 ngoài mẫu và 0.99986 trong mẫu. Với đầu vào đẳng hướng, GPTQ/RTN bằng 1.3761 so với 1.3763 | PASS cho kỳ vọng OLS |
| [S7, phóng một hệ số lên 100 lần](../../experiments/results/synthetic_checks_output.txt) | OLS 18.508 gần minimax 18.512. Damping tương đối 1% cho 4457.724 | Minh họa độ nhạy của ridge. Phản ví dụ lý thuyết với $\delta$ tuyệt đối cố định có giả thiết riêng |
| [E1, Granite, 510 cấu hình mỗi mức bit](../../experiments/results/expA.json) | Trung vị lỗi thật chia dự báo trên tập giữ lại là 0.992 ở 4 bit và 0.953 ở 3 bit. Độ lệch lớn nhất tương ứng 10.5% và 19.6% | Đạt dung sai 15% ở 4 bit. Đuôi ở 3 bit vượt ngưỡng |
| [E2, 4 bit, rel $10^{-4}$, $n=2d$](../../experiments/results/summary.md) | Tỉ số ngoài/trong mẫu của `q_proj` là 1.83–1.94. Ba `down_proj` cho 2.87, 2.10 và 4.88 so với trần Haar 1.85 | PARTIAL. Đầu vào sau cổng phi tuyến, dịch miền và phụ thuộc token đều có thể góp phần |
| [Kiểm tra phụ thuộc hàng](../../experiments/results/rotation/audit.txt) | Ở $n=28$, tương quan 0.7, sai lệch so với dự báo iid là +26.72% cho toàn khối và +23.24% cho bốn khối | Là bằng chứng về cơ chế trong mô phỏng quay, chưa xác định nguyên nhân của E2 |

S3 có chênh lệch giữa lời văn và [log](../../experiments/results/synthetic_checks_output.txt). Log ghi độ lệch cực đại của profile bằng 0.0458. Khi trích dẫn, dùng log và phân biệt độ lệch điểm với sai số của tích phân.

## Thực thi

Đọc [NumPy](../../qcalib/core.py), [Torch](../../qcalib/torch_ops.py) và [quy trình E1–E2](../../experiments/layerwise_validation.py). Quy ước dưới đây là tam giác trên. Khi so với T1–T2 dùng tam giác dưới, đảo đồng thời thứ tự các cột và cả hai trục của Gram.

```text
H = X.T @ X / n
A = H + rel * trace(H) / d * I
U = cholesky_upper(inverse(A))
C = U / diagonal(U)[:, None]
pred = sum(row_steps ** 2) / 12 * trace(C @ Hval @ C.T)
V = copy(W)
for t in increasing_order:
    Q[:, t] = quantize(V[:, t])
    eps = Q[:, t] - V[:, t]
    V[:, t+1:] += outer(eps, C[t, t+1:])
actual = trace((Q-W) @ Hval @ (Q-W).T)
```

Ở đây $C_{tF}=-b_t^\top$, nên phép cộng trong mã đúng dấu. Kiểm $C_{tt}=1$ và $CAC^\top$ chéo. Ghi mọi jitter khi Cholesky thất bại, vì thêm jitter thay đổi phương pháp. Chạy đối chiếu bảng từ gốc repo mà không đánh giá lại mô hình.

```bash
python experiments/summarize_results.py | diff -u experiments/results/summary.md -
```

## Điều kiện quyết định

**Nghiên cứu kế tiếp đề xuất.** Tách ảnh hưởng của phụ thuộc giữa hàng khỏi dịch miền trên `down_proj`. Tra cache và [hàng đợi](../../docs/HANDOFF.md) trước. Chốt trên dữ liệu chưa dùng để chọn hướng một so sánh ghép cặp cùng $n,d$, cùng trọng số và thứ tự. So cửa sổ liên tiếp với lấy hàng từ nhiều cửa sổ rời. Dùng hai tập đánh giá riêng cho cùng miền và khác miền. Giữ `q_proj` làm đối chứng. Dự đoán trước là khoảng cách log ngoài/trong mẫu giảm khi tách cửa sổ ở cùng miền, phần còn lại tăng khi đổi miền. Báo khoảng tin cậy theo cửa sổ và kết quả từng lớp. Không dùng lại test để chọn tham số.

- **PASS** nếu hiệu ứng ghép cặp đúng chiều trên tập mới, khoảng tin cậy theo cửa sổ loại 0 và biến đổi ở đối chứng đã được báo.
- **PARTIAL** nếu hiệu ứng chỉ xuất hiện ở một số lớp hoặc một miền.
- **NOT YET** nếu thiếu cache, thiếu cửa sổ độc lập, khoảng tin cậy còn rộng hoặc phản biện chưa xác nhận phép lấy giới hạn.
- **FAIL** chỉ khi bằng chứng ngược mạnh vẫn còn sau soát mã, cách chuẩn hóa, chiều ma trận, baseline và một thiết lập khác theo [quy tắc](../../docs/RULES.md).

## Bàn giao

[Stein-GPTQ](../09-stein-gptq/README.md) là hệ quả cho OLS. [CV damping](../10-cv-damping/README.md) là đối chứng thực nghiệm. [A1–A6](../../docs/ANGULAR_THEORY.md) xét hình dạng khi bán kính chưa biết. Không suy từ định luật Gaussian sang perplexity.

**Lời nhắc cho phiên mới**

> Mở GitHub `lhaochen118-ship-it/QuantizeMath`, nhánh `research/minimax-rotation-feedback`. Đọc `docs/RULES.md`, `ideas/02-gptq-calibration/README.md` và `docs/RESEARCH.md` III–IV. Phản biện bước giới hạn prior trong Định lý 2 bằng các độ rộng riêng, đối chiếu S2, S3, S7 và E1–E2 từ dữ liệu đã lưu. Chuẩn bị phần thứ tự cố định cho bài báo số 1. Chỉ đề xuất phép thử chưa có để tách phụ thuộc hàng và dịch miền, ghi dự đoán trước và giữ kết quả âm. Không chạy lại benchmark đã có.
