# 09 · Stein-GPTQ và phép co hệ số bù

**Vai trò trong bài báo số 1** — Đưa T5 vào phụ lục như hệ quả của Baranchik cho hồi tiếp tuyến tính. **PASS** cho kết luận vô điều kiện khi dùng OLS đúng giả thiết. **PARTIAL** cho Stein kết hợp damping trên mô hình thật. **NOT YET** cho việc thay CV bằng một hệ số damping cố định kèm Stein.

## Trực giác

GPTQ học cách dùng những cột còn tự do để bù lỗi làm tròn. Nếu dữ liệu chỉ giải thích được một phần nhỏ biến thiên của cột hiện tại, nhân hệ số bù với một số trong $[0,1]$ có thể tránh học cả nhiễu. Phép co này giữ nguyên lưới trọng số và chỉ tác động đến những cột sẽ lượng tử hóa tiếp.

Ở đây có ba phép so sánh. Lý thuyết so Stein với OLS. E4 so lượng tử hóa 4 bit với damping gần 0. E6 đo perplexity khi kết hợp Stein với ridge chọn bằng CV. Kết quả của từng phép so sánh có phạm vi riêng.

## Công thức

Cho $X\in\mathbb R^{n\times d}$ có các hàng iid $N(0,\Sigma)$, $\Sigma\succ0$. Cố định thứ tự độc lập với $X$. Tại bước $t$ đặt $F=\{t+1,\ldots,d\}$, $p=d-t$, $Z=X_{:F}$, $y=X_{:t}$. Mô hình điều kiện là $y=Z\beta+\eta$, $\eta\sim N(0,D I)$ độc lập $Z$. Với $S=\Sigma_{FF}$, $\beta=S^{-1}\Sigma_{Ft}$ và $D=\Sigma_{tt}-\Sigma_{tF}\beta$, đóng góp của bước này vào rủi ro [GPTQ có dither trừ](../02-gptq-calibration/README.md) sau khi chia $\Delta^2/12$ là

$$
D+(b-\beta)^\top S(b-\beta).
$$

Giả sử OLS không damping, $n\ge d+1$. Đặt $G=Z^\top Z$, $\hat\beta=G^{-1}Z^\top y$, $\mathrm{RSS}=\|y-Z\hat\beta\|^2$, $q=\|Z\hat\beta\|^2$. Trực giao phần dư cho $\|y\|^2=q+\mathrm{RSS}$. Với $H=X^\top X/n$, hàng hồi tiếp $c_t^\top$ có 1 ở $t$ và $-\hat\beta^\top$ trên $F$, nên $\mathrm{RSS}=n c_t^\top Hc_t$. Như vậy

$$
R_t^2=1-\frac{c_t^\top Hc_t}{H_{tt}},\qquad
\frac{\mathrm{RSS}}q=\frac{1-R_t^2}{R_t^2},\qquad b=s_t\hat\beta,
$$

$$
s_t=\begin{cases}
\displaystyle\max\left(0,1-\frac{p-2}{n-p+3}\frac{1-R_t^2}{R_t^2}\right), & p\ge3,\\
1,&p<3.
\end{cases}
$$

$R_t^2$ dùng hồi quy không hệ số chặn. Nếu $q=0$ thì nghiệm OLS bằng 0 khi $G$ khả nghịch. Với ridge, phép phân rã trực giao trên mất hiệu lực. Công thức dùng $c_t^\top Hc_t$ khi $c_t$ lấy từ ridge là biến thể thực nghiệm.

### Vì sao giả thuyết cũ đã được khép lại

[RESEARCH IV.5](../../docs/RESEARCH.md) có cận điều kiện trên một số thiết kế và ghi Conjecture 1 là mở. [T5 và tài liệu tham khảo số 10](../../docs/QuantizeMath_Research.md) cập nhật kết luận. Theo Dicker §8.2, công thức (20) dẫn Baranchik, ước lượng chưa lấy phần dương trội OLS về rủi ro dự báo **lấy trung bình cả thiết kế** khi $p\ge3$, $n-p\ge2$ và

$$
0<a<\frac{2(p-2)}{n-p+2}.
$$

Hệ số $a=(p-2)/(n-p+3)$ nằm trong khoảng này. Để xét phần dương, đặt $z=G^{1/2}\hat\beta$, $\mu=G^{1/2}\beta$. Khi giữ $Z$ cố định, $z\sim N(\mu,D I)$ độc lập với RSS. Chuyển sang cơ sở riêng của $G^{-1/2}SG^{-1/2}$, có trị riêng $\lambda_i>0$. Giữ cố định các $|z_i|$ và RSS thì $s=1-a\,\mathrm{RSS}/\|z\|^2$ cố định. Tỉ lệ xác suất hai dấu cho $\mathbb E[z_i\mid |z|,\mathrm{RSS},Z]=|z_i|\tanh(|z_i|\mu_i/D)$. Nếu $s<0$, hiệu rủi ro điều kiện giữa $sz$ và 0 là

$$
\sum_i\lambda_i\left(s^2 z_i^2-2s\mu_i\mathbb E[z_i\mid |z|,\mathrm{RSS},Z]\right)>0.
$$

Vì thế cắt tại 0 chỉ có lợi. Cộng kỳ vọng từng bước không đòi các hồi quy độc lập. Có ít nhất một bước $p\ge3$ đúng khi **$d\ge4$**. Với $d\le3$, hai quy tắc trùng nhau. Trội từng điểm vẫn tương thích với cùng giá trị minimax trên lớp cố định pivot. T5 không đảm bảo trội trên từng mẫu, với ridge, clipping, thứ tự học từ mẫu, hay perplexity. Repo đối chiếu qua Dicker và chưa xác minh trực tiếp toàn văn Baranchik 1973.

## Bằng chứng

| Nguồn | Kết quả | Diễn giải |
|---|---|---|
| [S8](../../experiments/results/synthetic_checks_output.txt) và [mã mô phỏng](../../experiments/synthetic_checks.py) | Stein thắng 20/20 cấu hình. Khi $n=36$, đẳng hướng từ 65.577 xuống 37.026, AR(0.9) từ 13.228 xuống 12.218 | Đúng chiều trong mô hình lý thuyết |
| [E4 trên Granite](../../experiments/results/stein_real.json) | Stein gần 0 thắng GPTQ gần 0 ở 24/24 ô, thắng CV ở 0/24. Stein+CV thắng CV ở 23/24 | Đều là `act_val` trung bình ba lần rút, với `undamped` thực tế dùng rel $10^{-6}$. Ngoại lệ là `L4_q_n1280` |
| [E4, L20 expert 8, down, $n=640$](../../experiments/results/summary.md) | Gần 0 từ 0.14793 xuống 0.10723. CV từ 0.02594 xuống 0.02409 khi thêm Stein. RTN đạt 0.02281 | Thắng OLS gần đúng vẫn có thể thua RTN |
| [Qwen2.5-7B, 3 bit, nhóm 128](../../experiments/results/kaggle/qwen7b_results.jsonl) | WikiText-2, 16 chuỗi, CV 8.314 và Stein+CV 8.189. Với 128 chuỗi, CV 8.052 và Stein+CV 8.071 | Đảo chiều theo ngân sách calibration, chỉ seed 0 |

Số đo mô hình thật không xác nhận tính tối ưu của hệ số Baranchik trên ridge. [Đối chứng damping cố định](../10-cv-damping/README.md) cần có trong mọi so sánh thực hành.

## Thực thi

Đối chiếu [CPU](../../qcalib/torch_ops.py), [GPU](../../experiments/kaggle/qcal_e2e_gpu.py), [thiết kế E4](../../experiments/stein_real.py) và [S20](../../docs/Research_Execution_Specification.md). Với $p=n+3$, mẫu số hệ số bằng 0. Với $p=n+4$, nó âm và có thể làm hệ số CPU lớn hơn 1. GPU cũ bỏ qua khi mẫu số không dương nhưng vẫn có thể co khi $p\ge n$. Không sửa ngầm kết quả cũ.

Mã giả cho **phiên bản mới đề xuất**, tách khỏi hai baseline lịch sử. Khi $n<d$ cần một metric khả nghịch để dựng hồi tiếp trước khi chọn hệ số. Đặt $s=1$ chỉ có nghĩa là giữ nguyên hồi tiếp đang có.

```text
H = X.T @ X / n
U = cholesky_upper(inverse(A))
C = U / diagonal(U)[:, None]
for t in increasing_order:
    p = d - t - 1                      # chỉ số từ 0
    s = 1
    mark_theory = (A == H exactly and n >= p + 2 and Gaussian_design)
    if 3 <= p < n and H[t,t] > 0:
        Dhat = C[t] @ H @ C[t].T
        R2 = clip(1 - Dhat / H[t,t], 0, 1)
        s = 0 if R2 == 0 else max(0, 1 - (p-2)/(n-p+3) * (1-R2)/R2)
    U[t, t+1:] *= s
    save(p, n, s, mark_theory)
quantize_with_feedback(W, U)
```

Giữ nguyên đường chéo $U$ kể cả khi $s=0$. Kiểm riêng cột có $H_{tt}=0$, giá trị không hữu hạn và miền $n=p+1$ ngoài T5. Hệ số tính từ các pivot OLS có chi phí thấp. Với ridge, tính lại $c_t^\top Hc_t$ cho mọi hàng trong mã hiện có dùng phép nhân ma trận dày.

Kiểm số thắng E4 từ gốc repo, không tải mô hình.

```bash
python - <<'PY'
import json
rows = json.load(open("experiments/results/stein_real.json"))
for a, b, expected in [("stein_undamped", "undamped", 24),
                       ("stein_undamped", "cv", 0), ("stein_cv", "cv", 23)]:
    wins = sum(r[a]["act_val"] < r[b]["act_val"] for r in rows.values())
    assert (wins, len(rows)) == (expected, 24)
    print(a, b, wins, len(rows))
PY
```

## Điều kiện quyết định

**Thứ tự nghiên cứu.** Trước tiên làm S20 với $R^2=0.5$, $p=n+3,n+4$ và thêm các biên $p=2,3,n-1,n$. Dự đoán CPU/GPU cũ lệch ở hai ca S20, bản mới cùng trả 1 khi $p\ge n$. Lưu cả hệ số, mã, sai số và cờ ngoài định lý. Sau khi kiểm xong mới xem xét `stein_fixed` trên một tập mới. Cố định rel 1.0, cùng calibration, lưới, precision và seed với `fixed1`. Đo riêng hiệu NLL theo chuỗi, chi phí thời gian và kết quả theo từng mô hình. Dự đoán lợi ích lớn hơn khi calibration ít. Tra [hàng đợi và điều kiện mở lại](../../docs/HANDOFF.md) trước mọi job.

- **PASS** cho S20 khi hai bản mới khớp, mọi hệ số hữu hạn trong $[0,1]$, giữ đường chéo và đáp ứng quy ước $p\ge n$. Chỉ nâng kết luận triển khai khi NLL giảm so với `fixed1` trên dữ liệu mới với độ bất định được báo.
- **PARTIAL** nếu chỉ cải thiện sai số lớp hoặc lợi ích đổi dấu theo ngân sách.
- **NOT YET** nếu chưa kiểm S20, thiếu cặp cùng precision hoặc độ bất định còn lớn. Lỗi mã phải sửa trước khi đánh giá khoa học.
- **FAIL** chỉ cho biến thể có tác hại lớn, lặp lại sau rà mã, dữ liệu, baseline và một thiết lập khác theo [quy tắc](../../docs/RULES.md).

## Bàn giao

**Lời nhắc cho phiên mới**

> Mở GitHub `lhaochen118-ship-it/QuantizeMath` nhánh `research/minimax-rotation-feedback`. Đọc `docs/RULES.md`, `ideas/09-stein-gptq/README.md`, T5 trong `docs/QuantizeMath_Research.md` và S20 trong `docs/Research_Execution_Specification.md`. Soạn hệ quả Baranchik cho phụ lục bài báo số 1, nêu phản ví dụ khi d ≤ 3 và phân biệt OLS với ridge. Kiểm S20 trước khi cân nhắc Stein + fixed1, giữ nguyên baseline cũ. Dùng lại S8, E4 và E6 đã có. Ghi dự đoán cùng tiêu chí trước thí nghiệm mới.
