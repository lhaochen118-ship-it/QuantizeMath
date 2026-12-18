# 10 · Chọn damping bằng kiểm định chéo

**Vai trò trong bài báo số 1** — Dùng CV làm đối chứng cho GPTQ và giữ kết quả âm khi so với damping lớn cố định. **PARTIAL** khi so với mặc định 1%. **NOT YET** cho tuyên bố rằng chọn riêng theo từng ma trận tốt hơn một hằng số mạnh. [Bản khảo sát của repo](../../docs/RESEARCH.md) ghi nhận Chen–Yeh về hồi quy ridge và chọn damping từ calibration. Bản triển khai ở đây dùng K-fold.

## Trực giác

Mỗi bước GPTQ dự đoán một cột activation từ các cột chưa lượng tử hóa. Ridge phạt hệ số lớn, có thể tránh học nhiễu khi expert nhận ít token. Chọn damping bằng lỗi trên đúng những hàng dùng để khớp sẽ ưu ái hồi tiếp quá mạnh. CV tách riêng một phần calibration để đo lỗi dự báo, sau đó khớp lại trên toàn bộ calibration.

Có hai khả năng cùng giải thích việc CV thắng 1%. Có thể mỗi ma trận cần một mức riêng. Cũng có thể phần lớn ma trận đều cần mức lớn hơn 1% nhiều lần. Thử nghiệm `fixed1` trực tiếp phân biệt hai khả năng. Lỗi tái tạo một lớp và perplexity toàn mô hình vẫn là hai đại lượng khác nhau.

## Công thức

Với $X\in\mathbb R^{n\times d}$, đặt $H=X^\top X/n$. Mức tương đối $r$ sinh ra $\delta=r\,\mathrm{tr}(H)/d$ và $A=H+\delta I$. Trong repo `fixed1` là $r=1$, còn mặc định 1% là $r=0.01$. Ở bước $t$ gọi $F$ là các cột tự do, $Z=X_{:F}$, $y=X_{:t}$. Cực tiểu $\|y-Zb\|^2/n+\delta\|b\|^2$ cho

$$
b_\delta=(H_{FF}+\delta I)^{-1}H_{Ft}.
$$

Trong mô hình Gaussian với $y=Z\beta+\eta$, $\eta\sim N(0,D I)$ độc lập với $Z$, đặt $S=\Sigma_{FF}$ và $R=(H_{FF}+\delta I)^{-1}$. Khi **$\delta$ tuyệt đối cố định**, $b_\delta-\beta=-\delta R\beta+R Z^\top\eta/n$. Lấy kỳ vọng điều kiện trên $Z$ triệt tiêu tích chéo, cho rủi ro dự đoán tại bước này

$$
D+\delta^2\beta^\top R S R\beta
+\frac Dn\mathrm{tr}(S R H_{FF}R).
$$

Số hạng giữa là giá của độ chệch, số cuối do phương sai. Damping tương đối phụ thuộc cả $H_{tt}$, CV còn phụ thuộc nhãn hồi quy. Vì vậy không thay trực tiếp $\delta$ chọn từ dữ liệu vào kỳ vọng này để chứng minh CV thắng.

### Điểm CV và hệ số sau khi khớp lại

Chia calibration thành $K$ phần. Với mỗi phần $k$, dựng $H_{-k}$ và $H_k$ bằng cách chia tổng Gram cho **đúng số hàng** dùng để khớp và đánh giá tương ứng. Dựng $U^\top U=(H_{-k}+r\,\mathrm{tr}(H_{-k})I/d)^{-1}$, $C_{-k}(r)=\mathrm{diag}(U_{tt})^{-1}U$. [Đồng nhất thức sai số](../02-gptq-calibration/README.md) cho điểm dự báo bỏ thừa số bước lưới chung

$$
L_{\rm CV}(r)=\frac1K\sum_{k=1}^{K}
\mathrm{tr}\big(C_{-k}(r)H_k C_{-k}(r)^\top\big),
\qquad
r_{\rm refit}=\frac{K-1}{K}\arg\min_{r\in\mathcal G} L_{\rm CV}(r).
$$

Đây là trung bình **theo fold**, nên các nhóm ít token vẫn có thể ảnh hưởng nhiều. Với $d$ cố định và $n\gg d$, khai triển [Định lý 4(d)](../../docs/RESEARCH.md) tại $\delta=\theta/n$ cho phần phụ thuộc $\theta$ tỉ lệ $(B\theta^2-2A_0\theta)/n^2$, trong đó $A_0=\sum_t D_t\mathrm{tr}(S_t^{-1})$ và $B=\sum_t\beta_t^\top S_t^{-1}\beta_t$. Khi $B>0$, cực tiểu cho $\theta=A_0/B$. Đổi từ $n(K-1)/K$ sang $n$ hàng gợi ý nhân $(K-1)/K$. Đây là quy tắc gần đúng, đặc biệt khi số token mỗi expert lệch nhau. Bản chứng minh cũ vẫn ghi phần dư đều là việc mở.

Với [GPU](../../experiments/kaggle/qcal_e2e_gpu.py), $K=4$ và $\mathcal G=\{0.001,0.01,0.03,0.1,0.3,1\}$, nên trần sau nhân là **0.75**. Giá trị 1.0 do thiếu fold hợp lệ hoặc tổng số hàng dưới 24 là phương án dự phòng. Không gộp nó vào số lần CV chọn trần.

## Bằng chứng

| Thử nghiệm | Số liệu đã lưu | Kết luận |
|---|---|---|
| [Granite, 3 bit, WikiText-2](../../experiments/results/e2e.jsonl) | 8 chuỗi, PPL của 1%, CV theo token, CV theo chuỗi lần lượt là 848.674, 208.879, 105.085. Với 64 chuỗi là 61.632, 71.577, 67.717 | CV theo chuỗi tốt hơn chia token ở cả hai ngân sách. Cả hai thua 1% khi có 64 chuỗi |
| [Phân bố damping được chọn](../../experiments/results/cv_damping_analysis.txt) | OLMoE với 16 chuỗi, 97–98% trong 2080 ma trận mỗi lượt chạm trần. Qwen2.5-7B với 16 chuỗi, khoảng 29% trong 112 ma trận | Nhiều nghiệm bị giới hạn bởi lưới. Tỉ lệ chạm trần không cho biết mở rộng lưới sẽ cải thiện PPL |
| [S17 và kết quả ghép cặp](../../experiments/results/rotation/audit.txt) | Trong 41 lượt damping cố định có 11 cặp rel 1.0 so với CV. **Fixed1 thắng CV 8/11 trên WikiText-2, 6/11 trên C4** | Bằng chứng âm trực tiếp đối với lợi thế chọn thích nghi. Một cấu hình dùng chung mô hình và dữ liệu ở hai tập đo |
| [Bảng E6](../../experiments/results/summary.md) và [phân tích mục 5.6](../../docs/HANDOFF.md) | Nếu chọn hằng số tốt nhất sau khi xem test, fixed thắng CV 10/11 và 8/11. Trước Stein+CV, fixed tốt nhất thắng 3/11 và 2/11 | Mốc hậu nghiệm để chẩn đoán. Không dùng mốc này làm thuật toán có thể triển khai |
| [Qwen fp16](../../experiments/results/kaggle/qwen7b_results.jsonl) và [chẩn đoán fp32](../../experiments/results/kaggle/qwen7b_fp32_results.jsonl) | 3 bit, nhóm 128, 128 chuỗi, 1% cho NaN ở fp16 và 8.163 trên WikiText-2 ở fp32 | Ghi nhận sự cố số học riêng. Không tính NaN là một trận thắng của CV |

Các cặp S17 gồm OLMoE và Qwen, ghép theo mô hình, số chuỗi, bit, kích thước nhóm và seed. Số thắng là mô tả các cặp có sẵn. Các seed và cấu hình trên cùng mô hình có thể phụ thuộc nhau. [Kết quả V5](../../docs/BOUNDED_RESULTS.md) và [thử nghiệm angular](../../experiments/results/angular/summary.md) dùng các đối chứng riêng, không cộng vào 11 cặp này.

## Thực thi

Mã tham chiếu gồm [CPU `cv_choose`](../../qcalib/torch_ops.py), [Granite `cv_seq`](../../experiments/e2e_moe_ppl.py), [GPU `cv_rel`](../../experiments/kaggle/qcal_e2e_gpu.py) và [phân tích trần](../../experiments/analyze_cv_damping.py). CPU có thể chia ngẫu nhiên theo hàng khi không truyền `groups`. Lưới của [E2b](../../experiments/layerwise_validation.py) dày hơn ở vùng damping nhỏ. Mã giả dưới đây theo cấu hình GPU.

```text
assign each calibration sequence to one of four folds
for each matrix or expert:
    accumulate G[k] = X[k].T @ X[k] and n[k] after routing
    G = sum(G[k])
    n = sum(n[k])
    if n < 24 or any n[k] == 0 or n[k] == n:
        rel = 1.0
        record_fallback()
    else:
        loss = zeros(len(grid))
        for k in folds:
            Hfit = (G - G[k]) / (n - n[k])
            Hval = G[k] / n[k]
            for i, r in enumerate(grid):
                A = Hfit + r * trace(Hfit) / d * I
                U = cholesky_upper(inverse(A))
                C = U / diagonal(U)[:, None]
                loss[i] += trace(C @ Hval @ C.T) / 4
        rel = 0.75 * grid[first_argmin(loss)]
    if n > 0:
        H = G / n
        fit_GPTQ_with_metric(H + rel * trace(H) / d * I)
    else:
        flag_empty_expert_for_pipeline_handling()
```

Chỉ dùng tập test sau khi mọi lựa chọn đã khóa. Kiểm từ dữ liệu [JSONL](../../experiments/results/kaggle/) bằng [script S17](../../experiments/rotation_audit.py) ở gốc repo, không tải checkpoint.

```bash
python experiments/summarize_results.py | diff -u experiments/results/summary.md -
PYTHONPATH=. python experiments/rotation_audit.py --repo | grep '^fixed '
```

## Điều kiện quyết định

**Đề xuất thử tiếp nếu mở lại nhánh phương pháp.** Đọc [đặc tả triển khai](../../docs/Research_Execution_Specification.md) và tra [hàng đợi](../../docs/HANDOFF.md) trước. Chốt lưới mở rộng thêm $r=3,10$, giữ nguyên phép nhân 0.75, fold theo chuỗi và cách xử lý expert trống. Để CV có thể chọn đúng `fixed1`, thêm $4/3$ vào lưới trước nhân và ghi đây là biến thể mới. Dùng một tập mới để kiểm vì kết quả cũ đã được xem. Khóa `fixed1` làm đối chứng chính, CV cũ làm đối chứng phụ. Giữ cùng dữ liệu, lượng tử hóa, seed và precision. Chỉ chấm phương pháp thiếu trên cấu hình đã có kết quả hợp lệ.

Dự đoán trước là số ma trận chạm trần giảm rõ trên OLMoE ít chuỗi nhưng mức cải thiện NLL trước `fixed1` nhỏ hơn trước 1%. Ghi từng đường CV, rel trước và sau nhân, tỉ lệ fallback, thời gian, NLL theo chuỗi và PPL. Phân tích hiệu NLL ghép cặp trên từng miền, với khoảng tin cậy lấy mẫu lại theo chuỗi. Không đổi chỉ số chính khi thấy test.

- **PASS** cho lợi thế thích nghi nếu CV mở rộng giảm NLL trước `fixed1` trên cả hai miền mới, khoảng tin cậy của hiệu nằm dưới 0 và đã báo chi phí.
- **PARTIAL** nếu chỉ thắng mặc định 1%, chỉ thắng một miền hoặc chỉ cải thiện lỗi lớp.
- **NOT YET** nếu chưa tách được tác động của trần lưới, thiếu cặp hoặc độ bất định lớn.
- **FAIL** chỉ khi thua mạnh qua nhiều thiết lập sau khi kiểm chuẩn hóa Gram, fold, precision, baseline và ít nhất một biến thể theo [quy tắc](../../docs/RULES.md).

## Bàn giao

[Stein+CV](../09-stein-gptq/README.md) thay cả hệ số bù. Muốn đo tác dụng riêng của CV, giữ phép co giống nhau ở hai phía hoặc tắt cả hai.

**Lời nhắc cho phiên mới**

> Mở GitHub `lhaochen118-ship-it/QuantizeMath`, nhánh `research/minimax-rotation-feedback`. Đọc `docs/RULES.md`, `ideas/10-cv-damping/README.md` và mục 5.5–5.6 của `docs/HANDOFF.md`. Tái lập S17 từ JSONL cũ, đối chiếu tỉ lệ chạm trần và tách NaN fp16 khỏi phân tích. Soạn phần đối chứng và kết quả âm của bài báo số 1, ghi công Chen–Yeh. Nếu đủ điều kiện mở lại, khóa trước so sánh CV mở rộng với fixed1 và chỉ chấm phương pháp hoặc cấu hình còn thiếu.
