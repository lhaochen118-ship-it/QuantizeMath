# Cái giá của calibration: lý thuyết chính xác (minimax, xác suất tự do, Stein) cho lượng tử hoá bậc hai kiểu GPTQ

**Tài liệu nghiên cứu: Mathematical Foundations for Quantization AI.** Repository `lhaochen118-ship-it/QuantizeMath`, nhánh `claude/gptq-calibration-minimax-free-probability`. Cập nhật 2026‑12‑14.

> **Quy ước trung thực khoa học (dùng xuyên suốt).**
> - **[Đã chứng minh]**: có chứng minh đầy đủ trong tài liệu này.
> - **[Đã chứng minh, phác thảo]**: chứng minh đúng hướng và có kiểm soát các bước chính, nhưng một bước kỹ thuật (thường là kiểm soát phần dư hay khả tích đều) mới được nêu, chưa viết đến mức xuất bản.
> - **[Đã biết]**: kết quả có sẵn, có trích dẫn, không chứng minh lại (hoặc chỉ nhắc lại cho đủ).
> - **[Mới]**: theo các lượt tìm kiếm prior art ở Part VI, tôi không tìm thấy phát biểu này ở đâu. Điều đó không bảo đảm tuyệt đối tính mới.
> - **[Conjecture]**: chưa chứng minh. Chỉ có bằng chứng số.
> - **[Đã kiểm số Sx]** / **[Thực nghiệm Ex]**: kiểm bằng mô phỏng (Sx) hoặc trên lớp thật của mô hình mở (Ex). Code nằm trong `qcalib/` và `experiments/`, kết quả trong `experiments/results/`.

---

## Tóm tắt điều hành (TL;DR)

**Vấn đề.** GPTQ (và các biến thể OBS/LDLQ/Babai) bù sai số làm tròn bằng ma trận bậc hai $\hat H=X^\top X/n$ *ước lượng* từ $n$ token calibration. Như vậy bản chất bài toán là **ước lượng thống kê**: thứ mà ta tối ưu là sai số trên tập calibration, còn thứ ta cần là sai số trên dữ liệu mới. Khoảng cách giữa hai đại lượng này lớn đúng ở những chỗ mà thực tế đang dùng: chuyên gia (expert) hiếm trong MoE, `down_proj` rộng, calibration ít. Một báo cáo công nghiệp năm 2026 đo được sai số held‑out gấp 2.6 lần sai số in‑sample khi $n/d\approx0.1$–$0.4$ [AVELIN]. Năm 2026 đã có ba preprint bắt đầu khai thác hướng này: một đồng nhất thức phân rã sai số thành tổng sai số dự báo của các hồi quy ridge, kèm quy tắc chọn damping bằng cross‑validation [ChenYeh]; các cận tổng quát hoá dạng bất đẳng thức [GeorgeSaab]; và cực tiểu đồng thời theo phép quay và feedback [Keung]. Tuy nhiên vẫn **chưa có lý thuyết *chính xác***: chưa ai biết sai số held‑out bằng bao nhiêu, giới hạn cơ bản là gì, damping tối ưu biến thiên ra sao theo $n$, và liệu GPTQ có thể bị trội một cách đồng đều hay không.

**Đóng góp (tất cả đều đã được kiểm số; xem Part VII):**

1. **Định luật hữu hạn mẫu chính xác (Định lý 1) [Mới; Đã chứng minh; S2].** Với đầu vào Gaussian, sai số tổng thể kỳ vọng của GPTQ không damping là
$$\mathbb E\,\mathcal E_{\rm test}=\tfrac{\Delta^2}{12}\sum_{t=1}^dD_t\,\frac{n-1}{n-1-p_t},\qquad \mathbb E\,\mathcal E_{\rm in}=\tfrac{\Delta^2}{12}\sum_{t=1}^dD_t\,\frac{n-p_t}{n},$$
trong đó $D_t$ là phương sai có điều kiện tổng thể của toạ độ $t$ khi biết các toạ độ chưa lượng tử hoá, và $p_t=d-t$. Đẳng thức đúng chính xác, không phải tiệm cận. Hệ quả: với đầu vào đẳng hướng, GPTQ **luôn thua** round‑to‑nearest (RTN) ngoài mẫu, với tỉ số $\to\frac1c\ln\frac1{1-c}$, $c=d/n$.
2. **Tính minimax chính xác (Định lý 2) [Mới; Đã chứng minh; S7].** Trên lớp mọi hiệp phương sai có cùng các pivot $(D_t)$, GPTQ không damping là quy tắc **minimax** và **equalizer** trong *mọi* quy tắc bù tuyến tính học từ calibration. Rủi ro minimax đúng bằng $\frac{\Delta^2}{12}\sum_tD_t\frac{n-1}{n-1-p_t}$. Rủi ro minimax bằng $+\infty$ khi $n\le d$, và mọi damping cố định đều có rủi ro xấu nhất bằng $+\infty$. Damping vì vậy không phải là "sửa lỗi số học" mà là **một cược Bayes** vào cấu trúc của dữ liệu.
3. **Định luật phổ dưới phép quay ngẫu nhiên (Định lý 3) [Mới trong ứng dụng này; Đã chứng minh; S3].** Sau phép quay Haar (mô hình lý tưởng hoá của incoherence processing), profile pivot hội tụ về
$$D(\alpha)=\frac{\alpha}{g(s_\alpha)}=\frac1{S_\mu(-\alpha)},\qquad g(s)=\int\frac{d\mu(x)}{x+s},\quad s_\alpha g(s_\alpha)=1-\alpha,$$
với $S_\mu$ là S‑transform của Voiculescu. Hệ quả là một **trần lạc quan phổ quát (Hệ quả 3.2)**: với mọi phổ, tỉ số $\mathcal E_{\rm test}/\mathcal E_{\rm in}\le\frac{\ln(1/(1-c))}{c(1-c/2)}$, bằng 1.85 tại $c=\tfrac12$. Với phổ thật của ba lớp Granite, công thức đóng cho 1.63–1.67, tức gần trần bất kể phổ.
4. **Định luật damping (Định lý 4) [Mới; Đã chứng minh (a)–(c), phác thảo (d); S6, E3].**
   - Với mọi $\Sigma$ và $n\ge d+3$, đạo hàm của rủi ro theo $\delta$ tại $\delta=0^+$ là âm.
   - Với $\Sigma$ chéo, rủi ro giảm theo $\delta$ với *mọi* mẫu, nên tối ưu là RTN.
   - Khi $n\to\infty$, $\delta^\star=\theta^\star/n+o(1/n)$ với $\theta^\star$ tường minh. Giá trị của damping chỉ là $\Theta(n^{-2})$, trong khi cái giá của calibration là $\Theta(n^{-1})$.
   
   Định luật $1/n$ **mâu thuẫn** với khuyến nghị dạng $(d/n)^{1/3}$ của [GeorgeSaab] (vốn suy ra từ việc tối ưu một cận trên).
5. **Stein‑GPTQ (Mệnh đề 5 và Conjecture 1) [Mới; trội có điều kiện đã chứng minh; S8, E4].** Nhân hướng bù của mỗi bước với hệ số co kiểu Baranchik $s_t=(1-c_t\frac{1-R_t^2}{R_t^2})_+$, với $c_t=\frac{p_t-2}{n-p_t+3}$. Cách này không có siêu tham số và chỉ tốn thêm $O(d)$ phép tính. Nó trội GPTQ trong cả 20/20 cấu hình mô phỏng (giảm tới 44% sai số held‑out). Trội *có điều kiện theo thiết kế calibration* đã được chứng minh; trội vô điều kiện là Conjecture 1.
6. **MoE (Hệ quả 6) [Mới; Đã chứng minh].** Ta suy ra ba điều. Ngưỡng đói dữ liệu $n_e\le d$ là nơi mọi quy tắc không có prior đều có rủi ro xấu nhất vô hạn. Ở bậc một, phân bổ calibration tự nhiên và phân bổ cân bằng cho *cùng* sai số thừa. Phân bổ tối ưu tuân theo luật căn bậc hai $n_e\propto\sqrt{\pi_eK_e}$. Từ đó, lợi ích của expert‑balanced sampling [MoEQuant, EAQuant] đến từ chế độ đói, không đến từ bậc một.

**Điều đã có từ trước và không được nhận là của tôi:** đồng nhất thức "sai số = tổng sai số dự báo của các hồi quy ridge" cùng quy tắc chọn damping bằng CV là của [ChenYeh] (Định lý 1 của họ), với các thành phần đã xuất hiện ở [GeorgeSaab, QuIP, Babai]. Tôi dùng đồng nhất thức này như Bổ đề 1. Cực tiểu $d\det(H)^{1/d}$ theo cặp (phép quay, feedback) là của [Keung].

**Kiểm trên mô hình thật (Granite‑3.0‑1B‑A400M MoE, Part VII.2).**
- Bổ đề 1 dự báo đúng sai số GPTQ tất định trong khoảng ±3% ở 4 bit.
- Trần lạc quan của Hệ quả 3.2 khớp ở q_proj (1.83–1.94 so với 1.85 tại $n=2d$), nhưng **bị vượt ở down_proj của expert** (đuôi nặng, dịch phân phối).
- Damping tối ưu giảm theo $n^{-0.79}$ đến $n^{-0.87}$. Kết quả này bác bỏ quy tắc $(d/n)^{1/3}$, nhưng hằng số $\theta^\star$ lệch 2–4 lần.
- Stein‑GPTQ thắng GPTQ không damping ở 24/24 ô. Stein+CV tốt nhất ở 23/24 ô.
- Ở expert hiếm, GPTQ với damping mặc định 1% **tệ hơn RTN tới 2–3 lần**, còn damping chọn bằng dữ liệu đưa về ngang hoặc tốt hơn RTN.
- **End‑to‑end trên Qwen2.5‑7B (dense, 1 seed):** với 16 chuỗi, 3 bit, Stein+CV thu hẹp khoảng cách tới FP16 so với GPTQ‑1% thêm 36% (WikiText‑2) và 32% (C4); CV chọn damping 0.75 cho `down_proj` ($d=18944$). Với 128 chuỗi, GPTQ‑1% cho NaN ở fp16 (lỗi số tại `down_proj` lớp 3; tính bằng fp32 cho 8.163) trong khi CV/Stein+CV chạy bình thường. Xem E6.
- **Kết quả âm cho CV (41 test case):** một damping cố định rel = 1.0 thắng CV ở 8/11 cấu hình (WikiText‑2), 6/11 (C4) trên OLMoE (3 seed) và Qwen. Lợi ích chủ yếu đến từ damping lớn, không từ tính thích nghi của CV; Stein+CV vẫn thắng damping cố định tốt nhất ở 8/11 cấu hình (WikiText‑2). Xem E6 và `docs/HANDOFF.md` mục 5.6.
- **End‑to‑end trên OLMoE‑1B‑7B (Kaggle GPU, 3 seed calibration):** với 16 chuỗi calibration, Stein+CV thắng GPTQ‑1% ở 3/3 seed và thu hẹp khoảng cách tới FP16 thêm 28% (3 bit) và 22% (4 bit) trung bình; damping lớn còn giảm độ lệch chuẩn qua seed tới ~3.7 lần. GPTQ‑1% trung bình kém RTN nhẹ trên WikiText‑2, nhưng không ở mọi seed. Với 128 chuỗi, lợi ích còn ~5% ở 3 bit (cùng dấu 3/3 seed) và **không có** ở 4 bit per‑channel. Một kết quả âm trên CPU (Granite, 64 chuỗi, fold theo token) được báo cáo ở Part VII.2.

Đánh giá trung thực (Part VIII): đây là một bài lý thuyết chắc nhưng tính mới bị thu hẹp bởi ba preprint năm 2026. Không thể hứa "90% accept"; Part VIII.4 nêu những việc sẽ nâng xác suất.

---

# Part I — Research Landscape

## I.1 Bức tranh 2023–2026

| Dòng nghiên cứu | Ý tưởng toán học cốt lõi | Đại diện (venue đã đối chiếu nếu có ghi) |
|---|---|---|
| PTQ bậc hai theo lớp | Tối thiểu $\|(W-\hat W)X^\top\|_F^2$, OBS/Cholesky, error feedback | GPTQ (ICLR 2023), QuIP/LDLQ (NeurIPS 2023), GPTQ ≡ Babai (ICLR 2026; Birnick, ICLR 2026), GPTAQ (ICML 2025), Qronos (ICLR 2026) |
| Hessian/metric tốt hơn | Kronecker‑KL, metric hai phía, Jacobian về sau | YAQA (ICML 2026), KronQ (COLM 2026), GuidedQuant, [Keung] |
| Incoherence / phép quay | Hadamard ngẫu nhiên, phép quay học được | QuIP#, QuaRot, SpinQuant (ICLR 2025), ConQuR (NeurIPS 2026), MR‑GPTQ cho FP4 (ICLR 2026) |
| Định dạng micro‑scaling | FP4 (E2M1) với scale chung theo khối 16/32 | MXFP4/NVFP4; MR‑GPTQ [Egiazarian et al., ICLR 2026] |
| Vector/lattice/trellis | E8, TCQ, AQLM | QuIP#, QTIP |
| Lý thuyết thông tin | Rate‑distortion của nhân ma trận | Ordentlich–Polyanskiy; TurboQuant (ICLR 2026) |
| Cục bộ → toàn cục | Tuyến tính hoá loss | HIGGS (NAACL 2025) |
| KV cache | Key theo channel, value theo token | KIVI (ICML 2024), KVQuant (NeurIPS 2024) |
| MoE PTQ | Mất cân bằng calibration giữa các expert | MoEQuant (arXiv 2505.03804), EAQuant (arXiv 2506.13329) |
| **Thống kê của calibration (2026)** | Sai số held‑out ↔ hồi quy ridge, chọn damping | [ChenYeh] (Zenodo 11/2026), [GeorgeSaab] (arXiv 09/2026), [AVELIN] (10/2026) |

## I.2 Các vấn đề lý thuyết còn mở (khảo sát)

1. **Lan truyền sai số qua nhiều tầng.** Đã có các xử lý thực dụng như HIGGS, YAQA, GPTAQ và Qronos. Chưa có lý thuyết chính xác cho rounding tất định.
2. **Giới hạn của phép quay.** Nhánh trước của repo (`claude/sweet-curie-uy9l4o`) đã chứng minh cận Brascamp–Lieb sắc nét cho quantizer absmax. [Keung] cho cực tiểu theo cặp (phép quay, feedback).
3. **FP4/micro‑scaling.** Hiện chủ yếu là phân tích thực nghiệm và các mô hình phân phối đơn giản.
4. **Calibration như một bài toán ước lượng.** GPTQ học $d$ hồi quy từ $n$ mẫu, nên câu hỏi tự nhiên là sai số tổng quát hoá, giới hạn cơ bản, regularization tối ưu và phân bổ dữ liệu. Năm 2026 mới có những bước đầu: một đồng nhất thức và một quy tắc CV [ChenYeh], cùng các cận [GeorgeSaab]. **Chưa có kết quả chính xác, chưa có cận dưới, và chưa có câu trả lời cho câu hỏi "damping có thể làm tốt hơn đồng đều không".**
5. **MoE.** Đã có quan sát thực nghiệm rằng expert hiếm bị thiếu dữ liệu. Chưa có lý thuyết về ngưỡng và cách phân bổ.

## I.3 Khoảng trống chính được chọn

Trong mọi phương pháp PTQ bậc hai, ma trận $\hat H$ là **một ước lượng**. Cộng đồng xử lý nó bằng một hằng số damping 1% (GPTQ gốc), 5% (GPTQModel) hoặc 10% (Transformers) mà không có lý thuyết. Một lý thuyết chính xác phải trả lời được bốn câu hỏi:
- **(Q1)** Sai số ngoài mẫu bằng chính xác bao nhiêu, như một hàm của $(n,d,\Sigma)$?
- **(Q2)** Có giới hạn dưới nào mà *không* quy tắc học từ $n$ mẫu nào vượt qua được không?
- **(Q3)** Damping tối ưu là gì, và nó co giãn theo $n$ như thế nào?
- **(Q4)** Có quy tắc nào tốt hơn GPTQ một cách đồng đều không? Với MoE thì phải làm gì?

---

# Part II — Research Problem Selection

## II.1 Các ứng viên đã xét (xếp hạng sau khi kiểm tra prior art)

| # | Vấn đề | Bản chất toán học | Prior art 2026 | Tiềm năng |
|---|---|---|---|---|
| **P1** | **Lý thuyết thống kê chính xác của calibration trong PTQ bậc hai** | Hồi quy Gaussian ngẫu nhiên, inverse‑Wishart, lý thuyết quyết định (minimax, Stein), xác suất tự do | Đồng nhất thức và CV [ChenYeh]; cận [GeorgeSaab]. Chưa có kết quả chính xác hay cận dưới | **Cao**, được chọn |
| P2 | Giới hạn phép quay cho absmax | Brascamp–Lieb | Đã làm ở nhánh trước; [Keung] cho phần feedback | Trung bình (đã khai thác) |
| P3 | FP4/MX: ghép (phép quay, lưới phi đều) | Lý thuyết lượng tử hoá cao/thấp tốc độ | MR‑GPTQ (ICLR 2026) có phân tích | Trung bình |
| P4 | Lan truyền sai số theo độ sâu với rounding tất định | Toán tử ngẫu nhiên, martingale | Dày đặc (GPTAQ, Qronos, QEP) | Thấp–trung bình |
| P5 | KV cache: hình học softmax | Nhiễu loạn | SageAttention, ZipCache | Thấp |
| P6 | Precision scaling law từ mô hình giải được | Hồi quy luật luỹ thừa | Kumar et al. (ICLR 2025) thực nghiệm | Trung bình, rủi ro cao |

**Ghi chú trung thực về quá trình chọn.** Ban đầu tôi xây dựng P1 quanh đồng nhất thức "GPTQ = chuỗi hồi quy ridge" và quy tắc chọn damping bằng cross‑validation. Lượt kiểm tra prior art (Part VI) phát hiện cả hai đã có trong [ChenYeh] (preprint v9, 16/11/2026). Tôi giữ P1 vì các câu hỏi Q1–Q4 vẫn chưa được trả lời. Tôi dời đóng góp sang các **kết quả chính xác**: định luật hữu hạn mẫu, minimax, xác suất tự do, định luật damping, Stein và MoE. Đồng nhất thức được dùng như bổ đề đã biết.

## II.2 Vì sao P1 đáng làm
1. **Ý nghĩa thực tiễn.** GPTQ và các biến thể của nó là xương sống của PTQ trọng số. Với MoE (DeepSeek, Qwen‑MoE, Granite‑MoE) và các lớp rộng, $n/d$ thực tế nhỏ.
2. **Chiều sâu toán học.** Bài toán nối ba nhánh ít khi gặp nhau trong quantization: lý thuyết quyết định cổ điển (minimax, Stein–Baranchik), ma trận ngẫu nhiên (inverse‑Wishart, deterministic equivalents) và xác suất tự do (S‑transform, nén tự do).
3. **Kiểm sai được với chi phí nhỏ.** Mọi dự đoán đều ở mức một lớp, chỉ cần activation, chạy được trên CPU.
4. **Tổng quát.** Mọi quy tắc "làm tròn tuần tự với feedback tuyến tính" (GPTQ, OBS, LDLQ, Babai, Qronos, …) với mọi mô hình và mọi lớp tuyến tính đều nằm trong phạm vi.

---

# Part III — Novel Mathematical Framework

## III.1 Thiết lập và ký hiệu

- **Lớp tuyến tính.** $y=Wx$ với $W\in\mathbb R^{m\times d}$. Ta xét một hàng $w\in\mathbb R^d$; các hàng chia chung mọi đại lượng phụ thuộc dữ liệu.
- **Đầu vào.** $x\in\mathbb R^d$, $\Sigma=\mathbb E xx^\top\succ0$. Calibration $X\in\mathbb R^{n\times d}$ gồm $n$ hàng i.i.d. cùng phân phối với $x$ (giả thiết **(I)**), $\hat H=X^\top X/n$, và ma trận làm việc $A_\delta=\hat H+\delta I$.
- **Thứ tự.** Toạ độ được xử lý theo thứ tự $1,\dots,d$ (giả thiết **(O)**: thứ tự không phụ thuộc mẫu calibration). Tập tự do khi xử lý $t$ là $F_t=\{t+1,\dots,d\}$, với $p_t=|F_t|=d-t$.
- **Tham số hoá Cholesky cải biên.** Với $S\succ0$, đặt
$$\beta_t(S)=S_{F_tF_t}^{-1}S_{F_tt},\qquad D_t(S)=S_{tt}-S_{tF_t}\beta_t(S)=\frac1{[(S_{\{t\}\cup F_t})^{-1}]_{tt}}.$$
Khi $S=\Sigma$: $\beta_t$ là hệ số hồi quy tổng thể của $x_t$ theo $x_{F_t}$, và $D_t$ là phương sai phần dư. Viết gọn $D_t:=D_t(\Sigma)$ và $\beta_t:=\beta_t(\Sigma)$.
- **Quy tắc feedback tuyến tính.** Đây là một ánh xạ đo được $X\mapsto(b_t)_{t\le d}$ với $b_t\in\mathbb R^{p_t}$. Thuật toán: với $t=1..d$, làm tròn giá trị hiện thời $\tilde w_t$ thành $\hat w_t=Q(\tilde w_t)$, đặt $\varepsilon_t=\hat w_t-\tilde w_t$, rồi cập nhật $\tilde w_{F_t}\leftarrow\tilde w_{F_t}-\varepsilon_tb_t$. **GPTQ với damping $\delta$** chính là $b_t=\beta_t(A_\delta)$, tức hồi quy ridge với phạt $\delta$ của cột $t$ theo các cột tự do trên dữ liệu calibration. Undamped GPTQ ứng với $\delta=0$, tức OLS. RTN ứng với $b_t=0$.
- **Quantizer (Q).** Lưới $\Delta\mathbb Z$ (bỏ qua clipping) với dither trừ: $Q(v)=\Delta(\mathrm{round}(v/\Delta+u)-u)$, $u\sim\mathrm{Unif}[-\frac12,\frac12]$ độc lập.
- **Sai số.** Gọi $e=\hat w-w$. Sai số tổng thể là $\mathcal E_{\rm test}=\mathbb E_x(e^\top x)^2=e^\top\Sigma e$, và sai số in‑sample là $\mathcal E_{\rm in}=e^\top\hat He$.
- **Giả thiết Gaussian (G):** $x\sim\mathcal N(0,\Sigma)$. Chỉ dùng ở nơi có ghi rõ.

## III.2 Ý tưởng cốt lõi

> **GPTQ là $d$ bài toán hồi quy chia nhau một tập calibration. Lý thuyết quyết định cổ điển của hồi quy với thiết kế Gaussian ngẫu nhiên, gồm phân phối inverse‑Wishart, minimax, Stein và nén tự do, vì vậy chuyển sang được bài toán calibration, sau khi đi qua hai cầu nối: (i) đồng nhất thức sai số [ChenYeh], và (ii) việc likelihood Gaussian tách thành tích của $d$ likelihood hồi quy theo tham số hoá Cholesky cải biên (Bổ đề 2).**

Cầu nối (ii) là chìa khoá mới. Nó cho phép đưa các kết quả của *một* hồi quy (OLS là minimax, Baranchik) lên *toàn bộ* thuật toán. Lý do là các hồi quy tương tác với nhau chỉ qua ma trận trọng số của loss, và ma trận này lại độc lập với hồi quy đang xét dưới phân phối hậu nghiệm.

## III.3 Các bổ đề nền

**Bổ đề 0 (dither) [Đã biết, kỹ thuật Schuchman 1964].** Nếu $(b_t)$ là hàm của $X$, thì dưới (Q) các sai số $\varepsilon_1,\dots,\varepsilon_d$ là i.i.d. $\mathrm{Unif}[-\frac\Delta2,\frac\Delta2]$ và độc lập với $(w,X)$.
*Chứng minh.* Quy nạp theo $t$. Giá trị $\tilde w_t$ là hàm của $(w,X,\varepsilon_{<t})$. Với mọi giá trị cố định $v$, $\mathrm{round}(v/\Delta+u)-(v/\Delta+u)$ có phân phối đều trên $[-\frac12,\frac12]$ khi $u$ đều [Sch64]. Do đó $\varepsilon_t$ đều và độc lập với $(w,X,\varepsilon_{<t})$. ∎

**Bổ đề 1 (đồng nhất thức sai số) [Đã biết: Định lý 1 của ChenYeh; các thành phần ở GeorgeSaab, QuIP, Babai; chứng minh lại cho đầy đủ; Đã kiểm số S1].** Đặt $c_t=e_t-(0,b_t)$, tức có 1 ở vị trí $t$, $-b_t$ trên $F_t$ và 0 ở chỗ khác. Khi đó $e=\sum_t\varepsilon_tc_t$. Với mọi $B\succeq0$,
$$\mathbb E_\varepsilon\,e^\top Be=\frac{\Delta^2}{12}\sum_{t=1}^dc_t^\top Bc_t,\qquad c_t^\top\Sigma c_t=D_t+(b_t-\beta_t)^\top\Sigma_{F_tF_t}(b_t-\beta_t).$$
*Chứng minh.* Theo thuật toán, $\hat w_s=\tilde w_s+\varepsilon_s$ với $\tilde w_s=w_s-\sum_{t<s}\varepsilon_tb_t[s]$, nên $e_s=\sum_t\varepsilon_tc_t[s]$. Bổ đề 0 cho $\mathbb E\varepsilon_t\varepsilon_{t'}=\frac{\Delta^2}{12}\mathbf 1_{t=t'}$. Đẳng thức thứ hai: $c_t^\top\Sigma c_t=\mathbb E(x_t-b_t^\top x_{F_t})^2$; viết $x_t-b_t^\top x_{F_t}=r_t+(\beta_t-b_t)^\top x_{F_t}$ với $r_t$ không tương quan với $x_{F_t}$, $\mathbb Er_t^2=D_t$. ∎

*Hệ quả.* Sai số không phụ thuộc trọng số $w$. Với nhiều hàng có các bước $\Delta_r$, tổng là $\sum_r\frac{\Delta_r^2}{12}\sum_tc_t^\top Bc_t$. Lấy $B=\hat H$ cho in‑sample, $B=\Sigma$ cho test, $B=\hat H_{\rm val}$ cho held‑out.

**Bổ đề 2 (tách likelihood theo Cholesky cải biên) [Đã biết: Pourahmadi 1999; dạng dùng ở đây đã chứng minh].** Ánh xạ $\Sigma\mapsto(D_t,\beta_t)_{t\le d}$ là song ánh từ nón $\{\Sigma\succ0\}$ lên $\prod_t\big((0,\infty)\times\mathbb R^{p_t}\big)$. Dưới (G), mật độ của $X$ là
$$p(X\mid\Sigma)=\prod_{t=1}^d\prod_{i=1}^n\varphi_{D_t}\big(X_{it}-\beta_t^\top X_{iF_t}\big),$$
với $\varphi_v$ là mật độ $\mathcal N(0,v)$.
*Chứng minh.* Phân rã $p(x)=\prod_tp(x_t\mid x_{F_t})$ (quy tắc nhân theo thứ tự $d,d-1,\dots,1$). Với Gaussian, $x_t\mid x_{F_t}\sim\mathcal N(\beta_t^\top x_{F_t},D_t)$. Song ánh: cho trước $(D_t,\beta_t)$, ta dựng $\Sigma$ ngược từ $t=d$ về $1$ bằng $\Sigma_{F_tt}=\Sigma_{F_tF_t}\beta_t$ và $\Sigma_{tt}=D_t+\beta_t^\top\Sigma_{F_tF_t}\beta_t$; tính xác định dương được giữ vì Schur complement $D_t>0$. ∎

**Bổ đề 3 (inverse‑Wishart) [Đã biết].** Nếu $Z\in\mathbb R^{n\times p}$ có các hàng i.i.d. $\mathcal N(0,S)$ và $n\ge p+2$, thì $\mathbb E(Z^\top Z)^{-1}=S^{-1}/(n-p-1)$. Nếu $n\ge p+4$, thì $\mathbb E(Z^\top Z)^{-2}$ hữu hạn. Nếu $n\le p+1$, thì $\mathbb E\operatorname{tr}(S(Z^\top Z)^{-1})=+\infty$ (hiểu là $+\infty$ khi $Z^\top Z$ suy biến).

---

# Part IV — Theoretical Development

## IV.1 Định luật hữu hạn mẫu chính xác

### Định lý 1 [Mới; Đã chứng minh; Đã kiểm số S2: sai lệch Monte Carlo ≤ 0.02%]
Giả sử (G), (I), (O), (Q), quy tắc là GPTQ không damping, và $n\ge d+1$. Khi đó
$$\frac{12}{\Delta^2}\mathbb E\,\mathcal E_{\rm test}=\sum_{t=1}^dD_t\,\frac{n-1}{n-1-p_t},\qquad \frac{12}{\Delta^2}\mathbb E\,\mathcal E_{\rm in}=\sum_{t=1}^dD_t\,\frac{n-p_t}{n}.$$

*Chứng minh.* Cố định $t$, đặt $y=X_{\cdot t}\in\mathbb R^n$ và $Z=X_{\cdot F_t}\in\mathbb R^{n\times p}$ với $p=p_t$. Dưới (G), $y=Z\beta_t+\eta$ với $\eta\sim\mathcal N(0,D_tI_n)$ độc lập với $Z$, và các hàng của $Z$ là i.i.d. $\mathcal N(0,\Sigma_{F_tF_t})$. GPTQ không damping dùng $b_t=\hat\beta=(Z^\top Z)^{-1}Z^\top y$ (OLS); ma trận này khả nghịch hầu chắc chắn vì $n\ge p+1$. Ta có $\hat\beta-\beta_t=(Z^\top Z)^{-1}Z^\top\eta$, nên $\mathbb E[(\hat\beta-\beta_t)^\top\Sigma_{FF}(\hat\beta-\beta_t)\mid Z]=D_t\operatorname{tr}(\Sigma_{FF}(Z^\top Z)^{-1})$. Theo Bổ đề 3, kỳ vọng bằng $D_tp/(n-p-1)$; điều kiện $n\ge p+2$ đúng với mọi $t$ khi $p_t\le d-1$ và $n\ge d+1$. Bổ đề 1 với $B=\Sigma$ cho $D_t+D_tp/(n-p-1)=D_t\frac{n-1}{n-1-p}$. Với in‑sample: $c_t^\top\hat Hc_t=\frac1n\|y-Z\hat\beta\|^2=\frac1n\eta^\top(I-P_Z)\eta\sim\frac{D_t}{n}\chi^2_{n-p}$. Cuối cùng, Bổ đề 0 cho phép lấy kỳ vọng theo $\varepsilon$ trước (độc lập với $X$). ∎

*Điểm đáng chú ý.* (i) Đây là đẳng thức chính xác với mọi $(n,d,\Sigma)$, không có xấp xỉ. (ii) Các hồi quy dùng chung dữ liệu, nhưng điều đó không cản trở gì vì kỳ vọng tuyến tính.

**Hệ quả 1.1 (độ lạc quan in‑sample) [Đã chứng minh].** Tỉ số của từng bước là $\rho_t=\frac{n(n-1)}{(n-p_t)(n-1-p_t)}$. Do đó
$$1\le\frac{\mathbb E\,\mathcal E_{\rm test}}{\mathbb E\,\mathcal E_{\rm in}}\le\frac{n(n-1)}{(n-d+1)(n-d)} .$$

**Hệ quả 1.2 (GPTQ thua RTN khi đầu vào đẳng hướng) [Đã chứng minh].** Nếu $\Sigma$ chéo, thì $\beta_t=0$, $D_t=\Sigma_{tt}$, và
$$\mathbb E\,\mathcal E_{\rm test}^{\rm GPTQ}=\tfrac{\Delta^2}{12}\sum_t\Sigma_{tt}\tfrac{n-1}{n-1-p_t}>\tfrac{\Delta^2}{12}\operatorname{tr}\Sigma=\mathcal E^{\rm RTN}.$$
Với $\Sigma=\sigma^2I$ và $d/n\to c\in(0,1)$, tỉ số tiến tới $\frac1d\sum_{p<d}\frac{1}{1-p/n}\to\frac1c\int_0^c\frac{dx}{1-x}=\frac1c\ln\frac1{1-c}$. Tỉ số bằng 1.15 tại $c=0.25$, 1.39 tại $c=0.5$ và 2.56 tại $c=0.9$ [S2: tỉ số Monte Carlo 1.3761, lý thuyết 1.3763 với $d=20$, $n=40$].

**Hệ quả 1.3 (cỡ mẫu hoà vốn) [Đã chứng minh].** Đặt $T=\operatorname{tr}\Sigma$ (RTN), $O=\sum_tD_t$ (GPTQ oracle) và $G=T/O$. Vì $\frac{n-1}{n-1-p_t}\le\frac{n-1}{n-d}$, điều kiện $n>\frac{dT-O}{T-O}=\frac{dG-1}{G-1}$ đủ để GPTQ thắng RTN về kỳ vọng. Ví dụ: $G=2$ cần $n/d>2$; $G=1.25$ cần $n/d>5$.

**Hệ quả 1.4 (cái giá của calibration, bậc một) [Đã chứng minh].**
$$\mathbb E\,\mathcal E_{\rm test}-\mathcal E_{\rm oracle}=\tfrac{\Delta^2}{12}\sum_tD_t\tfrac{p_t}{n-1-p_t}=\tfrac{\Delta^2}{12}\,\frac{K}{n}\,(1+O(d/n)),\qquad K:=\sum_tD_tp_t .$$

## IV.2 Giới hạn cơ bản: minimax

### Định lý 2 (minimax chính xác) [Mới; Đã chứng minh; Đã kiểm số S7]
Cố định $D=(D_1,\dots,D_d)\in(0,\infty)^d$ và đặt $\mathcal P(D)=\{\mathcal N(0,\Sigma):D_t(\Sigma)=D_t\ \forall t\}$. Với một quy tắc feedback tuyến tính $\mathbf b$ (ánh xạ đo được bất kỳ $X\mapsto(b_t)$), đặt $\mathcal R(\mathbf b,\Sigma)=\frac{12}{\Delta^2}\mathbb E\,\mathcal E_{\rm test}=\sum_t\mathbb E\,c_t^\top\Sigma c_t$. Khi đó:

(a) $\displaystyle\inf_{\mathbf b}\sup_{\Sigma\in\mathcal P(D)}\mathcal R(\mathbf b,\Sigma)=\sum_{t=1}^dD_t\frac{n-1}{n-1-p_t}$ nếu $n\ge d+1$, và $=+\infty$ nếu $n\le d$ (với $d\ge2$).

(b) Với $n\ge d+1$, GPTQ không damping đạt infimum và là **equalizer**: rủi ro của nó *không phụ thuộc* $\Sigma\in\mathcal P(D)$.

(c) Với mọi $\delta>0$ cố định và $d\ge2$, GPTQ với damping $\delta$ có $\sup_{\Sigma\in\mathcal P(D)}\mathcal R=+\infty$.

*Chứng minh.* (b) suy ra từ Định lý 1, vì vế phải chỉ phụ thuộc $D$.

(a), cận dưới. Dùng prior $\pi_\tau$: các $\beta_t\sim\mathcal N(0,\tau^2I_{p_t})$ độc lập, còn $D$ cố định. Theo Bổ đề 2, mỗi $\pi_\tau$ là một phân phối trên $\mathcal P(D)$. Cũng theo Bổ đề 2, likelihood tách thành tích theo $t$, mỗi nhân tử chỉ chứa $\beta_t$. Vì prior là tích, posterior cũng là tích: $\beta_1,\dots,\beta_d$ độc lập có điều kiện theo $X$, và $\beta_t\mid X\sim\mathcal N(m_t,V_t)$ với $V_t=D_t(Z_t^\top Z_t+\frac{D_t}{\tau^2}I)^{-1}$, $Z_t=X_{\cdot F_t}$ (cặp liên hợp Gaussian). Theo Bổ đề 1, loss của bước $t$ là $(b_t-\beta_t)^\top\Sigma_{F_tF_t}(b_t-\beta_t)$. Ma trận $\Sigma_{F_tF_t}$ chỉ phụ thuộc $(D_s,\beta_s)_{s>t}$ (dựng ngược từ $d$), nên độc lập có điều kiện với $\beta_t$. Do đó với mọi $b_t$ là hàm của $X$:
$$\mathbb E\big[(b_t-\beta_t)^\top\Sigma_{F_tF_t}(b_t-\beta_t)\mid X\big]=(b_t-m_t)^\top\bar S_t(b_t-m_t)+\operatorname{tr}(\bar S_tV_t)\ \ge\ \operatorname{tr}(\bar S_tV_t),$$
với $\bar S_t=\mathbb E[\Sigma_{F_tF_t}\mid X]$. Vậy rủi ro Bayes là $r(\pi_\tau)\ge\sum_tD_t+\sum_t\mathbb E\operatorname{tr}(\Sigma_{F_tF_t}V_t)$ (tower property). Điều kiện theo $(\beta_s)_{s>t}$, các hàng của $Z_t$ là i.i.d. $\mathcal N(0,\Sigma_{F_tF_t})$ và độc lập với $\beta_t$. Khi $\tau\uparrow\infty$, $V_t\uparrow D_t(Z_t^\top Z_t)^{-1}$ (đơn điệu theo thứ tự Loewner, hội tụ đơn điệu). Do đó
$$\lim_{\tau\to\infty}\mathbb E\operatorname{tr}(\Sigma_{F_tF_t}V_t)=D_t\,\mathbb E\,\mathbb E\big[\operatorname{tr}(\Sigma_{F_tF_t}(Z_t^\top Z_t)^{-1})\,\big|\,\beta_{>t}\big]=D_t\frac{p_t}{n-p_t-1}$$
theo Bổ đề 3. Đại lượng bên trong không phụ thuộc $\Sigma_{F_tF_t}$, đây là điểm then chốt. Nếu $n\le d$, thì với $t=1$ ta có $p_1=d-1\ge n-1$ và giới hạn bằng $+\infty$ (Bổ đề 3). Kết luận nhờ $\inf_{\mathbf b}\sup_\Sigma\mathcal R\ge r(\pi_\tau)$ với mọi $\tau$. Cận trên trong (a) chính là (b).

(c) Lấy $t$ với $p_t\ge1$ và xét họ $\beta_t=s\,v$ với $\|v\|=1$, các tham số khác cố định. Khi đó $\Sigma_{F_tF_t}$ không đổi (Bổ đề 2). Ridge cho $\hat\beta-\beta_t=-\delta R\beta_t+RZ^\top\eta/n$ với $R=(Z^\top Z/n+\delta I)^{-1}$; hai số hạng trực giao theo kỳ vọng vì $\mathbb E\eta=0$. Vì vậy loss kỳ vọng $\ge s^2\delta^2\,\mathbb E[v^\top R\Sigma_{FF}Rv]\to\infty$ khi $s\to\infty$; phân phối của $R$ không phụ thuộc $s$. ∎

*Ý nghĩa.*
- Không quy tắc học từ calibration nào (damping, shrinkage, CV, …) có thể làm tốt hơn GPTQ *đồng đều* theo nghĩa minimax.
- Damping chỉ tốt hơn trên những $\Sigma$ có $\beta_t$ "nhỏ" so với nhiễu, nên nó là **một prior**.
- Khi $n\le d$ (MoE, `down_proj` rộng, calibration ít), *mọi* quy tắc không có prior đều có rủi ro xấu nhất vô hạn. Ở chế độ đó damping không còn là tuỳ chọn.
- *Tại sao không phải là viết lại kết quả cũ.* Với *một* hồi quy, OLS minimax dưới thiết kế Gaussian ngẫu nhiên là kết quả đã biết (xem [Mourtada22] cho dạng chính xác $\sigma^2p/(n-p-1)$). Ở đây có $d$ hồi quy *dùng chung* dữ liệu, và loss của hồi quy $t$ được đo bằng ma trận $\Sigma_{F_tF_t}$ phụ thuộc các tham số của những hồi quy khác. Bổ đề 2 và tính độc lập của posterior mới khiến cận dưới cộng được, và mới cho ra giá trị *chính xác*.

**Kiểm số S7.** Với $d=12$, $n=40$, $D$ cố định, phóng $\beta_3$ lên ×1, ×10, ×100: GPTQ không damping cho 18.52, 18.49, 18.51 (minimax = 18.512), không đổi. Damping tương đối 1% cho 18.28, 18.14, 4457.7. Damping 10% cho 17.45, 25.98, 9541.2.

## IV.3 Định luật phổ dưới phép quay ngẫu nhiên (xác suất tự do)

**Mô hình.** $\Sigma=O\Lambda O^\top$, với $O\sim\mathrm{Haar}(O(d))$ độc lập với dữ liệu, và phân phối thực nghiệm của $\Lambda$ hội tụ yếu về $\mu$ có giá trong $[a,b]\subset(0,\infty)$, $\lambda_{\min}\ge a$, $\lambda_{\max}\le b$. Đây là mô hình lý tưởng hoá của incoherence processing (QuIP/QuaRot dùng Hadamard ngẫu nhiên, không phải Haar; xem IV.7).

### Định lý 3 [Mới trong ứng dụng; Đã chứng minh; Đã kiểm số S3]
Với $\alpha\in(0,1]$, gọi $s_\alpha>0$ là nghiệm duy nhất của $s\,g(s)=1-\alpha$, trong đó $g(s)=\int\frac{d\mu(x)}{x+s}$. Đặt $s_1=0$. Đặt
$$D(\alpha):=\frac{\alpha}{g(s_\alpha)}=\frac1{g(s_\alpha)}-s_\alpha\quad\Big(=\frac1{S_\mu(-\alpha)}\Big).$$
Khi $d\to\infty$:
(a) $\displaystyle\max_{t\le(1-\epsilon)d}\big|D_t-D\big(\tfrac{d-t+1}{d}\big)\big|\to0$ hầu chắc chắn với mọi $\epsilon>0$, và $\frac1d\sum_tD_t\to\int_0^1D(\alpha)\,d\alpha$.
(b) Nếu thêm (G) và $d/n\to c\in(0,1)$, thì
$$\frac{12}{d\Delta^2}\mathbb E\,\mathcal E_{\rm in}\to\int_0^1(1-c\alpha)D(\alpha)d\alpha,\qquad \frac{12}{d\Delta^2}\mathbb E\,\mathcal E_{\rm test}\to\int_0^1\frac{D(\alpha)}{1-c\alpha}d\alpha .$$
(c) $D$ giảm theo $\alpha$, với $D(0^+)=m_1(\mu)$ (trung bình cộng) và $D(1)=\big(\int x^{-1}d\mu\big)^{-1}$ (trung bình điều hoà). Ngoài ra $\int_0^1\ln D(\alpha)d\alpha=\int\ln x\,d\mu$ (trung bình nhân).

*Chứng minh.*
(a) Gọi $F'=\{t\}\cup F_t$ với $k=|F'|$. Khi đó $1/D_t=e_t^\top\Sigma_{F'}^{-1}e_t$.
- **Bất biến.** Với mọi $V\in O(k)$ cố định, mở rộng thành $\tilde V=\mathrm{diag}(I,V)$, bất biến Haar cho $\Sigma\overset d=\tilde V\Sigma\tilde V^\top$. Do đó $\Sigma_{F'}\overset d=V\Sigma_{F'}V^\top$, và $e_t^\top\Sigma_{F'}^{-1}e_t\overset d=u^\top\Sigma_{F'}^{-1}u$ với $u$ đều trên $S^{k-1}$, độc lập với $\Sigma_{F'}$.
- **Tập trung.** Hàm $u\mapsto u^\top Mu$ là Lipschitz với hằng số $2\|M\|\le2/a$ trên mặt cầu. Bất đẳng thức tập trung Lévy cho $\mathbb P(|u^\top Mu-\tau(M)|>\eta)\le2e^{-ck\eta^2a^2}$, với $\tau=\frac1k\operatorname{tr}$. Lấy union bound trên $t\le(1-\epsilon)d$ (khi đó $k\ge\epsilon d$) rồi Borel–Cantelli.
- **Nén tự do.** Phép chiếu toạ độ $P$ hạng $k=\alpha d$ và $O\Lambda O^\top$ tự do tiệm cận [Voiculescu]. Vì vậy phân phối phổ của $\Sigma_{F'}$ hội tụ về nén tự do $\mu_\alpha$, với $R_{\mu_\alpha}(z)=R_\mu(\alpha z)$ [Nica–Speicher]. Vì phổ nằm trong $[a,b]$, $\tau(\Sigma_{F'}^{-1})\to\int x^{-1}d\mu_\alpha=:m_\alpha$.
- **Giải.** Vì $G_{\mu_\alpha}(0)=-m_\alpha$ và $K_{\mu_\alpha}(w)=R_\mu(\alpha w)+1/w$, điều kiện $K_{\mu_\alpha}(-m_\alpha)=0$ cho $R_\mu(-\alpha m_\alpha)=1/m_\alpha$. Đặt $y:=K_\mu(-\alpha m_\alpha)=R_\mu(-\alpha m_\alpha)-\frac{1}{\alpha m_\alpha}=-\frac{1-\alpha}{\alpha m_\alpha}<0$. Theo định nghĩa của $K_\mu=G_\mu^{-1}$, ta có $G_\mu(y)=-\alpha m_\alpha$. Viết $s=-y$; khi đó $G_\mu(-s)=-g(s)$, nên $g(s)=\alpha m_\alpha$ và $s=\frac{1-\alpha}{\alpha m_\alpha}=\frac{1-\alpha}{g(s)}$, tức $s\,g(s)=1-\alpha$. Suy ra $D(\alpha)=1/m_\alpha=\alpha/g(s_\alpha)$. Nghiệm là duy nhất vì $s\mapsto sg(s)$ tăng ngặt từ 0 đến 1. Dạng tương đương $1/S_\mu(-\alpha)$ có từ đồng nhất thức $R(zS(z))=1/S(z)$.
- **Trung bình.** Các $t>(1-\epsilon)d$ đóng góp $\le\epsilon b$, nên cho $\epsilon\to0$.

(b) Theo Định lý 1, $\frac{12}{\Delta^2}\mathbb E\mathcal E_{\rm in}=\sum_tD_t\frac{n-p_t}{n}$. Kết luận nhờ (a) và tổng Riemann với $p_t/n\approx c\alpha$; phần $\mathbb E$ theo $O$ được xử lý bằng hội tụ bị chặn, vì $D_t\le b$. Phần test tương tự, với $\frac{n-1}{n-1-p_t}\to\frac1{1-c\alpha}$, bị chặn đều trên $\alpha\le1$ khi $c<1$.

(c) Từ $D=1/g(s)-s$: $\frac{dD}{ds}=\frac{\int(x+s)^{-2}d\mu}{g(s)^2}-1\ge0$ theo Cauchy–Schwarz. Hơn nữa $\frac{d}{ds}(sg(s))=\int\frac{x}{(x+s)^2}d\mu>0$, nên $s_\alpha$ giảm theo $\alpha$. Suy ra $D$ giảm theo $\alpha$. Các giới hạn tại $\alpha\to0$ ($s\to\infty$, $s\approx m_1/\alpha$) và $\alpha=1$ ($s=0$) tính trực tiếp. Đẳng thức với $\ln$: $\sum_t\ln D_t=\ln\det\Sigma$ (tích các pivot), rồi chia cho $d$ và dùng (a). ∎

*Ghi chú.* Liên hệ giữa đường chéo Cholesky của ma trận bất biến unitary và S‑transform đã xuất hiện trong [GorinSun] (với một quy ước chỉ số khác). Liên hệ giữa $\ln$ và S‑transform trong (c) là dạng của đẳng thức Haagerup–Larsen. Đóng góp ở đây là dạng "ridge‑df" sơ cấp $D(\alpha)=\alpha/g(s_\alpha)$, phép ghép với Định lý 1 để ra định luật tổng quát hoá, và các hệ quả dưới đây. Kiểm số S3 với $d=800$, phổ $i^{-1}$: profile mô phỏng khớp lý thuyết đến sai số $\le0.01$ ở mọi $\alpha$; tổng oracle 0.3872 so với 0.3868; với $c=\frac12$, in‑sample 0.3049 so với 0.3050 và test 0.5113 so với 0.5101.

**Hệ quả 3.1 (định luật lợi ích của GPTQ sau phép quay) [Đã chứng minh].** Đặt $\mathcal E_{\rm or}=\int_0^1D(\alpha)d\alpha$. Khi đó
$$\frac{\text{RTN}}{\text{GPTQ}_{\rm oracle}}=\frac{m_1(\mu)}{\int_0^1D(\alpha)d\alpha},\qquad \mathrm{GM}(\mu)\le\int_0^1D\le m_1(\mu).$$
Theo [Keung], cực tiểu theo *cặp* (phép quay, feedback) là $d\det(\Sigma)^{1/d}=d\,\mathrm{GM}$. Như vậy **cái giá của việc dùng phép quay ngẫu nhiên thay cho phép quay tối ưu** trong GPTQ là $\int_0^1D/\exp\int\ln x\,d\mu\ge1$, với dấu bằng khi và chỉ khi $\mu$ là một điểm. Trên ba lớp attention của Granite‑3.0‑1B‑A400M, giá này là 1.043–1.068, tức $\le0.05$ bit. Phổ $i^{-1}$ cho 1.042, MP(1/2) cho 1.019.

**Hệ quả 3.2 (trần lạc quan phổ quát) [Mới; Đã chứng minh].** Dưới các giả thiết của Định lý 3(b), với *mọi* $\mu$:
$$1-\tfrac c2\le\frac{\mathcal E_{\rm in}}{\mathcal E_{\rm or}}\le1,\qquad 1\le\frac{\mathcal E_{\rm test}}{\mathcal E_{\rm or}}\le\frac1c\ln\frac1{1-c},\qquad\frac{\mathcal E_{\rm test}}{\mathcal E_{\rm in}}\le\frac{\ln\frac1{1-c}}{c\,(1-c/2)} .$$
Các bất đẳng thức là chặt khi $\mu$ là một điểm.
*Chứng minh.* $D(\alpha)$ giảm (Định lý 3(c)). Hàm $1-c\alpha$ giảm còn $(1-c\alpha)^{-1}$ tăng. Áp dụng bất đẳng thức tích phân Chebyshev trên $[0,1]$: tích của hai hàm cùng chiều có tích phân $\ge$ tích các tích phân, và ngược chiều thì $\le$. ∎
*Bảng.* Tại $c=0.25$, $0.5$, $0.75$, trần $\mathcal E_{\rm test}/\mathcal E_{\rm in}$ là 1.31, 1.85, 2.96. Với phổ thật của Granite (pool covariance) và $c=0.5$, tỉ số là 1.63–1.67; với phổ $i^{-1}$ là 1.67; với MP là 1.72. Như vậy tỉ số gần như **không phụ thuộc phổ**. Điều này giải thích vì sao các báo cáo thực nghiệm khác nhau đều thấy những con số cùng cỡ.

## IV.4 Damping: một cược Bayes có định luật co giãn

### Định lý 4 [Mới; (a)–(c) Đã chứng minh, (d) Đã chứng minh dạng phác thảo, (e) Đã biết + áp dụng; Đã kiểm số S4–S6]
Giả sử (G), (I), (O), (Q), quy tắc là GPTQ với damping $\delta$, và $R_t=(\hat H_{F_tF_t}+\delta I)^{-1}$.

(a) **Phân rã chính xác.**
$$\frac{12}{\Delta^2}\mathbb E\,\mathcal E_{\rm test}(\delta)=\sum_t\Big[D_t+\delta^2\,\mathbb E\,\beta_t^\top R_t\Sigma_{F_tF_t}R_t\beta_t+\frac{D_t}{n}\mathbb E\operatorname{tr}\big(\Sigma_{F_tF_t}R_t\hat H_{F_tF_t}R_t\big)\Big].$$

(b) **Undamped không bao giờ tối ưu.** Nếu $n\ge d+3$ và $d\ge2$, thì $\frac{d}{d\delta}\mathbb E\,\mathcal E_{\rm test}\big|_{\delta=0^+}=-\frac{\Delta^2}{12}\cdot\frac2n\sum_tD_t\,\mathbb E\operatorname{tr}(\Sigma_{F_tF_t}\hat H_{F_tF_t}^{-2})<0$.

(c) **Đầu vào chéo.** Nếu $\Sigma$ chéo, thì với *mọi* mẫu $X$, $\delta\mapsto\mathcal E_{\rm test}(\delta)$ (lấy kỳ vọng theo $\varepsilon$) là giảm, và $\lim_{\delta\to\infty}$ là RTN.

(d) **Định luật $1/n$.** Với $d$ và $\Sigma$ cố định, $\delta=\theta/n$, và $n\to\infty$:
$$\frac{12}{\Delta^2}\mathbb E\,\mathcal E_{\rm test}=\sum_tD_t+\frac Kn+\frac{C+\theta^2B-2\theta A}{n^2}+o(n^{-2}),\quad A=\sum_tD_t\operatorname{tr}\Sigma_{F_tF_t}^{-1},\ B=\sum_t\beta_t^\top\Sigma_{F_tF_t}^{-1}\beta_t .$$
Trong đó $C$ không phụ thuộc $\theta$. Vậy $\theta^\star=A/B$, nghĩa là $\delta^\star=\frac{A}{B\,n}(1+o(1))$. Lợi ích của damping tối ưu so với không damping là $\frac{A^2}{Bn^2}+o(n^{-2})$, nhỏ hơn cái giá của calibration $K/n$ cỡ $1/n$ lần.

(e) **Chế độ tỉ lệ.** Khi $d/n\to c$ với $\delta>0$ cố định, mỗi số hạng của (a) có deterministic equivalent của rủi ro ridge [HMRT22, Bach24]. Gọi $\kappa_t$ là nghiệm của $\delta=\kappa\big(1-\frac1n\operatorname{tr}\Sigma_{FF}(\Sigma_{FF}+\kappa)^{-1}\big)$ và $\mathrm{df}_2=\operatorname{tr}\Sigma_{FF}^2(\Sigma_{FF}+\kappa_t)^{-2}$. Khi đó số hạng $t$ xấp xỉ $D_t+\frac{\kappa_t^2\beta_t^\top\Sigma_{FF}(\Sigma_{FF}+\kappa_t)^{-2}\beta_t+D_t\mathrm{df}_2/n}{1-\mathrm{df}_2/n}$. Dưới mô hình Haar của IV.3, công thức trở thành một profile tường minh theo $(\alpha,c,\delta,\mu)$; xem `qcalib.damped_profile_haar`.

*Chứng minh.*
(a) Ridge cho $\hat\beta_t-\beta_t=-\delta R_t\beta_t+R_tZ^\top\eta/n$ (thay $y=Z\beta_t+\eta$). Lấy kỳ vọng theo $\eta$ có điều kiện $Z$: số hạng chéo bằng 0 và $\mathbb E\eta\eta^\top=D_tI$. Áp dụng Bổ đề 1.
(b) Số hạng bias là $\delta^2\times$ một đại lượng bị chặn gần $0$, vì $\mathbb E\|\hat H^{-1}\|^2<\infty$ khi $n\ge p+4$; do đó đạo hàm tại $0^+$ của nó bằng 0. Với số hạng variance, $\frac{d}{d\delta}R\hat HR=-R^2\hat HR-R\hat HR^2$, bằng $-2\hat H^{-2}$ tại $0$. Hoán đổi đạo hàm và kỳ vọng được nhờ hội tụ bị chặn, với chặn trội $2\operatorname{tr}(\Sigma\hat H^{-2})$, khả tích khi $n\ge p+4$.Vì $p_t\le d-1$, điều kiện $n\ge d+3$ bảo đảm $n\ge p_t+4$ với mọi $t$. Số hạng của các $t$ có $p_t\ge1$ âm ngặt.
(c) Khi $\Sigma$ chéo, $\beta_t=0$, nên chỉ còn số hạng variance, và trong cơ sở riêng của $\hat H_{FF}$ nó bằng $\sum_i\frac{\hat\lambda_i}{(\hat\lambda_i+\delta)^2}\hat u_i^\top\Sigma_{FF}\hat u_i$, giảm theo $\delta$ với mọi mẫu.
(d) *(phác thảo)* Khai triển $R=\hat H^{-1}-\delta\hat H^{-2}+O(\delta^2\|\hat H^{-3}\|)$.
- Bias: $\delta^2\beta^\top\hat H^{-1}\Sigma\hat H^{-1}\beta=\frac{\theta^2}{n^2}\beta^\top\Sigma^{-1}\beta+o(n^{-2})$, vì $\hat H\to\Sigma$ trong $L^q$.
- Variance: $\frac{D}n\operatorname{tr}(\Sigma R\hat HR)=\frac Dn[\operatorname{tr}(\Sigma\hat H^{-1})-2\delta\operatorname{tr}(\Sigma\hat H^{-2})+O(\delta^2)]$, với $\mathbb E\operatorname{tr}(\Sigma\hat H^{-1})=\frac{np}{n-p-1}$ (không phụ thuộc $\theta$) và $\mathbb E\operatorname{tr}(\Sigma\hat H^{-2})=\operatorname{tr}\Sigma^{-1}(1+O(1/n))$.
- Ghép lại thu được dạng bậc hai theo $\theta$.

  Bước còn thiếu để thành chứng minh xuất bản là chặn phần dư $O(\delta^2)$ một cách đều theo $\theta$ trong một compact, cần moment $\mathbb E\|\hat H^{-1}\|^{4}$ (đúng khi $n\ge d+O(1)$).
(e) Áp dụng trực tiếp các deterministic equivalent của rủi ro ridge với thiết kế Gaussian [HMRT22, Bach24] cho từng hồi quy $t$, rồi cộng lại theo (a). Kết quả là deterministic equivalent từng số hạng, không phải đẳng thức hữu hạn mẫu. ∎

*Kiểm số.*
- **S4 (Haar, $d=600$, phổ $i^{-1}$).** Profile damped dự đoán so với mô phỏng: sai lệch $\le1.6\%$ ở cả $c=0.5$ và $c=2$ ($n<d$), với $\delta\in\{0.003,0.03,0.3\}$.
- **S5 (không Haar, $d=200$, channel scale heavy‑tailed).** Công thức (e) khớp mô phỏng trong $\le2\%$ ở mọi $(n,\delta)$.
- **S6 (định luật $1/n$).** $\delta^\star_{\rm DE}/(\theta^\star/n)$ bằng 1.29, 1.05, 1.01 tại $n=4000$, 16000, 64000. Lợi ích của damping là 0.138, 0.0073, 0.0004 (giảm như $n^{-2}$), trong khi cái giá của calibration là 19.3, 4.67, 1.16 (giảm như $n^{-1}$). Tại $n/d=5$, $\delta^\star$ lớn gấp 20 lần $\theta^\star/n$: luật tiệm cận chỉ có hiệu lực khi $n\gg d$.

*Ý nghĩa và đối chiếu.*
- (d) cho thấy khi $n\gg d$ thì damping gần như vô nghĩa, vì lợi ích là $O(n^{-2})$. Điều này khớp với quan sát của [ChenYeh] rằng với 16,384 token các fraction không còn tách biệt.
- Khi $n\lesssim d$ thì (a), (e) và Định lý 2 cho thấy damping là bắt buộc.
- Định luật $\delta^\star\propto1/n$ (tức tỉ lệ với $d/n$ khi đo theo fraction của trung bình đường chéo) **khác bậc** so với khuyến nghị $\lambda\propto(d/n)^{1/3}$ của [GeorgeSaab]. Khuyến nghị đó tối ưu một *cận trên*, không phải rủi ro thật. Trên các lớp thật (E3) ta kiểm hướng này.

## IV.5 Stein‑GPTQ: co hướng bù theo từng bước

Mỗi bước GPTQ là một hồi quy Gaussian với $p_t$ biến giải thích. Với $p\ge3$, Baranchik [Bar73] chứng minh rằng ước lượng hợp lý cực đại của hồi quy trong mô hình Gaussian đồng thời là *không chấp nhận được* (inadmissible). Đề xuất: thay $b_t=\hat\beta_t$ bằng $b_t=s_t\hat\beta_t$, với
$$s_t=\Big(1-c_t\frac{1-R_t^2}{R_t^2}\Big)_+,\qquad R_t^2=1-\frac{\hat D_t}{\hat H_{tt}},\qquad c_t=\frac{p_t-2}{n-p_t+3}\quad(p_t\ge3;\ \text{ngược lại }s_t=1).$$
Ở đây $\hat D_t=c_t^\top\hat Hc_t$ là phần dư in‑sample, tức pivot mà GPTQ đã tính sẵn. Không có siêu tham số. Chi phí thêm là $O(d)$.

### Mệnh đề 5 (trội có điều kiện) [Mới; Đã chứng minh]
Giả sử (G), (I), (O), (Q), cố định $t$ với $p=p_t\ge3$, $n\ge p+2$, và đặt $W=Z^\top Z$ với $Z=X_{\cdot F_t}$. Với mọi hằng số $c>0$, quy tắc $b=(1-c\,\mathrm{RSS}/(\hat\beta^\top W\hat\beta))\hat\beta$ (không lấy phần dương) thoả
$$\mathbb E\big[\text{loss}_t(b)-\text{loss}_t(\hat\beta)\,\big|\,W\big]\le D_t^2(n-p)\,c\,\big[(c(n-p+2)+4)\lambda_{\max}(\Omega)-2\operatorname{tr}\Omega\big]\;\mathbb E\big[(\hat\beta^\top W\hat\beta)^{-1}\big|W\big],$$
với $\Omega=\Sigma_{FF}^{1/2}W^{-1}\Sigma_{FF}^{1/2}$. Do đó trên mọi thiết kế $W$ thoả $\operatorname{tr}\Omega/\lambda_{\max}(\Omega)>2+\frac{c(n-p+2)}{2}$, quy tắc co cho rủi ro có điều kiện **nhỏ hơn ngặt**. Ma trận $\Omega$ có cùng phổ với $\tilde W^{-1}$, $\tilde W\sim\mathrm{Wishart}_p(n,I)$, nên xác suất của sự kiện này là một đại lượng *pivotal*, không phụ thuộc $\Sigma$.

*Chứng minh.* Có điều kiện theo $W$: $\hat\beta\sim\mathcal N(\beta,D_tW^{-1})$, còn $\mathrm{RSS}\sim D_t\chi^2_{n-p}$ độc lập với $(\hat\beta,W)$, với $\mathbb E\mathrm{RSS}=D_t(n-p)$ và $\mathbb E\mathrm{RSS}^2=D_t^2(n-p)(n-p+2)$. Đặt $q=\hat\beta^\top W\hat\beta$ và $h(\hat\beta)=\Sigma_{FF}\hat\beta/q$. Bổ đề Stein cho vector Gaussian với hiệp phương sai $D_tW^{-1}$: $\mathbb E[(\hat\beta-\beta)^\top h]=D_t\mathbb E\operatorname{tr}(W^{-1}\nabla h)=D_t\mathbb E[\operatorname{tr}(W^{-1}\Sigma_{FF})/q-2\hat\beta^\top\Sigma_{FF}\hat\beta/q^2]$. Khai triển hiệu loss:
$$c^2\mathrm{RSS}^2\frac{\hat\beta^\top\Sigma\hat\beta}{q^2}-2c\,\mathrm{RSS}\frac{(\hat\beta-\beta)^\top\Sigma\hat\beta}{q},$$
rồi lấy kỳ vọng (RSS độc lập). Ta được $D_t^2(n-p)c\,\mathbb E[(c(n-p+2)+4)\hat\beta^\top\Sigma\hat\beta/q^2-2\operatorname{tr}(W^{-1}\Sigma)/q]$. Dùng $\hat\beta^\top\Sigma\hat\beta\le\lambda_{\max}(\Omega)\,q$ và $\operatorname{tr}(W^{-1}\Sigma)=\operatorname{tr}\Omega$. Việc lấy phần dương chỉ làm giảm thêm rủi ro, theo lập luận chuẩn của Baranchik về phần dương, áp dụng có điều kiện. ∎

**Conjecture 1 (trội vô điều kiện).** Với $c_t=\frac{p_t-2}{n-p_t+3}$ và $n\ge d+3$, Stein‑GPTQ có $\mathcal R(\text{Stein},\Sigma)<\mathcal R(\text{GPTQ},\Sigma)$ với **mọi** $\Sigma\succ0$. Hệ quả là GPTQ không damping không chấp nhận được, và Stein‑GPTQ vừa minimax vừa trội nó.
*Bằng chứng.* (i) [Bar73] chứng minh tính không chấp nhận được trong mô hình Gaussian đồng thời với $p\ge3$. Tôi chưa đọc được toàn văn để kiểm hằng số và sự khác biệt về intercept. (ii) Kiểm số S8: 20/20 cấu hình (5 loại $\Sigma$ × 4 giá trị $n$, $d=30$), Stein luôn tốt hơn với độ lệch 29–650 sai số chuẩn. Ví dụ ở $n=36$: đẳng hướng 65.6 → 37.0, tương quan yếu 59.3 → 33.5, AR(0.9) 13.2 → 12.2.
*Phần còn thiếu.* Cận có điều kiện ở Mệnh đề 5 chỉ âm khi $\operatorname{tr}\Omega/\lambda_{\max}\Omega>2+c(n-p+2)/2\approx p/2+1$, tương đương khoảng $p/n<1/9$. Cần một lập luận vô điều kiện kiểu Baranchik, khai thác phân phối đồng thời của $(W,\hat\beta)$, thay cho cận theo $\lambda_{\max}$.

## IV.6 MoE: ngưỡng đói dữ liệu và luật phân bổ

### Hệ quả 6 [Mới; Đã chứng minh từ Định lý 1–2]
Giả sử expert $e$ nhận tỉ lệ $\pi_e$ của các lượt định tuyến khi triển khai và có $n_e$ token calibration. Gọi $K_e=\sum_tD_t^{(e)}p_t$ và $\omega_e$ là trọng số scale (ví dụ $\sum_r\Delta_{r}^2/12$).
(a) **Ngưỡng đói.** Nếu $n_e\le d$, thì *mọi* quy tắc feedback có rủi ro xấu nhất vô hạn trên $\mathcal P(D^{(e)})$ (Định lý 2(a)). Mọi đảm bảo ở chế độ này đều phải đến từ prior (damping, CV, chia sẻ thống kê giữa các expert).
(b) **Bậc một.** Sai số thừa tổng cộng là $\sum_e\pi_e\omega_eK_e/n_e\,(1+O(d/n_e))$.
(c) **Luật căn bậc hai.** Với ngân sách $\sum_en_e=N$, ở bậc một, phân bổ tối ưu là $n_e\propto\sqrt{\pi_e\omega_eK_e}$, cho sai số thừa $(\sum_e\sqrt{\pi_e\omega_eK_e})^2/N$. Nếu $\omega_eK_e\equiv\kappa$, thì phân bổ tự nhiên $n_e\propto\pi_e$ và phân bổ cân bằng $n_e=N/E$ cho **cùng** sai số thừa $E\kappa/N$, còn phân bổ tối ưu cho $\kappa(\sum_e\sqrt{\pi_e})^2/N\le E\kappa/N$.
*Chứng minh.* (b) cộng Hệ quả 1.4 theo các expert. (c) tối ưu bằng Lagrange, hoặc dùng Cauchy–Schwarz $\sum a_e/n_e\cdot\sum n_e\ge(\sum\sqrt{a_e})^2$. ∎
*Đọc kết quả.* Lợi ích của expert‑balanced sampling [MoEQuant, EAQuant] **không** đến từ bậc một: ở đó cân bằng không tốt hơn tự nhiên. Nó đến từ việc đưa các expert ra khỏi chế độ đói (a). Trên Granite, routing khá đều, nên lợi ích bậc một của luật căn bậc hai chỉ là $E/(\sum\sqrt{\pi_e})^2=1.05$–$1.09$. Trong khi đó expert hiếm nhất ở lớp 4 chỉ nhận 0.03% lượt định tuyến, tức đói nặng.

## IV.7 Phạm vi, phản ví dụ và các điểm gãy

| Giả thiết | Dùng ở đâu | Bỏ đi thì sao |
|---|---|---|
| Dither (Q) | Bổ đề 0–1 | Rounding tất định: đồng nhất thức chỉ còn gần đúng. E1 cho thấy tỉ số thực đo/dự đoán ≈ 1 ở 4 bit (xem Part VII). Clipping làm lệch nhiều hơn [ChenYeh] |
| Gaussian (G) | Định lý 1, 2, 4, Mệnh đề 5 | Bổ đề 1 vẫn đúng. Với đuôi nặng, hệ số $\frac{n-1}{n-1-p}$ không còn chính xác (với thiết kế elliptic, $\mathbb E\operatorname{tr}\Sigma\hat H^{-1}$ phụ thuộc phân phối bán kính). Kiểm trên dữ liệu thật ở E1 |
| i.i.d. (I) | Mọi định lý | Token trong cùng một cửa sổ phụ thuộc nhau. Khi đó cỡ mẫu hiệu dụng nhỏ hơn $n$; CV theo token chọn damping quá nhỏ [ChenYeh, Atanasov et al.]. Ta lấy mẫu theo cửa sổ ở E3–E4 |
| Thứ tự cố định (O) | Bổ đề 0–1 | Act‑order sắp theo $\hat H_{tt}$ (phụ thuộc dữ liệu). Bổ đề 1 vẫn đúng có điều kiện theo thứ tự, nhưng Định lý 1 không còn chính xác |
| Haar | Định lý 3 | Hadamard ngẫu nhiên chỉ xấp xỉ Haar. Hệ quả 3.2 cần $D(\alpha)$ đơn điệu: **phản ví dụ** nếu không quay, vì một $\Sigma$ chéo với $\Sigma_{tt}$ tăng theo $t$ cho $D_t$ không đơn điệu và Chebyshev có thể đổi chiều. Khi đó chỉ còn cận thô của Hệ quả 1.1 |
| Sai số lớp ↔ loss mô hình | Toàn bộ | Lý thuyết ở mức một lớp. Kiểm end‑to‑end ở E5 |

**Phản ví dụ cho "càng damping càng tốt".** Định lý 2(c) và S7 cho thấy damping cố định có thể tệ tuỳ ý khi một hồi quy có hệ số lớn, chẳng hạn hai channel gần cộng tuyến với scale khác nhau.
**Phản ví dụ cho "GPTQ luôn tốt hơn RTN".** Hệ quả 1.2 cho thấy với đầu vào đẳng hướng hoặc chéo, GPTQ thua RTN ngoài mẫu với mọi $n$.

---

# Part V — Proposed Method

## V.1 Ba công cụ suy ra trực tiếp từ lý thuyết

**(T1) Dự báo sai số held‑out không cần lượng tử hoá.** Theo Bổ đề 1, sai số trên tập $B$ bằng $\frac{\Delta^2}{12}\sum_tc_t^\top Bc_t$. Ta tính được nó với một phép Cholesky, chi phí $O(d^3)$, và không phụ thuộc $W$. Cùng với Định lý 1 và Định lý 3, ta tiên đoán được tỉ số held‑out/in‑sample ngay từ phổ (`qcalib.oracle_profile`).

**(T2) Stein‑GPTQ.** Đây là thay đổi một dòng trong GPTQ.

```
Input : W (m×d), calibration X (n×d), bits, relative damping ν (default: ≈0 if n ≥ d+3)
H ← XᵀX/n ;  A ← H + ν·mean(diag H)·I
U ← chol(A⁻¹, upper)                          # as in GPTQ
C ← U / diag(U)[:,None]                       # rows c_t = (…,1,−β̂_t)
D̂_t ← c_tᵀ H c_t ;  R²_t ← 1 − D̂_t / H_tt ;  p_t ← d − t
s_t ← max(0, 1 − (p_t−2)/(n−p_t+3) · (1−R²_t)/R²_t)  if p_t ≥ 3 else 1
U_s ← U · s[:,None];  diag(U_s) ← diag(U)     # shrink each step's compensation only
run GPTQ with U_s in place of U (lazy-batch updates unchanged)
```

Chi phí thêm: $O(d^2)$ để tính $\hat D_t$ (hoặc $O(d)$ nếu đọc từ các pivot sẵn có), không đáng kể so với $O(md^2)$ của GPTQ.

**(T3) Damping.**
- Khi $n\gtrsim10d$, Định lý 4(d) cho thấy lợi ích chỉ là $O(n^{-2})$. Nếu muốn có một giá trị, dùng $\delta=\hat A/(\hat Bn)$ với $\hat A,\hat B$ ước lượng từ $\hat H$ (`experiments/damping_scaling.theta_star`).
- Khi $n\lesssim10d$, chọn bằng CV theo đơn vị độc lập (cửa sổ). Đây là quy tắc *unit CV* của [ChenYeh]; chỗ của tôi chỉ là cài đặt lại để kiểm.
- Khi $n\le d$ (MoE), Định lý 2(a) cho thấy bắt buộc phải có prior.

## V.2 Độ phức tạp

| Bước | Chi phí |
|---|---|
| GPTQ chuẩn | $O(d^3+md^2)$ |
| Stein‑GPTQ | Như trên, cộng $O(d^2)$ |
| Dự báo held‑out (T1), mỗi giá trị $\delta$ | $O(d^3)$, không phụ thuộc $m$ |
| $\theta^\star$ (V.1‑T3) | $O(d^3)$ (Cholesky ngược + $d$ phép giải tam giác) |
| CV theo $K$ fold, $G$ giá trị $\delta$ | $O(KGd^3)$ |

## V.3 Khả năng tổng quát hoá
- **Mọi thuật toán feedback tuyến tính** (OBS, LDLQ, Babai, Qronos với ma trận bù khác): Bổ đề 1–2 và Định lý 2 áp dụng nguyên vẹn, chỉ cần thay $b_t$.
- **Group‑wise scale:** trọng số hoá bước $t$ bằng $\Delta_{g(t)}^2$; các định lý giữ nguyên dưới dạng có trọng số.
- **Metric khác** (Hessian Kronecker kiểu YAQA, GPTAQ): thay $\Sigma$ bằng metric tương ứng trong Bổ đề 1. Định lý 1 cần thêm phân phối của metric ước lượng.

---

# Part VI — Comparison with Existing Research

## VI.1 Kiểm tra prior art (các lượt tìm và đọc trong phiên này)

| Công trình | Đã có gì | Quan hệ với tài liệu này |
|---|---|---|
| **[ChenYeh]** Chen & Yeh, *How Much Should GPTQ Damp? Cross‑Validation over Independent Calibration Units*, Zenodo 10.5281/zenodo.24281200, v9, 16/11/2026, preprint chưa phản biện. *Đã đọc toàn văn (pdftotext).* | Định lý 1 của họ: sai số = tổng sai số dự báo của các hồi quy ridge (= Bổ đề 1 ở đây). Unit CV, chứng minh không chệch và nhất quán theo số đơn vị. Nhận xét bằng lời rằng với $\Sigma$ chéo thì damping vô hạn là tốt nhất. Thực nghiệm rộng trên LLM | **Trùng: Bổ đề 1 và quy tắc CV.** Không có: định luật hữu hạn mẫu chính xác, minimax, xác suất tự do, định luật $1/n$, Stein, MoE |
| **[GeorgeSaab]** George & Saab, *Generalization Behavior of OPTQ and the Role of Regularization*, arXiv:2609.31560, 09/2026. *Đã đọc các định lý chính.* | Cận đều (matrix Chernoff) giữa sai số tổng thể và sai số calibration có điều chỉnh. Cận cho stochastic OPTQ. Khuyến nghị $\lambda\propto\|X\|_F^2/(m^{1/3}\min(m,N)^{2/3})$ với hằng số thực nghiệm | Là cận, không chính xác. Khuyến nghị co giãn $(d/n)^{1/3}$, **khác** định luật $1/n$ (Định lý 4(d)) |
| **[Keung]** Keung et al., *Revisiting Error Feedback for Model Quantization*, arXiv:2610.18139, 10/2026. *Đã đọc abstract và phần mở đầu.* | Cực tiểu theo cặp (phép quay, feedback) là $n\det(H)^{1/n}$, đạt bởi geometric mean decomposition | Hệ quả 3.1 dùng kết quả này để đo cái giá của phép quay Haar |
| [AVELIN] Akinin, báo cáo kỹ thuật 10/2026 | Đo thực nghiệm: held‑out gấp 2.6 lần in‑sample khi $n/d=0.12$–$0.4$ (NVFP4) | Định lý 1 và Hệ quả 3.2 giải thích định lượng (ở chế độ $n>d$) |
| QuIP [Chee et al., NeurIPS 2023] | LDLQ tối ưu trong lớp feedback tuyến tính (in‑sample); cận theo $\operatorname{tr}(H^{1/2})^2$ | In‑sample, không có phần thống kê |
| GPTQ ≡ Babai [Chen et al., ICLR 2026; Birnick, ICLR 2026] | Hình học lattice, cận lỗi Babai | In‑sample |
| [GorinSun] arXiv:1812.06532 | Đường chéo Cholesky của ma trận bất biến unitary ↔ S‑transform (quy ước khác) | Định lý 3 dùng cùng hiện tượng, ở dạng ridge‑df và cho mục đích khác |
| [Mourtada22] Ann. Statist. 2022 | Rủi ro minimax chính xác của bình phương tối thiểu với thiết kế ngẫu nhiên | Một hồi quy. Định lý 2 mở rộng sang $d$ hồi quy dùng chung dữ liệu nhờ Bổ đề 2 |
| [Bar73] Baranchik, Ann. Statist. 1973 | Inadmissibility của MLE hồi quy với Gaussian đồng thời, $p\ge3$ | Cơ sở cho Stein‑GPTQ và Conjecture 1 |
| MoEQuant (arXiv 2505.03804), EAQuant (arXiv 2506.13329) | Expert‑balanced sampling, thực nghiệm | Hệ quả 6 giải thích lợi ích đến từ đâu |
| [HMRT22], [Bach24], [Patil21], [Atanasov25] | Rủi ro ridge tiệm cận; CV/GCV, kể cả với mẫu tương quan | Công cụ cho Định lý 4(e) |

**Những gì tôi đã tìm mà không thấy:** một định luật hữu hạn mẫu chính xác cho GPTQ; cận dưới minimax cho calibration; profile Haar/S‑transform của các pivot GPTQ; định luật $\delta^\star\sim1/n$; co giãn kiểu Stein cho hướng bù của GPTQ; lý thuyết phân bổ calibration cho MoE. Các truy vấn đã dùng: "GPTQ calibration overfitting theory", "GPTQ ridge regression out‑of‑sample risk", "MoE PTQ calibration tokens per expert", "Cholesky S‑transform free compression", cùng việc đọc toàn văn [ChenYeh] và [GeorgeSaab]. **Novelty chưa thể khẳng định tuyệt đối**: lĩnh vực đang chuyển động rất nhanh (ba preprint liên quan chỉ trong tháng 9–11/2026).

## VI.2 Những ưu thế có thể chứng minh
1. **Chính xác thay vì cận.** Định lý 1 và Định lý 3 là đẳng thức (hữu hạn mẫu, hoặc giới hạn), trong khi [GeorgeSaab] cho cận có hằng số.
2. **Có cận dưới.** Định lý 2 cho biết không quy tắc nào vượt được, và chỉ ra khi nào damping là bắt buộc ($n\le d$).
3. **Định luật co giãn đúng bậc.** $\delta^\star\sim1/n$ (Định lý 4(d), S6) thay cho $(d/n)^{1/3}$.
4. **Một phương pháp mới không có siêu tham số** (Stein‑GPTQ), trội có điều kiện đã chứng minh, trội vô điều kiện là conjecture có bằng chứng số mạnh.

## VI.3 Giới hạn còn tồn tại
- Gaussian và i.i.d. là giả thiết mạnh. Dữ liệu LLM có đuôi nặng và token phụ thuộc nhau.
- Lý thuyết ở mức một lớp. Hiệu ứng lan truyền qua các lớp (GPTAQ, Qronos) chưa được mô hình hoá.
- Conjecture 1 chưa chứng minh. Định lý 4(d) mới ở mức phác thảo.
- Không xét clipping và group scale chi tiết.

---

# Part VII — Minimal Validation

## VII.1 Kiểm số tổng hợp (CPU, giây đến phút; `experiments/synthetic_checks.py`)

| Mã | Kiểm gì | Kết quả |
|---|---|---|
| S1 | Bổ đề 1 (GPTQ dither, $d=12$, 20k hàng) | Tỉ số thực/dự đoán: 0.996 ($B$ tuỳ ý), 0.995 ($B=A$); GPTQ tất định: 0.997 |
| S2 | Định lý 1 ($d=20$, $n=40$, $\Sigma$ không đẳng hướng, 20k lần lấy mẫu) | test: 1.00002; in‑sample: 0.99986; đẳng hướng: 1.3761 so với 1.3763 |
| S3 | Định lý 3 (Haar, $d=800$, phổ $i^{-1}$) | Profile khớp; oracle 0.3872/0.3868; $c=\frac12$: in‑sample 0.3049/0.3050, test 0.5113/0.5101 |
| S4 | Định lý 4(e) Haar damped, $c\in\{0.5,2\}$ | Sai lệch ≤ 1.6% |
| S5 | Định lý 4(e) không Haar, $d=200$ | Sai lệch ≤ 2% |
| S6 | Định lý 4(d), luật $1/n$ | Tỉ số $\delta^\star/(\theta^\star/n)$: 1.29 → 1.05 → 1.01 |
| S7 | Định lý 2, equalizer và damping nổ | Xem IV.2 |
| S8 | Stein‑GPTQ | 20/20 cấu hình trội; xem IV.5 |

## VII.2 Thực nghiệm tối thiểu trên lớp thật

**Thiết lập.** Granite‑3.0‑1B‑A400M (MoE, 32 expert, top‑8, $d=1024$; `down_proj` có $d=512$), chạy trên CPU. Calibration lấy từ WikiText‑2 train (cửa sổ 512 token), held‑out từ WikiText‑2 test. Lượng tử hoá đối xứng theo hàng, absmax, 3 và 4 bit, dùng GPTQ tất định *thật* (không dither) với lazy‑batch. Code: `experiments/collect_activations.py`, `layerwise_validation.py`, `damping_scaling.py`, `stein_real.py`, `e2e_moe_ppl.py`.

**Giả thuyết và tiêu chí bác bỏ.**
- **H1 (Bổ đề 1 và Định lý 1 dự báo đúng thực tế).** Sai số held‑out của GPTQ tất định nằm trong ±15% so với dự báo dither ở 4 bit. *Bác bỏ* nếu lệch hệ thống > 30%.
- **H2 (lạc quan in‑sample).** Tỉ số held‑out/in‑sample tăng khi $n/d$ giảm, và ở $n/d\ge2$ không vượt trần của Hệ quả 3.2 quá 20% (Hệ quả 3.2 chỉ chặt dưới phép quay).
- **H3 (định luật damping).** Damping tốt nhất giảm theo $n$, với độ dốc $\log\delta^\star$ theo $\log n$ gần $-1$ khi $n\gg d$ (không phải $-1/3$).
- **H4 (Stein‑GPTQ).** Stein‑GPTQ không tệ hơn GPTQ không damping trên mọi lớp và mọi $n$, và tốt hơn ở $n/d$ nhỏ.
- **H5 (MoE).** Ở ngân sách calibration nhỏ, lợi ích của damping chọn bằng dữ liệu so với 1% tập trung ở các expert có $n_e/d$ nhỏ. End‑to‑end, perplexity cải thiện ở calibration nhỏ và gần như biến mất ở calibration lớn.

Mọi con số dưới đây được sinh bởi `experiments/summarize_results.py` từ các file JSON trong `experiments/results/`; bảng đầy đủ ở `experiments/results/summary.md`.

### E1 — Bổ đề 1 trên lớp thật (kiểm H1)

Ta so sai số của GPTQ **tất định** (round‑to‑nearest có clipping, không dither) với dự báo dither $\frac{\Delta^2}{12}\sum_tc_t^\top Bc_t$. Có 9 ma trận (q_proj, gate_up và down của expert được dùng nhiều nhất, ở các lớp 4, 12, 20), $n/d$ từ 0.5 đến 32, 3 và 4 bit, và 10 mức damping, tổng cộng 1020 cấu hình.

| Tập con | Đại lượng | Trung vị thực/dự báo | 5%–95% | Lệch lớn nhất |
|---|---|---|---|---|
| 4 bit | held‑out | 0.992 | 0.971–1.013 | 10.5% |
| 4 bit | in‑sample | 0.997 | 0.975–1.007 | 3.0% |
| 3 bit | held‑out | 0.953 | 0.844–0.994 | 19.6% |
| 3 bit | in‑sample | 0.981 | 0.863–1.012 | 14.7% |

**Kết luận H1.**
- **Đạt ở 4 bit:** 90% số cấu hình lệch dưới 3%.
- **Đạt một phần ở 3 bit:** rounding tất định tốt hơn mô hình nhiễu đều khoảng 5% (trung vị), đuôi lệch tới 20%. Mức này vẫn dưới ngưỡng bác bỏ 30%, nhưng vượt ±15%. Nguyên nhân: ở 3 bit, clipping và phân phối sai số làm tròn không còn đều.
- E1 chỉ kiểm *đồng nhất thức* (Bổ đề 1, có điều kiện theo $\hat H$). Phần thống kê (Định lý 1 và 3) được kiểm ở E2.

### E2 — Lạc quan in‑sample (kiểm H2)

Tỉ số held‑out/in‑sample, 4 bit, damping gần bằng 0 (tương đối $10^{-4}$):

| Ma trận | n/d=0.5 | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| L4 q_proj | 14.1 | 5.65 | 1.94 | 1.39 | 1.21 | – | 1.08 |
| L12 q_proj | 17.3 | 5.19 | 1.84 | 1.35 | 1.19 | – | 1.08 |
| L20 q_proj | 13.2 | 5.28 | 1.83 | 1.36 | 1.20 | – | 1.10 |
| L4 e30 gate_up | 16.7 | 7.76 | 2.26 | 1.52 | 1.28 | – | – |
| L12 e19 gate_up | 16.0 | 6.88 | 1.87 | 1.38 | 1.21 | – | – |
| L20 e8 gate_up | 16.0 | 7.39 | 2.06 | 1.47 | 1.28 | – | – |
| L4 e30 down | 27.3 | 11.6 | 2.87 | 1.72 | 1.31 | 1.17 | – |
| L12 e19 down | 19.4 | 8.39 | 2.10 | 1.42 | 1.19 | 1.09 | – |
| L20 e8 down | 47.6 | 22.3 | 4.88 | 2.45 | 1.88 | 1.58 | – |
| **Trần Hệ quả 3.2 (Haar, Gaussian)** | ∞ | ∞ | 1.85 | 1.32 | 1.14 | 1.07 | 1.03 |

**Kết luận H2.** Kết quả khác nhau theo loại ma trận.
- **Tỉ số tăng đơn điệu khi $n/d$ giảm** ở mọi ma trận, và bùng nổ khi $n\le d$. Điều này khớp định tính với Định lý 1 (rủi ro không damping $=\infty$ khi $n\le d$) và Định lý 2(a).
- **q_proj đạt**, và đạt *định lượng*: ở $n/d=2$, tỉ số đo được là 1.83–1.94, so với trần 1.85 và giá trị công thức đóng 1.63–1.67 từ phổ thật (Part IV). Ở $n/d\ge4$, vượt trần không quá 6% (trừ $n/d=32$: 1.08–1.10 so với 1.03).
- **gate_up đạt** (vượt trần 1–22%).
- **down_proj không đạt**: ở $n/d=2$ vượt trần 14–164%. Ngay cả ở $n/d=16$, tỉ số vẫn là 1.09–1.58 thay vì 1.07. Như vậy có một *sàn* không tiêu biến theo $n$.

Tôi cho rằng sàn này đến từ hai thứ: dịch phân phối WikiText train → test, và đầu vào $\mathrm{silu}(g)\odot u$ đuôi nặng, không Gaussian. Cả hai nằm ngoài giả thiết (G) và (I) (xem IV.7). Đây là giới hạn thật của lý thuyết, không phải nhiễu đo.

### E2b — Hệ quả thực hành: damping 1% so với damping chọn bằng dữ liệu

Bảng đầy đủ (9 ma trận × 2 mức bit × 5–6 giá trị $n$) ở `summary.md`. Tóm tắt, ở 4 bit (3 bit cho cùng xu hướng):

| | $n/d\le1$ | $n/d=2$ | $n/d\ge8$ |
|---|---|---|---|
| q_proj: giảm sai số held‑out của CV so với 1% | 22–40% | 9–13% | ≤ 2% |
| gate_up (expert) | 41–51% | 16–21% | ≤ 3% |
| down (expert) | 44–63% | 22–40% | 1.5–15% |
| GPTQ‑1% tệ hơn RTN? | gate_up và down: **có** (tới 3.0× RTN) | down: có | không (trừ L20 down) |

GPTQ‑CV cách oracle (lưới damping tốt nhất trên chính tập held‑out) trong khoảng 0–5%. Damping tối ưu theo **tỉ lệ tương đối** giảm từ 0.3–1 ở $n/d=0.5$ xuống 0.01–0.03 ở $n/d=32$. Mặc định 1% đúng là "chọn cho $n$ lớn".

Hiện tượng "GPTQ thua RTN ở expert hiếm" đã được quan sát thực nghiệm ([AVELIN], [ChenYeh]). Định lý 2(a) cho lời giải thích: khi $n\le d$, *không* quy tắc nào không có prior có rủi ro xấu nhất hữu hạn.

### E3 — Định luật damping (kiểm H3)

Đại lượng đo là $\delta^\star$ thực nghiệm: argmin của rủi ro held‑out (Bổ đề 1) trên lưới 36 điểm. Giá trị được tinh chỉnh bằng nội suy parabol theo $\log\delta$, và lấy trung bình 3 lần rút các cửa sổ 512 token độc lập.

| Ma trận | $\delta^\star$ tại n/d = 2 → 32 | $\delta^\star/(\theta^\star/n)$ | Độ dốc $\log\delta^\star$ theo $\log n$ ($n\ge2d$) |
|---|---|---|---|
| L4 q_proj | 0.22 → 0.0245 | 1.75 → 3.13 | **−0.79** |
| L12 q_proj | 0.151 → 0.0141 | 2.53 → 3.78 | **−0.86** |
| L20 q_proj | 0.40 → 0.0354 | 2.93 → 4.15 | **−0.87** |
| Dự báo Định lý 4(d) | | → 1 | −1 |
| Quy tắc $(d/n)^{1/3}$ [GeorgeSaab] | | | −0.33 |

Giá trị của damping, đo bằng sai số tại $\delta^\star$ chia sai số tại 1%, giảm như sau:
- 0.64–0.77 ở $n/d\le1$;
- 0.80–0.87 ở $n/d=2$;
- 0.90–0.98 ở $n/d=4$–$8$;
- 0.997–1.000 ở $n/d=32$.

Như vậy lợi ích tắt nhanh hơn $1/n$, phù hợp định tính với $\Theta(n^{-2})$.

**Kết luận H3.**
- **Bậc co giãn được xác nhận:** trên khoảng $n$ rộng 16 lần, $\delta^\star$ giảm 9–11 lần. Quy tắc $(d/n)^{1/3}$ chỉ dự báo giảm 2.5 lần, nên bị bác bỏ rõ.
- **Hằng số $\theta^\star$ chưa được xác nhận:** $\delta^\star$ thực lớn hơn $\theta^\star/n$ 2–4 lần, và tỉ số này còn tăng chậm theo $n$.

Có ba giải thích khả dĩ, chưa tách riêng được:
1. Token trong một cửa sổ phụ thuộc nhau, nên $n_{\rm eff}<n$. Điều này đẩy $\delta^\star$ lên theo một hằng số.
2. Dịch phân phối train/test tạo một số hạng sai lệch không tiêu biến. Dưới covariate shift, ridge tối ưu có giới hạn khác 0, làm độ dốc thoải dần.
3. Ngay cả với Gaussian (S6), tiệm cận của Định lý 4(d) cần $n/d$ vài chục.

### E4 — Stein‑GPTQ trên lớp thật (kiểm H4)

Sai số held‑out ở 4 bit, trung bình 3 lần rút. Các cột: RTN | không damping | 1% | CV | Stein (không damping) | Stein + CV.

| Trường hợp | RTN | 0 | 1% | CV | Stein | Stein+CV |
|---|---|---|---|---|---|---|
| L4 q, n/d=1.25 | 0.0079 | 0.0062 | 0.0046 | **0.0035** | 0.0051 | 0.0036 |
| L12 q, n/d=1.25 | 0.0133 | 0.0094 | 0.0068 | 0.0056 | 0.0079 | **0.0055** |
| L20 q, n/d=1.25 | 0.0174 | 0.0200 | 0.0149 | 0.0117 | 0.0166 | **0.0110** |
| L20 q, n/d=8 | 0.0174 | 0.0094 | 0.0092 | 0.0091 | 0.0092 | **0.0089** |
| L4 e30 down, n/d=1.25 | 0.0258 | 0.0737 | 0.0515 | 0.0255 | 0.0497 | **0.0251** |
| L12 e19 down, n/d=1.25 | 0.0297 | 0.0633 | 0.0474 | 0.0288 | 0.0430 | **0.0285** |
| L20 e8 down, n/d=1.25 | 0.0228 | 0.1479 | 0.0660 | 0.0259 | 0.1072 | **0.0241** |
| L20 e8 down, n/d=8 | 0.0228 | 0.0295 | 0.0288 | 0.0238 | 0.0281 | **0.0232** |

Đủ 24 ô ở `summary.md`.

**Kết luận H4.**
- **Đạt.** Stein ≤ không damping ở **24/24** ô. Mức giảm là 16–18% ở q_proj và 27–33% ở down khi $n/d=1.25$, và 2–5% khi $n/d=8$. Lợi ích tập trung ở $n/d$ nhỏ, đúng như dự báo.
- **Stein bổ sung cho damping chứ không thay thế được.** Stein+CV tốt nhất ở 23/24 ô; ngoại lệ là L4 q, $n/d=1.25$, với 0.0036 so với 0.0035. Mức giảm so với CV đạt tới 7% (L20 e8 down: 0.0259 → 0.0241).
- **Stein một mình không đủ cho down_proj** khi $n/d$ nhỏ: vẫn tệ hơn RTN 1.4–4.7 lần. Lý do: Mệnh đề 5 chỉ hứa trội so với GPTQ không damping, và rủi ro của chính GPTQ không damping ở đây đã rất lớn (đuôi nặng, dịch phân phối).

### E5a — MoE theo từng expert (kiểm H5, mức lớp)

Ba lớp × 32 expert × (gate_up, down), 4 bit. Ngân sách calibration là tổng số token; mỗi expert nhận khoảng ngân sách × 8/32 token. Bảng nhóm theo $n_e/d$:

| Ngân sách | Ma trận | Nhóm $n_e/d$ | GPTQ‑1% / RTN | GPTQ‑CV / RTN | CV tốt hơn 1% |
|---|---|---|---|---|---|
| 2048 | down | 0.25–1 | 2.17–2.39 | 0.97–1.03 | 100% expert |
| 2048 | down | 1–4 | 1.49–1.86 | 0.94–0.98 | 100% |
| 2048 | gate_up | 0.25–1 | 1.12–1.37 | 0.66–0.79 | 100% |
| 2048 | gate_up | < 0.25 | 0.65–1.26 | 0.50–0.85 | 100% |
| 8192 | down | ≥ 4 | 0.99–1.05 | 0.88–0.91 | 100% |
| 32768 | down | ≥ 4 | 0.84–0.88 | 0.82–0.86 | 97–100% |
| 32768 | gate_up | ≥ 4 | 0.53–0.60 | 0.51–0.59 | 100% |

(Khoảng giá trị là trên 3 lớp.)

**Kết luận H5 (mức lớp): đạt.**
- Ở ngân sách nhỏ, GPTQ‑1% tệ hơn RTN ở *hầu hết* expert, tới 2.4 lần với down. CV đưa về mức ngang hoặc tốt hơn RTN.
- Ở ngân sách lớn ($n_e/d\ge4$), khác biệt giữa CV và 1% chỉ còn 2–3%.
- Một chi tiết khớp lý thuyết: **nhóm tệ nhất là $n_e/d\in[0.25,1]$, không phải nhóm đói nhất** ($<0.25$). Theo Định lý 4(e), rủi ro với damping cố định nhỏ có đỉnh kiểu double descent quanh $c=d/n\approx1$ (hiện tượng đã biết của ridge gần như không điều chuẩn [HMRT22]). Khi $n\ll d$, damping 1% chiếm ưu thế trên không gian null của $\hat H$, nên GPTQ suy biến gần thành RTN.

### E5b/E6 — End‑to‑end perplexity (CPU và Kaggle GPU)

Bảng sinh tự động bởi `experiments/summarize_results.py` (xem `experiments/results/summary.md`); số trong văn bản dưới đây được đọc từ đó.

**E5b‑CPU: Granite‑3.0‑1B‑A400M (40 expert), WikiText‑2 test 40×512 token, calibration WikiText‑2 train.** FP16: 9.180.

| bit | chuỗi calib (×512) | RTN | GPTQ rel=1% | GPTQ‑CV |
|---|---|---|---|---|
| 3 | 8 | 2094.7 | 848.7 | 208.9 (fold theo token); **105.1** (fold theo chuỗi) |
| 3 | 64 | – | **61.6** | 71.6 (fold theo token); 67.7 (fold theo chuỗi) |
| 4 | 8 | 14.17 | 12.49 | **11.25** |

**E6‑GPU: OLMoE‑1B‑7B (64 expert, top‑8), Kaggle 1×T4.** Calibration theo giao thức GPTQ (C4 train, chuỗi 2048 token, seed 0, tập 16 lồng trong tập 128). Đánh giá: perplexity WikiText‑2 test / C4 validation (256×2048 token), cửa sổ 2048. FP16: 7.488 / 11.808. Ô in đậm là tốt nhất trên WikiText‑2.

| bit | group | chuỗi calib | RTN | GPTQ rel=1% | GPTQ‑CV | Stein‑GPTQ‑CV |
|---|---|---|---|---|---|---|
| 3 | 128 | 16 | 9.883 / 13.963 | 10.303 / 13.894 | 9.433 / 13.362 | **9.372 / 13.325** |
| 3 | 128 | 128 | 9.883 / 13.963 | 9.239 / 13.256 | 9.205 / 13.208 | **9.137 / 13.203** |
| 4 | per‑channel | 16 | 8.426 / 12.718 | 8.542 / 12.612 | 8.306 / 12.509 | **8.296 / 12.499** |
| 4 | per‑channel | 128 | 8.426 / 12.718 | 8.278 / 12.478 | 8.235 / 12.454 | **8.235** / 12.466 |

Damping do CV chọn có trung bình $\log_{10}\text{rel}=-0.15$ (rel ≈ 0.7) với 16 chuỗi và $-0.46$ (rel ≈ 0.35) với 128 chuỗi: lớn hơn mặc định 1% từ 35 đến 70 lần, và giảm khi $n$ tăng, đúng chiều của Định lý 4.

**Kết luận E5b/E6.**
- **Tích cực (khớp Định lý 2 và Hệ quả 6), seed 0** (xem bảng 3 seed bên dưới cho phiên bản đã sửa). Trên OLMoE với 16 chuỗi, GPTQ với damping mặc định 1% **tệ hơn RTN** trên WikiText‑2 ở cả 3 bit (10.30 so với 9.88) lẫn 4 bit (8.54 so với 8.43). Damping chọn bằng CV đảo ngược điều này. Stein+CV thu hẹp khoảng cách tới FP16 so với GPTQ‑1% thêm 33% (3 bit) và 23% (4 bit) trên WikiText‑2, và thắng trên cả C4.
- **Tích cực nhưng nhỏ.** Với 128 chuỗi, lợi ích còn 5–6% khoảng cách tới FP16. Mức này đúng như dự báo (khi $n/d$ lớn, lựa chọn damping ít quan trọng), Bảng 3 seed bên dưới cho thấy lợi ích này cùng dấu ở cả 3 seed với 3 bit, nhưng biến mất ở 4 bit.
- **Stein (Mệnh đề 5) trên mô hình thật:** Stein+CV tốt hơn hoặc bằng CV ở 4/4 ô trên WikiText‑2, và ở 3/4 ô trên C4 (thua 0.01 ở 4 bit, 128 chuỗi).
- **Tiêu cực (CPU), vẫn đứng.** Trên Granite với 64 chuỗi × 512, CV **thua** mặc định (71.6 so với 61.6). Giả thuyết ban đầu: bản CPU chia fold theo *token*, nên các token tương quan trong cùng một chuỗi nằm ở cả tập huấn luyện lẫn tập kiểm định và CV chọn sai. Tôi đã chạy lại với fold theo *chuỗi* (`--method cv_seq`). Perplexity cải thiện từ 71.6 xuống 67.7 (damping trung bình được chọn tăng từ 0.235 lên 0.333, đúng chiều dự đoán: fold theo token đánh giá quá lạc quan nên chọn damping quá nhỏ), nhưng **vẫn kém mặc định 1% (61.6)**. Ở 8 chuỗi, fold theo chuỗi cũng tốt hơn rõ rệt: 105.1 so với 208.9 (fold theo token) và 848.7 (mặc định 1%). Vậy cách chia fold chỉ giải thích một phần. Giả thuyết còn lại, chưa kiểm: tiêu chí CV là sai số tái tạo *từng lớp* với đầu vào FP, trong khi ở 3 bit trên mô hình 1B, sai số tích luỹ giữa các lớp mới chiếm ưu thế; damping lớn làm GPTQ gần RTN hơn, và điều đó có thể có hại ở mức toàn mô hình dù có lợi ở từng lớp. Với $n/d$ lớn, Định lý 4 không còn dự báo lợi ích, nên kết quả này không mâu thuẫn với lý thuyết, nhưng cho thấy CV theo lớp không phải lúc nào cũng an toàn.
- **Không đủ để thay thế tăng dữ liệu:** Stein+CV với 16 chuỗi (9.37) vẫn kém GPTQ‑1% với 128 chuỗi (9.24). Lý thuyết sửa được *cách dùng* một ngân sách nhỏ, không bù được việc thiếu dữ liệu.
- **Chi phí.** CV mất thêm khoảng 11–12 phút trên OLMoE (lượng tử hoá: ~3 phút với 1%, ~14–18 phút với CV). Damping CV chọn không phụ thuộc số bit, nên được lưu đệm và dùng lại cho các lượt khác cùng ngân sách, kể cả Stein+CV; thời gian của các lượt đó không gồm phần CV.

**E6 qua 3 seed calibration (seed 0, 1, 2; mỗi seed một tập 16 ⊂ 128 chuỗi riêng).** Trung bình ± độ lệch chuẩn, WikiText‑2 / C4. Cột cuối: hiệu (GPTQ‑1% − Stein+CV) trên WikiText‑2 ghép cặp theo seed.

| bit | group | chuỗi | GPTQ 1% | GPTQ‑CV | Stein+CV | hiệu 1% − Stein (min…max) |
|---|---|---|---|---|---|---|
| 3 | 128 | 16 | 9.984±0.278 / 13.822±0.074 | 9.356±0.068 / 13.358±0.007 | **9.288±0.076 / 13.328±0.008** | 0.696 (0.570…0.931) |
| 3 | 128 | 128 | 9.230±0.012 / 13.246±0.009 | 9.174±0.029 / 13.201±0.019 | **9.140±0.027** / 13.202±0.005 | 0.090 (0.066…0.101) |
| 4 | per‑channel | 16 | 8.470±0.065 / 12.615±0.032 | 8.287±0.024 / 12.516±0.006 | **8.258±0.034 / 12.492±0.012** | 0.213 (0.174…0.246) |
| 4 | per‑channel | 128 | 8.254±0.034 / **12.450**±0.031 | 8.233±0.013 / 12.444±0.010 | **8.230**±0.008 / 12.458±0.013 | 0.024 (−0.007…0.043) |

RTN (không phụ thuộc seed): 9.883 / 13.963 (3 bit), 8.426 / 12.718 (4 bit). Kết luận qua 3 seed:
- **Ở 16 chuỗi, lợi ích vững:** Stein+CV thắng GPTQ‑1% ở **3/3 seed** cho cả hai mức bit và cả hai tập đánh giá; trung bình thu hẹp khoảng cách tới FP16 thêm 28% (3 bit) và 22% (4 bit).
- **Sửa lại nhận định của seed 0:** "GPTQ‑1% tệ hơn RTN" chỉ đúng ở **1/3 seed** với 3 bit (10.30; hai seed còn lại 9.79 và 9.85 tốt hơn RTN 9.88) và **2/3 seed** với 4 bit (8.54, 8.46 so với RTN 8.43; seed 1 là 8.42). Trung bình qua seed, GPTQ‑1% vẫn kém RTN trên WikiText‑2 ở cả hai mức bit (9.98 > 9.88; 8.47 > 8.43), nhưng tốt hơn RTN trên C4. Đây là vùng biên, không phải đảo ngược rõ rệt.
- **Phát hiện mới: damping lớn làm kết quả ổn định hơn theo seed.** Ở 16 chuỗi, độ lệch chuẩn qua seed giảm từ 0.278 xuống 0.076 (3 bit, ~3.7 lần) và từ 0.065 xuống 0.034 (4 bit). Điều này khớp trực giác của Định lý 2: damping là prior, nên giảm phương sai ước lượng theo mẫu calibration.
- **Ở 128 chuỗi, 3 bit:** lợi ích nhỏ (5% khoảng cách) nhưng **cùng dấu ở 3/3 seed** trên cả hai tập ⇒ có thật, không phải nhiễu.
- **Ở 128 chuỗi, 4 bit per‑channel: không có lợi ích (kết quả trung tính/âm).** Trên WikiText‑2 hiệu trung bình 0.024 với một seed âm; trên C4, Stein+CV **kém** GPTQ‑1% (12.458 so với 12.450; thua ở seed 1 và 2).
- Tổng cộng 12 cặp (seed × cấu hình): Stein+CV < GPTQ‑1% ở 11/12 trên WikiText‑2 và 10/12 trên C4; Stein+CV ≤ CV ở 11/12 trên WikiText‑2 nhưng chỉ 8/12 trên C4. **Lợi ích của Stein so với CV trên C4 không ổn định.**

**E6‑GPU: Qwen2.5‑7B (dense, 28 lớp, $d_{\rm model}=3584$, `down_proj` $d=18944$), Kaggle 2×T4, 1 seed (seed 0).** FP16: 6.833 / 11.881 (WikiText‑2 / C4). Ô in đậm là tốt nhất trên WikiText‑2.

| Bit | Nhóm | Số chuỗi | RTN | GPTQ‑1% | CV | Stein+CV |
|---|---|---|---|---|---|---|
| 3 | 128 | 16 | 11.971 / 18.343 | 8.940 / 14.022 | 8.314 / 13.381 | **8.189 / 13.327** |
| 3 | 128 | 128 | 11.971 / 18.343 | **NaN / NaN** (phân kỳ) | **8.052 / 13.183** | 8.071 / 13.194 |
| 4 | per‑channel | 16 | 9.122 / 15.294 | 8.052 / 13.193 | 7.718 / **12.844** | **7.700** / 12.860 |

- **Tích cực, mạnh hơn OLMoE (1 seed).** Với 16 chuỗi, 3 bit: Stein+CV thu hẹp khoảng cách tới FP16 so với GPTQ‑1% thêm **36%** trên WikiText‑2 (8.940 → 8.189) và **32%** trên C4; CV riêng: 30% / 30%. Dự đoán viết trước khi có kết quả ("lợi ích trên mô hình dense *nhỏ hơn* OLMoE") **sai**.
- **Damping CV chọn rất khác nhau theo loại ma trận.** `down_proj` ($d=18944$): rel = 0.75 ở 25/28 lớp với 16 chuỗi (75 lần mặc định) và ≥ 0.225 ở 26/28 lớp ngay cả với 128 chuỗi ($n/d\approx13.8$); các ma trận khác (q/k/v, o, gate/up) phần lớn 0.075–0.225 với 16 chuỗi và 0.0225–0.075 với 128 chuỗi. Điều này khớp giải thích ở Định lý 2/Định lý 4 (ma trận có $n/d$ nhỏ cần damping lớn), nhưng **chưa có ablation** tách đóng góp của `down_proj`.
- **GPTQ‑1% phân kỳ ở 128 chuỗi (3 bit).** Sau khi lượng tử hoá lớp 0–3 với damping 1%, toàn bộ activation vào lớp 4 (262 144 token × 4 điểm móc) không hữu hạn; mọi lớp sau dùng $n=0$ và perplexity là NaN. Cùng cấu hình với 16 chuỗi thì không phân kỳ (8.940). CV và Stein+CV ở cùng 128 chuỗi chạy bình thường. Lỗi `cholesky failed` ở lượt Qwen đầu tiên (128 chuỗi) gần như chắc chắn là cùng hiện tượng: bản sửa "bỏ hàng không hữu hạn" chỉ tránh crash chứ không cứu được mô hình. **Đã chẩn đoán (16/12/2026, xem đoạn "Chẩn đoán phân kỳ" bên dưới):** lỗi số fp16 của GPTQ với damping 1% tại `down_proj` lớp 3; fp32 cho 8.163. Không được diễn giải là "GPTQ‑1% luôn phân kỳ".
- **Stein so với CV:** tốt hơn ở 16 chuỗi (cả hai tập), kém nhẹ ở 128 chuỗi (8.071 so với 8.052; 13.194 so với 13.183). Khớp với OLMoE: phần lợi của Stein nhỏ và không ổn định khi $n$ lớn.
- **Chi phí:** lượt CV đầu tiên mất 165 phút lượng tử hoá (gồm thống kê K fold cho $d=18944$, đẩy sang RAM) so với 13 phút cho GPTQ‑1%; lượt CV ở 128 chuỗi mất 203 phút. Sau khi lưu đệm damping, Stein+CV chỉ mất 21 phút (16 chuỗi) và 61 phút (128 chuỗi).
- **4 bit per‑channel, 16 chuỗi** (2 lượt bị bỏ ở kernel đầu, chạy bổ sung ở kernel `qcal-qwen7b-4bit`; Stein+CV dùng lại đúng damping CV cũ): CV thu hẹp 27% (WikiText‑2) và 27% (C4) khoảng cách của GPTQ‑1% tới FP16; Stein+CV 29% trên WikiText‑2 nhưng 25% trên C4 (kém CV trên C4). Ở lượt GPTQ‑1% này, max|Q|/max|W| chỉ 0.86–1.07 (không có trọng số bùng nổ) và activation lớn nhất ≈ 1.26·10⁴ từ lớp 4 trở đi (kênh activation cực lớn của Qwen2.5, xuất hiện sau lớp 3), vẫn dưới dải fp16 65504 khoảng 5 lần. Dữ liệu: `qwen7b_4bit_results.jsonl`, `qwen7b_4bit_diag/`, `qwen7b_4bit_damping/`, `qwen7b_4bit_progress.log`, `qwen7b_4bit_kernel_stdout.log`.
- Lần chạy đầu bỏ 2 lượt vì hết ngân sách 11.3 giờ. Dữ liệu: `experiments/results/kaggle/qwen7b_results.jsonl`, `qwen7b_run1.jsonl`, `qwen7b_damping/`, `qwen7b_progress.log`, `qwen7b_kernel_stdout.log`. Trong `qwen7b_results.jsonl`, `frac_n_lt_d` = 0.857 của lượt phân kỳ là do $n=0$ sau khi bỏ hàng, không phải do thiếu dữ liệu calibration (`summary.md` nay lấy cột này từ lượt CV).

**Damping mà CV chọn (phân tích sau, `experiments/analyze_cv_damping.py`).** Lưới CV có trần rel = 0.75. Với OLMoE @16 chuỗi, 97–98% ma trận chọn đúng trần (128 chuỗi: 42–45%); với Qwen @16 chuỗi: 29% (`down_proj` 89%). Như vậy CV bị chặn trên, damping tối ưu thật có thể lớn hơn, và trên OLMoE @16 chuỗi phương pháp gần như trùng với "damping cố định 0.75 cho expert". Một baseline damping cố định lớn **chưa được chạy**; đây là kiểm tra cần thiết trước khi gán lợi ích cho CV thay vì cho "damping lớn" nói chung. Từ 16 lên 128 chuỗi, trung vị rel giảm như $n^{-\alpha}$ với $\alpha\approx0.53$–0.58 (thô, bị đánh giá thấp do kẹt trần), dốc hơn không đáng kể so với E3 (0.79–0.87) và thấp hơn $\alpha=1$ của Định lý 4. Trung vị rel/($d/n$) dao động 0.7–17 theo loại ma trận, nên chưa có quy tắc rel = c·d/n dùng chung.

**Chẩn đoán phân kỳ (16/12/2026).** GPTQ‑1% của Qwen @128 chuỗi chạy lại với tính toán fp32 theo từng lớp: **8.163 / 13.267** (hữu hạn). Đối chứng fp16 lại cho NaN; chẩn đoán cho thấy `down_proj` lớp 3 có toàn bộ 67.9 triệu phần tử Q không hữu hạn, nghĩa là GPTQ ở fp16 với damping 1% thất bại về số tại lớp sinh ra kênh activation cực lớn của Qwen2.5 (≈ 10⁴). Damping 0.1 ở fp16 không gặp lỗi này. GPTQ‑1% @16 fp32 = 8.921 (fp16 8.940). Chi tiết và đối chiếu dự đoán: `docs/HANDOFF.md` mục 5.4.

**Baseline damping cố định (16/12/2026, 41 test case, `docs/HANDOFF.md` mục 5.6) — kết quả âm cho CV.** GPTQ với một rel chung cho mọi ma trận: rel = 1.0 thắng CV ở 8/11 cấu hình (WikiText‑2) và 6/11 (C4); hằng số tốt nhất (chọn sau) thắng CV 10/11. Như vậy lợi ích end‑to‑end của CV chủ yếu là "damping lớn hơn nhiều so với 1%" (đúng hướng Định lý 2), không phải tính thích nghi theo ma trận; lưới CV còn bị trần 0.75 cắt dưới tối ưu ≈ 1.0. Stein+CV vẫn thắng fixed tốt nhất ở 8/11 cấu hình (WikiText‑2), nên Mệnh đề 5 (co Stein) là phần còn đứng vững; fixed thắng Stein+CV chỉ 5/41 (WT2), 4/41 (C4).

### Thực nghiệm chưa làm (khai báo trung thực)
- Baseline damping cố định lớn (rel ∈ {0.1, 0.3, 1, 3}) **đã chạy** (41 test case, kết quả âm cho CV, xem trên); chưa mở rộng lưới CV quá 1.0; chưa chạy `stein_fixed`.
- OLMoE có 3 seed calibration (chưa đủ cho khoảng tin cậy chặt); Granite CPU và Qwen chỉ có 1 seed.
- Chưa có Llama‑3‑8B, MoE lớn (Mixtral, Qwen‑MoE), act‑order, hay phép quay Hadamard thật (Định lý 3 mới chỉ kiểm với Haar mô phỏng).
- Chưa chạy 2 bit, và chưa so với các phương pháp ngoài họ GPTQ (AWQ, QuIP#, OmniQuant).
- Mục tiêu của phần này là kiểm giả thuyết, không phải benchmark.

---

# Part VIII — Scientific Assessment

## VIII.1 Tóm tắt trung thực: cái gì đứng vững, cái gì chưa

| Kết quả | Toán học | Kiểm số (Gaussian) | Kiểm trên mô hình thật |
|---|---|---|---|
| Bổ đề 1 (đồng nhất thức; của [ChenYeh]) | đúng | S1 | **E1: ±3% ở 4 bit**, lệch ~5% ở 3 bit |
| Định lý 1 (luật hữu hạn mẫu chính xác) | chứng minh đầy đủ | S2 (≤ 0.02%) | E2: khớp ở q_proj, gate_up; **không khớp ở down_proj** (có sàn) |
| Định lý 2 (minimax, equalizer, damping nổ) | chứng minh đầy đủ | S7 | gián tiếp: E2b, E5a (GPTQ‑1% thua RTN khi $n\lesssim d$) |
| Định lý 3 + Hệ quả 3.2 (S‑transform, trần lạc quan) | chứng minh (dưới Haar) | S3 | E2: q_proj nằm trong trần ±6%; down vượt trần |
| Định lý 4(d) (luật $1/n$) | **phác thảo** | S6 | E3: độ dốc −0.79 đến −0.87 (bác bỏ $-1/3$); **hằng số lệch 2–4 lần** |
| Mệnh đề 5 (Stein‑GPTQ trội có điều kiện) | chứng minh đầy đủ | S8 (20/20) | E4: **24/24**; Stein+CV tốt nhất ở 23/24; E6 OLMoE (3 seed): Stein+CV ≤ CV ở 11/12 cặp trên WikiText‑2 nhưng chỉ 8/12 trên C4; E6 Qwen (1 seed): Stein+CV < CV ở 3 bit/16 chuỗi (8.189 so với 8.314) và 4 bit/16 chuỗi trên WikiText‑2 (7.700 so với 7.718, nhưng kém trên C4: 12.860 so với 12.844), > CV ở 3 bit/128 chuỗi (8.071 so với 8.052) |
| Conjecture 1 (trội vô điều kiện) | **chưa chứng minh** | S8 | – |
| Hệ quả 6 (MoE) | chứng minh | – | E5a: đạt mức lớp; **E6 (OLMoE, 3 seed): đạt** ở 16 chuỗi (3/3 seed); nhỏ ở 128 chuỗi 3 bit; không có ở 128 chuỗi 4 bit; E5b CPU: một kết quả âm (fold theo token) |

## VIII.2 Đánh giá theo các tiêu chí của hội nghị

**Tính mới: trung bình khá. Không còn "đột phá" như ý định ban đầu.**
- Ba preprint năm 2026 ([ChenYeh], [GeorgeSaab], [Keung]) đã đi trước ở phần dễ thấy nhất: đồng nhất thức ridge, quy tắc CV và các cận tổng quát hoá. Reviewer sẽ xem *phương pháp thực hành chính* (CV damping) là của [ChenYeh].
- Phần mới thật sự là phần *chính xác*:
  - luật hữu hạn mẫu;
  - minimax/equalizer và kết luận "damping là cược Bayes";
  - profile S‑transform và trần phổ quát;
  - định luật bậc $1/n$;
  - Stein‑GPTQ.
- Theo các lượt tìm trong phiên này, tôi không thấy những kết quả trên ở đâu. Tuy vậy, lĩnh vực đang chuyển động theo tuần.

**Độ sâu và độ chặt toán học: tốt.**
- Định lý 1–2 và Mệnh đề 5 là đẳng thức hoặc tối ưu chính xác, với chứng minh ngắn và kiểm được.
- Định lý 3 nối GPTQ với xác suất tự do một cách gọn gàng, và cho một hằng số phổ quát dễ nhớ ($\ln2/0.375\approx1.85$ tại $n=2d$).
- Điểm yếu: Định lý 4(d) mới là phác thảo, và Conjecture 1 là câu hỏi thống kê thật sự mở.

**Phản biện dễ đoán.**
1. *"Định lý 1 chỉ là mô men inverse‑Wishart của OLS."* Đáp: phần không tầm thường là cấu trúc $d$ hồi quy lồng nhau dùng chung một thiết kế. Phép phân tích Cholesky cải biên làm các bước độc lập, nhờ đó cả kỳ vọng lẫn minimax đều tách được. Phải viết rõ điều này hơn.
2. *"Giả thiết Gaussian i.i.d. không thực tế."* E2 và E3 xác nhận lo ngại này cho down_proj và cho hằng số $\theta^\star$. Một bài nộp phải có mở rộng sang thiết kế elliptic và mẫu phụ thuộc, hoặc ít nhất một định lý bền vững (robustness).
3. *"Thực nghiệm nhỏ."* Một mô hình MoE 1B, chạy CPU, một bộ dữ liệu. Không đủ cho NeurIPS/ICLR nếu bài định vị là phương pháp.
4. *"Cải thiện thực hành so với [ChenYeh] là bao nhiêu?"* Đó là Stein+CV, với 0–7% sai số lớp trên CV. Mức này có thật nhưng khiêm tốn.

## VIII.3 Xác suất được nhận: ước lượng trung thực

Tôi **không thể** hứa "90% accept". Không nghiên cứu trung thực nào có thể hứa điều đó, và với các preprint đi trước thì càng không. Theo đánh giá chủ quan của tôi:

| Phiên bản | NeurIPS/ICML/ICLR (main track) |
|---|---|
| Như hiện tại (lý thuyết + kiểm tối thiểu) | khoảng 20–30%: borderline, phụ thuộc mạnh vào reviewer |
| + chứng minh Conjecture 1 + viết đầy đủ chứng minh Định lý 4(d) | khoảng 35–45% |
| + mở rộng Định lý 1 sang thiết kế elliptic/phụ thuộc (giải thích E2 và E3) + thực nghiệm lớn (xem dưới) | khoảng 50–60% |

Các mức này là phán đoán, không phải thống kê.

## VIII.4 Việc cần làm để nâng chất lượng (theo thứ tự lợi ích/chi phí)

1. **Chứng minh Conjecture 1** (Stein‑GPTQ trội vô điều kiện). Đây là kết quả thống kê mới tự thân. Hướng tiếp cận: Baranchik với thiết kế ngẫu nhiên, cộng tính độc lập giữa các bước nhờ Bổ đề 2.
2. **Định lý bền vững:** thay (G) bằng thiết kế elliptic có phân phối bán kính tổng quát. Khi đó hệ số $\frac{n-1}{n-1-p}$ trở thành $\mathbb E\operatorname{tr}(\Sigma\hat H^{-1})$, tính được qua phép biến đổi tự do của phân phối bán kính. Bước này có khả năng giải thích sàn của down_proj ở E2.
3. **Luật damping có hiệu chỉnh** $\delta^\star\approx\theta^\star/n_{\rm eff}+\delta_{\rm shift}$, với $n_{\rm eff}$ ước lượng từ tự tương quan token. Sau đó kiểm lại E3.
4. **Thực nghiệm lớn trên GPU** (Kaggle T4/P100 là đủ cho 7–8B ở chế độ layer‑wise):
   - Llama‑3‑8B, Qwen2.5‑7B, cộng một MoE lớn (Qwen‑MoE, Mixtral);
   - 2/3/4 bit, có và không có Hadamard;
   - so GPTQ‑1%, GPTQ‑CV [ChenYeh], Stein+CV;
   - ngân sách calibration 32–1024 chuỗi.
   - **Đã làm một phần:** OLMoE‑1B‑7B (đủ, 3 seed) và Qwen2.5‑7B (1 seed, 7/9 lượt; 2 lượt 4 bit bị bỏ vì hết giờ) trên Kaggle T4, xem E6. Còn thiếu: Llama‑3‑8B, MoE lớn, Hadamard, 2 bit, nhiều seed cho Qwen, chẩn đoán lượt GPTQ‑1% phân kỳ của Qwen.
   - Kiểm giả thuyết B cho kết quả âm Granite@64 (tiêu chí CV theo lớp so với theo khối) và luật căn bậc hai của Hệ quả 6 end‑to‑end: xem `docs/HANDOFF.md` mục 8.
5. **Định vị bài:** "lý thuyết thống kê của calibration trong PTQ", không phải "phương pháp mới". Nếu không làm được (1)–(2), một venue chuyên lý thuyết hoặc tạp chí (TMLR, JMLR) phù hợp hơn và có xác suất cao hơn.

---

# Part IX — References

**Prior art trực tiếp (đã đọc trong phiên này):**
- [ChenYeh] G.-Y. Chen, Y.-F. Yeh. *How Much Should GPTQ Damp? Cross‑Validation over Independent Calibration Units.* Zenodo, doi:10.5281/zenodo.24281200, v9 (2026‑11‑16). Preprint, chưa phản biện.
- [GeorgeSaab] E. George, R. Saab. *Generalization Behavior of OPTQ and the Role of Regularization.* arXiv:2609.31560 (2026).
- [Keung] W.‑Y. Keung, C. Cui, W.‑K. Ma, J. Cid‑Sueiro, H. V. Cheng. *Revisiting Error Feedback for Model Quantization.* arXiv:2610.18139 (2026).
- [AVELIN] Y. Akinin. *Calibration Leakage in a Layer‑Wise Quantization Benchmark.* AVELIN AI technical report (10/2026), https://avelin.ai/lab/calibration-leakage-layer-wise-quantization-benchmark.

**PTQ và quantization (venue như ghi; các mục có dấu * được đối chiếu ở nhánh trước của repo hoặc qua thư mục tham khảo của [ChenYeh]):**
- [GPTQ] E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. *GPTQ.* ICLR 2023. arXiv:2210.17323.
- [QuIP] J. Chee, Y. Cai, V. Kuleshov, C. De Sa. *QuIP: 2‑Bit Quantization of LLMs with Guarantees.* NeurIPS 2023. arXiv:2307.13304.
- [Babai] J. Chen, Y. Shabanzadeh, E. Crnčević, T. Hoefler, D. Alistarh. *The Geometry of LLM Quantization: GPTQ as Babai's Nearest Plane Algorithm.* ICLR 2026*. arXiv:2507.18553.
- [Birnick] J. Birnick. *The Lattice Geometry of Neural Network Quantization.* ICLR 2026*. arXiv:2508.01077.
- [GPTAQ] Y. Li et al. *GPTAQ: Efficient Finetuning‑Free Quantization for Asymmetric Calibration.* ICML 2025, PMLR 267. arXiv:2504.02692.
- [Qronos] S. Zhang, H. Zhang, I. Colbert, R. Saab. *Qronos.* ICLR 2026*. arXiv:2505.11695.
- [MR‑GPTQ] V. Egiazarian et al. *Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization.* ICLR 2026. arXiv:2509.23202.
- [GLoRA] S. Zhang, R. Saab. *GPTQ‑intrinsic LoRA.* arXiv:2606.01412 (2026).
- [MaCa] S. Son, I. Seong, J. Kim, H. Jang, Y. Jeon. *On the Importance of a Multi-Scale Calibration for Quantization.* arXiv:2602.07465, ICASSP 2026. (Chỉ đọc abstract; không trùng kết quả của bài này.)
- [MoEQuant] arXiv:2505.03804 (2025). [EAQuant] arXiv:2506.13329 (2025). Venue chưa đối chiếu.
- [Calib] M. Williams, N. Aletras. *On the Impact of Calibration Data in Post‑training Quantization and Pruning.* arXiv:2311.09755. Venue chưa đối chiếu trong phiên này.
- Bối cảnh (theo nhánh trước của repo)*: SpinQuant (ICLR 2025), HIGGS (NAACL 2025), Scaling Laws for Precision (ICLR 2025), KIVI (ICML 2024), KVQuant (NeurIPS 2024), YAQA (ICML 2026), TurboQuant (ICLR 2026), ConQuR (NeurIPS 2026), QuaRot (arXiv:2404.00456), QuIP# (arXiv:2402.04396), QTIP (arXiv:2406.11235).

**Thống kê, ma trận ngẫu nhiên, xác suất tự do [Đã biết]:**
- [Sch64] L. Schuchman. *Dither signals and their effect on quantization noise.* IEEE Trans. Commun. Technol. (1964).
- [Pou99] M. Pourahmadi. *Joint mean‑covariance models with applications to longitudinal data: unconstrained parameterisation.* Biometrika 86(3) (1999).
- [Mourtada22] J. Mourtada. *Exact minimax risk for linear least squares, and the lower tail of sample covariance matrices.* Ann. Statist. 50(4) (2022).
- [Bar73] A. J. Baranchik. *Inadmissibility of Maximum Likelihood Estimators in Some Multiple Regression Problems with Three or More Independent Variables.* Ann. Statist. 1(2):312–321 (1973). (Chỉ đọc abstract.)
- [JS61] W. James, C. Stein. *Estimation with quadratic loss.* Proc. 4th Berkeley Symp. (1961).
- [KZ07] R. Kan, G. Zhou. *Optimal portfolio choice with parameter uncertainty.* J. Financial Quant. Anal. 42(3) (2007).
- [HMRT22] T. Hastie, A. Montanari, S. Rosset, R. Tibshirani. *Surprises in high‑dimensional ridgeless least squares interpolation.* Ann. Statist. 50(2) (2022).
- [Bach24] F. Bach. *High‑dimensional analysis of double descent for linear regression with random projections.* SIAM J. Math. Data Sci. 6(1) (2024).
- [DW18] E. Dobriban, S. Wager. *High‑dimensional asymptotics of prediction: ridge regression and classification.* Ann. Statist. 46(1) (2018).
- [Patil21] P. Patil, Y. Wei, A. Rinaldo, R. Tibshirani. *Uniform consistency of cross‑validation estimators for high‑dimensional ridge regression.* AISTATS 2021.
- [Atanasov25] A. Atanasov, J. Zavatone‑Veth, C. Pehlevan. *Risk and cross validation in ridge regression with correlated samples.* ICML 2025*. arXiv:2408.04607.
- [LW04] O. Ledoit, M. Wolf. *A well‑conditioned estimator for large‑dimensional covariance matrices.* J. Multivariate Anal. 88(2) (2004).
- [Voi87] D. Voiculescu. *Multiplication of certain non‑commuting random variables.* J. Operator Theory 18 (1987). (S‑transform.)
- [NS96] A. Nica, R. Speicher. *On the multiplication of free N‑tuples of noncommutative random variables.* Amer. J. Math. 118 (1996). (Nén tự do.)
- [HL00] U. Haagerup, F. Larsen. *Brown's spectral distribution measure for R‑diagonal elements in finite von Neumann algebras.* J. Funct. Anal. 176 (2000).
- [GorinSun] V. Gorin, Y. Sun. *Gaussian fluctuations for products of random matrices.* arXiv:1812.06532. Venue chưa đối chiếu.
- [Lévy] Bất đẳng thức tập trung trên mặt cầu; xem R. Vershynin, *High‑Dimensional Probability*, CUP 2018, Ch. 5.
