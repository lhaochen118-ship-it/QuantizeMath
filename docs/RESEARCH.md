# Một phép quay mua được bao nhiêu? Giới hạn chặt kiểu Brascamp–Lieb cho quantization dựa trên phép quay

**Tài liệu nghiên cứu: Mathematical Foundations for Quantization AI.** Repository: `lhaochen118-ship-it/QuantizeMath`, cập nhật 2026‑12‑12.

> **Quy ước trung thực khoa học dùng trong toàn tài liệu**
> - **[Đã chứng minh]**: có chứng minh đầy đủ trong tài liệu này.
> - **[Đã biết]**: kết quả toán học có sẵn, được trích dẫn và không chứng minh lại.
> - **[Mới, cần kiểm tra prior art]**: theo hiểu biết và các lượt tìm kiếm của tôi thì đây là phát biểu mới, nhưng chưa được kiểm chứng tuyệt đối. Đặc biệt, một số preprint 2026 gần nhất tôi mới đọc abstract, chưa đọc toàn văn.
> - **[Conjecture]**: chưa chứng minh. Mọi bằng chứng ủng hộ chỉ là bằng chứng số.
> - **[Đã kiểm số]**: đã kiểm bằng `experiments/rotation_limits.py`; output nằm ở `experiments/rotation_limits_output.txt`.
>
> Trong danh mục tham khảo, mỗi mục được ghi rõ là *published* (venue đã đối chiếu), *venue chưa đối chiếu được* hay *preprint*.

---

## Tóm tắt điều hành (TL;DR)

Phép quay trực giao (Hadamard ngẫu nhiên trong QuIP#/QuaRot, phép quay học được trong SpinQuant/OSTQuant/ConQuR/OptRot, …) là thành phần trung tâm của LLM quantization giai đoạn 2024–2026. Một câu hỏi nền tảng vẫn chưa có lời đáp định lượng: **so với một phép quay ngẫu nhiên, phép quay tốt nhất có thể đem lại tối đa bao nhiêu, và lợi ích đó phụ thuộc vào cấu trúc toán học nào của dữ liệu?** Tài liệu này trả lời câu hỏi đó cho lượng tử hoá đều đối xứng, scale kiểu absmax, có dither, dưới mô hình Gaussian:

1. **Định lý 1 (mù phổ của phép quay Haar) [Đã chứng minh].** Với **mọi** phân phối của $x$, kể cả heavy‑tailed, sai số lượng tử hoá trung bình dưới phép quay Haar ngẫu nhiên bằng *đúng* $\frac{\operatorname{tr}\Sigma}{d}\gamma_d$, trong đó $\gamma_d=\mathbb E\max_{j\le d}g_j^2\approx 2\ln d$. Đại lượng này chỉ phụ thuộc vết của $\Sigma$, nên phép quay ngẫu nhiên xoá sạch mọi cấu trúc phổ.
2. **Định lý 2 (cận dưới Brascamp–Lieb) [Đã chứng minh; phần lõi xác suất là biến thể có trọng số của kết quả cổ điển Ball–Barthe].** Nếu $x\sim\mathcal N(0,\Sigma)$ thì **mọi** phép quay $U$ thoả
$$\mathbb E\|Ux\|_\infty^2\;\ge\;\max_{1\le k\le d}\frac{k\,\lambda_k(\Sigma)}{d}\,\gamma_k .$$
3. **Định lý 3 (khả đạt bằng Eigen‑Block, EBH) [Đã chứng minh].** Cận trên đạt được **chính xác** khi $\Sigma$ có phổ phẳng hạng $r$. Với mô hình spike + bulk, cận đạt được sai khác hằng số.
4. **Hệ quả: định luật lợi ích phép quay.** Lợi ích tối đa của *bất kỳ* phép quay nào, học được hay không, so với phép quay ngẫu nhiên là
$$\mathcal G(\Sigma)\le\hat{\mathcal G}(\Sigma):=\frac{\operatorname{tr}\Sigma\cdot\gamma_d}{\max_k k\lambda_k\gamma_k},\qquad\text{với phổ phẳng hạng }r:\ \mathcal G=\frac{\gamma_d}{\gamma_r}\approx\frac{\ln d}{\ln r}.$$
Đổi sang bit: với $d=4096$, lợi ích tối đa là 0.54 bit khi $r=64$, 0.31 bit khi $r=256$ và 0 bit khi dữ liệu đẳng hướng. Lợi ích chỉ đáng kể (≈1–2 bit) khi năng lượng tập trung vào rất ít hướng, tức đúng chế độ *massive activations*.
5. **Phản ví dụ [Đã chứng minh].** Giả thiết Gaussian là *thiết yếu*. Với dữ liệu "góc hypercube", một phép quay cụ thể thắng phép quay ngẫu nhiên tới hệ số $\gamma_d$. Như vậy mọi lợi ích vượt $\hat{\mathcal G}$ của phép quay học được phải đến từ **tính phi‑Gaussian** của activation, không phải từ phổ. Đây là một dự đoán kiểm chứng được.

Thông điệp khoa học: *giới hạn của "incoherence processing" là thuộc tính của cặp (phổ hiệp phương sai, họ quantizer), không phải của thuật toán tối ưu phép quay.* Muốn vượt giới hạn thì phải đổi quantizer (scale bất đối xứng, cấu trúc group, vector/lattice), hoặc khai thác cấu trúc phi‑Gaussian.

---

# Part I — Research Landscape

## I.1 Bức tranh 2024–2026

| Dòng nghiên cứu | Ý tưởng toán học cốt lõi | Đại diện tiêu biểu (xem I.4) |
|---|---|---|
| Layer‑wise PTQ bậc hai | Tối thiểu hoá $\|(W-\hat W)X\|_F^2$ với Hessian $H=XX^\top$, OBS/Cholesky | GPTQ; GPTQ ≡ Babai nearest plane (ICLR 2026); YAQA với Hessian Kronecker của KL toàn mô hình (ICML 2026) |
| Incoherence processing / phép quay | Đổi cơ sở bằng $U\in O(d)$ để "làm phẳng" vector trước khi làm tròn | QuIP, QuIP#, QTIP, QuaRot, SpinQuant (ICLR 2025), DuQuant, FlatQuant, OSTQuant, OptRot, ConQuR (NeurIPS 2026), PrismQuant (preprint 2026) |
| Smoothing / gauge theo đường chéo | Đối xứng $XW=(XS^{-1})(SW)$ | SmoothQuant, AWQ |
| Vector/lattice/trellis quantization | Mã lattice E8, trellis, nested lattice | QuIP# (E8P), QTIP (TCQ), AQLM; Ordentlich–Polyanskiy |
| Lý thuyết thông tin cho matmul | Hàm rate‑distortion của tích ma trận | Ordentlich & Polyanskiy (arXiv 2410.13780; ISIT 2025), TurboQuant (ICLR 2026) |
| Liên hệ sai số cục bộ với loss toàn cục | Tuyến tính hoá loss theo nhiễu từng lớp | HIGGS "linearity theorem" (NAACL 2025), YAQA |
| KV cache | Key lượng tử theo channel, value theo token; bất biến của softmax | KIVI (ICML 2024), KVQuant (NeurIPS 2024), TurboQuant |
| Hiện tượng học | Massive activations, attention sink | Sun et al. (COLM 2024) |
| Scaling laws cho precision | Độ chính xác thấp làm giảm "số tham số hiệu dụng" | Kumar et al. (ICLR 2025) |

## I.2 Những giới hạn lý thuyết chưa được giải quyết

1. **Không có cận dưới cho bài toán tối ưu phép quay.** QuIP/QuIP# chứng minh *cận trên* cho incoherence sau Hadamard ngẫu nhiên. OptRot (preprint 2025) chứng minh cận trên cho mục tiêu GPTQ theo incoherence. Một preprint 2026 chứng minh RHT Gaussian hoá từng toạ độ với sai số $O(d^{-1/2})$. Theo các lượt tìm kiếm của tôi, chưa có công trình nào trả lời "phép quay *tốt nhất* tốt hơn phép quay ngẫu nhiên bao nhiêu". Cộng đồng ngầm chấp nhận rằng học phép quay luôn có thể cải thiện thêm. SpinQuant báo cáo chênh lệch lớn giữa các phép quay ngẫu nhiên và lợi ích tới ~16 điểm, nhưng đó là số đo end‑to‑end, không tách được phần do phổ và phần do phi‑Gaussian.
2. **Không có lý thuyết về *khi nào* phép quay học được có ích.** Cùng một phương pháp có lúc thắng lớn (LLaMA‑3, Mistral) và có lúc thua: OptRot tự báo cáo rằng ở W4A4 họ thua.
3. **Sai số cục bộ khác sai số toàn cục.** HIGGS và YAQA cho thấy proxy layer‑wise có thể kém, nhưng cấu trúc của khoảng cách giữa hai mục tiêu (kernel của Jacobian về sau, bất biến của softmax và RMSNorm) chưa được khai thác một cách hệ thống.
4. **Thuế absmax.** Scale theo max gây tổn thất $\approx\gamma_d$ so với scale lý tưởng. Mối quan hệ giữa thuế này, kích thước group và phép quay chưa được phát biểu chặt.
5. **Lan truyền sai số theo độ sâu.** Với rounding tất định, sai số tương quan theo dữ liệu, và các định lý kiểu tổng phương sai không còn áp dụng.

## I.3 Câu hỏi khoa học mà các paper chưa trả lời

- **Q1.** $\min_{U\in O(d)}\mathbb E\,\mathrm{MSE}(U)$ là bao nhiêu, xét như một hàm của $\Sigma$? *(Được trả lời ở Part IV cho mô hình Gaussian.)*
- **Q2.** Đại lượng phổ nào quyết định lợi ích của phép quay học được? *(Trả lời: profile $k\lambda_k\gamma_k$, không phải $\lambda_{\max}$ hay kurtosis.)*
- **Q3.** Phần lợi ích *vượt* giới hạn phổ có nguồn gốc gì? *(Trả lời: từ tính phi‑Gaussian, Part VI.)*
- **Q4.** Có tồn tại phép quay cấu trúc, tính được dạng đóng và tối ưu không? *(Trả lời: có, với phổ phẳng và mô hình spike + bulk. Trường hợp tổng quát là conjecture.)*

## I.4 Tài liệu tham khảo, phân loại theo trạng thái phản biện

**Published, venue đã đối chiếu qua trang hội nghị hoặc proceedings:**
- [SpinQuant] Z. Liu et al., *SpinQuant: LLM Quantization with Learned Rotations*, **ICLR 2025**. arXiv:2405.16406.
- [HIGGS] V. Malinovskii et al., *HIGGS: Pushing the Limits of LLM Quantization via the Linearity Theorem*, **NAACL 2025** (Long), pp. 10857–10886. arXiv:2411.17525.
- [Precision] T. Kumar et al., *Scaling Laws for Precision*, **ICLR 2025**. arXiv:2411.04330.
- [KIVI] Z. Liu et al., *KIVI: A Tuning‑Free Asymmetric 2bit Quantization for KV Cache*, **ICML 2024**. arXiv:2402.02750.
- [KVQuant] C. Hooper et al., *KVQuant*, **NeurIPS 2024**. arXiv:2401.18079.
- [Massive] M. Sun, X. Chen, J. Z. Kolter, Z. Liu, *Massive Activations in Large Language Models*, **COLM 2024**. arXiv:2402.17762.
- [Babai] J. Chen et al., *The Geometry of LLM Quantization: GPTQ as Babai's Nearest Plane Algorithm*, **ICLR 2026**. arXiv:2507.18553.
- [YAQA] A. Tseng, Z. Sun, C. De Sa, *Model‑Preserving Adaptive Rounding*, **ICML 2026**, PMLR 306. arXiv:2505.22988.
- [TurboQuant] A. Zandieh et al., *TurboQuant: Online Vector Quantization with Near‑optimal Distortion Rate*, **ICLR 2026**. arXiv:2504.19874.
- [ConQuR] C. Thrash, A. Abbasi, S. Kolouri, *ConQuR: Corner Aligned Activation Quantization via Optimized Rotations*, **NeurIPS 2026** (theo trang poster). arXiv:2605.10793.
- [QuIP] J. Chee et al., *QuIP: 2‑Bit Quantization of LLMs with Guarantees*, NeurIPS 2023. arXiv:2307.13304.
- Kinh điển (venue được biết rộng rãi): GPTQ (Frantar et al., ICLR 2023), SmoothQuant (Xiao et al., ICML 2023), AWQ (Lin et al., MLSys 2024).

**Có trên arXiv; venue được nhắc nhưng tôi chưa đối chiếu được trong phiên này:**
- [QuIP#] Tseng et al., arXiv:2402.04396 (thường được trích là ICML 2024). [QTIP] Tseng et al., arXiv:2406.11235 (thường được trích là NeurIPS 2024). [QuaRot] Ashkboos et al., arXiv:2404.00456 (thường được trích là NeurIPS 2024). [DuQuant] arXiv:2406.01721. [FlatQuant] arXiv:2410.09426. [OSTQuant] (thường được trích là ICLR 2025).
- [OP24] O. Ordentlich, Y. Polyanskiy, *Optimal Quantization for Matrix Multiplication*, arXiv:2410.13780; bản rút gọn ở ISIT 2025.

**Preprint chưa qua phản biện (phần lớn tôi mới đọc abstract):**
- [OptRot] Gadhikar, Grazzi, Hensman, arXiv:2512.24124 (12/2025).
- [PrismQuant] Y. Chen et al., *Optimal Null‑Space Rotations for Grouped Quantizers*, arXiv:2609.32429 (09/2026). **Prior art gần nhất với cơ chế EBH, xem V.5.**
- [RHT‑proof] *Quantizing With Randomized Hadamard Transforms: Efficient Heuristic Now Proven*, arXiv:2605.06014.
- [NucLB] *A Nuclear‑Norm Lower Bound for Dithered Scalar Quantization of Matrix Products*, arXiv:2609.05641. Bài này nằm ở một thiết lập khác: cận dưới cho tích ma trận, trong đó Hadamard tối ưu.
- [OP26] Ordentlich, Polyanskiy, *High‑Rate Quantized Matrix Multiplication*, arXiv:2601.17187. [LoPRo] arXiv:2601.19675. [ThinQuant] arXiv:2609.36120. [Birnick] arXiv:2508.01077.

**Toán học nền [Đã biết]:**
- [Ball89] K. Ball, *Volumes of sections of cubes and related problems*, GAFA Seminar, LNM 1376 (1989). Dạng hình học của bất đẳng thức Brascamp–Lieb.
- [Barthe98] F. Barthe, *On a reverse form of the Brascamp–Lieb inequality*, Invent. Math. 134 (1998).
- [SS95] G. Schechtman, M. Schmuckenschläger, *A concentration inequality for harmonic measures on the sphere*, GAFA Seminar (1995). Hình lập phương cực trị độ đo Gaussian ở vị trí John.
- [Lieb90] E. Lieb, *Gaussian kernels have only Gaussian maximizers*, Invent. Math. 102 (1990).
- [RV13] M. Rudelson, R. Vershynin, *Hanson–Wright inequality and sub‑Gaussian concentration*, Electron. Commun. Probab. 18 (2013).
- [Sch64] L. Schuchman, *Dither signals and their effect on quantization noise*, IEEE Trans. Commun. Technol. (1964).

---

# Part II — Independent Research Directions

Sáu hướng dưới đây xuất phát từ sáu nền tảng toán học khác nhau. Chúng được chọn để nếu một giả thuyết nền sai thì không kéo theo các hướng còn lại.

### Hướng A: Giới hạn của phép quay (hình học lồi, xác suất cao chiều) ⟶ **được chọn**
- **Vấn đề.** Phép quay tối ưu tốt hơn phép quay ngẫu nhiên bao nhiêu?
- **Bản chất toán học.** $\mathrm{MSE}\propto\mathbb E\|Ux\|_\infty^2$ là kỳ vọng sup của một quá trình Gaussian chỉ số hoá bởi các hàng của $U$. Tối ưu phép quay chính là tối thiểu hoá "mean width" của một đa diện đối xứng sinh bởi một *tight frame*.
- **Giả thuyết.** Lợi ích bị chặn bởi một hàm của phổ, cỡ $\ln d/\ln r$.
- **Công cụ.** Brascamp–Lieb (dạng Ball), Jensen cho một hàm lõm mới, bất biến Haar, Hanson–Wright.
- **Khả năng chứng minh.** Cao. Toàn bộ đã được chứng minh ở Part IV.
- **Prior art.** Có cận trên (QuIP#, OptRot, RHT‑proof). Theo tìm kiếm của tôi thì chưa có cận dưới cho phép quay tối ưu. Cơ chế EBH gần với PrismQuant.
- **Tiềm năng.** Cao về lý thuyết: đây là một "no‑free‑lunch" sắc nét, dự đoán được per‑layer.

### Hướng B: Hình học thương của softmax cho KV cache (lý thuyết nhiễu loạn)
- **Mệnh đề B.1 [Đã chứng minh, ngắn].** Với $o=\sum_ip_iv_i$, $p=\mathrm{softmax}(\ell)$ và nhiễu logit $\delta$, khai triển bậc nhất cho $\Delta o=\sum_ip_i\delta_i(v_i-\bar o)$ với $\bar o=o$.
  *Chứng minh:* $dp_i=p_i(\delta_i-\sum_jp_j\delta_j)$, do đó $do=\sum_ip_i\delta_iv_i-(\sum_jp_j\delta_j)\bar o=\sum_ip_i\delta_i(v_i-\bar o)$. ∎
  Nếu $\delta_i$ độc lập, trung bình 0 và có phương sai $\sigma_i^2$ (chẳng hạn khi dùng dither) thì $\mathbb E\|\Delta o\|^2=\sum_ip_i^2\sigma_i^2\|v_i-\bar o\|^2$. Hệ quả: (i) mọi nhiễu key dạng $\Delta k_i\equiv c$ đều *miễn phí* một cách chính xác; (ii) "tầm quan trọng" của một token tỉ lệ với $p_i^2$, nên sai số giảm theo $1/N_{\text{eff}}$ khi attention lan toả, và attention sink cần độ chính xác cao.
- **Prior art.** Smooth‑K của SageAttention khai thác (i). Các phương pháp dựa trên saliency của attention như ZipCache khai thác (ii) theo kinh nghiệm. **Tính mới: trung bình thấp.**

### Hướng C: Lý thuyết gauge của quantization (nhóm Lie, đại số)
- Mạng có các nhóm đối xứng liên tục: $\mathrm{diag}$‑scaling giữa các lớp tuyến tính, $O(d)$ trên residual stream nhờ RMSNorm, $GL(d_h)$ cho cặp Q‑K và V‑O. Lưới lượng tử hoá phá vỡ các đối xứng này, nên SmoothQuant, AWQ, QuaRot và FlatQuant đều là các cách "gauge fixing". Giả thuyết: sai số tối ưu trên quỹ đạo có dạng đóng với nhóm chéo, và SmoothQuant $\alpha=1/2$ tối ưu dưới mô hình high‑rate với scale absmax.
- Phép đếm chiều cho thấy phần "lãng phí rate" do dư thừa gauge chỉ cỡ $d_h/(2d)\approx1\%$ đối với V‑O. **Tiềm năng thực tiễn thấp.** Phần tiềm năng còn lại là khung thống nhất. Hướng A thực chất là một trường hợp con sắc nét của hướng này: gauge $O(d)$.

### Hướng D: Lan truyền sai số theo độ sâu (lý thuyết toán tử, điều khiển)
- Với dither, nhiễu các lớp độc lập nên $\mathbb E\|e_L\|^2=\sum_l\operatorname{tr}(J_l\Sigma_lJ_l^\top)$, cộng tính và tăng tuyến tính theo độ sâu. Với rounding tất định, sai số có thể cộng hưởng tới $O(L^2)$. Giả thuyết: dither là cơ chế *tuyến tính hoá* tích luỹ sai số, có thể đánh đổi bằng một lượng bit cố định.
- **Prior art dày đặc:** HIGGS, YAQA, GPTAQ, QEP, Qronos. **Tính mới: trung bình thấp.**

### Hướng E: Thuế absmax và lý thuyết rate‑distortion (lý thuyết thông tin)
- Đặt quantizer đều với scale absmax cạnh giới hạn Shannon $D(R)=\sigma^22^{-2R}$. Tổn thất là $\approx\frac12\log_2\gamma_d$ bit cộng hằng số. Lượng này phụ thuộc $d$, trong khi tổn thất của clipping tối ưu không phụ thuộc $d$.
- **Prior art:** Ordentlich–Polyanskiy và TurboQuant đã cho các cận gần tối ưu. **Tính mới: thấp.** Hướng A tận dụng $\gamma_d$ từ đây.

### Hướng F: Lattice, Babai và hình học GPTQ (coding theory)
- Hướng này đã được khai thác mạnh: Babai (ICLR 2026), Birnick 2025, QuIP#, QTIP. **Tính mới: thấp.**

### Bảng đánh giá (thang 1–5; tự đánh giá, có thể sai)

| Tiêu chí | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| Mathematical Novelty | 4 | 2 | 3 | 2 | 2 | 1 |
| Theoretical Rigor (khả thi) | 5 | 4 | 3 | 3 | 4 | 4 |
| Scientific Novelty vs prior art | 4 | 2 | 3 | 2 | 2 | 1 |
| Problem Significance | 4 | 4 | 3 | 4 | 3 | 3 |
| Practical Relevance | 4 | 4 | 3 | 4 | 3 | 4 |
| Generality | 3 | 3 | 4 | 4 | 4 | 3 |
| Proof Feasibility | 5 | 5 | 3 | 3 | 4 | 4 |
| Publication Potential | 4 | 2 | 3 | 2 | 2 | 1 |

---

# Part III — Selected Research Direction

**Lý do chọn A.** (1) Đây là câu hỏi nền tảng mà cả một dòng phương pháp (SpinQuant, OSTQuant, DuQuant, FlatQuant, OptRot, ConQuR, PrismQuant, ThinQuant…) phụ thuộc vào, nhưng chưa ai trả lời. (2) Hướng này cho phép đi theo đúng trình tự *định lý → cơ chế* mà không cần benchmark. (3) Kết quả có dạng "no‑free‑lunch" có thể kiểm sai được.

**Research gap.** Đã có cận trên cho incoherence của các phép quay cụ thể, nhưng chưa có cận dưới cho phép quay *tối ưu*, và chưa có đại lượng nào của dữ liệu dự đoán được lợi ích của việc học phép quay.

**Research question.** Cho $x$ là một activation hoặc một hàng trọng số, với hiệp phương sai $\Sigma$, và một quantizer đều đối xứng scale absmax. Hãy tính $\inf_{U\in O(d)}\mathbb E\,\|Q(Ux)-Ux\|^2$, và so sánh với phép quay ngẫu nhiên.

**Core hypothesis** (sau khi chứng minh thì đã trở thành định lý). Với $x$ Gaussian, $\inf_U$ được kẹp giữa hai đại lượng phổ, và tỉ số giữa phép quay ngẫu nhiên và phép quay tối ưu không vượt $\hat{\mathcal G}(\Sigma)$. Trong trường hợp phổ phẳng, tỉ số này bằng đúng $\gamma_d/\gamma_r$.

**Expected contributions.**
1. Định lý bất biến Haar: phép quay ngẫu nhiên mù phổ một cách chính xác và không phụ thuộc phân phối.
2. Cận dưới sắc nét cho mọi phép quay, dựa trên Brascamp–Lieb có trọng số và một bổ đề lõm mới.
3. Phép quay Eigen‑Block (EBH) đạt cận, cho thấy cận dưới là tối ưu.
4. "Định luật lợi ích phép quay" quy đổi ra bit, kèm một chẩn đoán $\hat{\mathcal G}(\Sigma_\ell)$ tính được cho từng lớp.
5. Phân tách nguồn lợi ích thành phần do phổ và phần do phi‑Gaussian, kèm phản ví dụ.

---

# Part IV — Mathematical Foundations

## IV.1 Định nghĩa và giả thiết

- $x\in\mathbb R^d$ là vector ngẫu nhiên (một token activation hoặc một hàng trọng số), $\mathbb E\|x\|^2<\infty$, $\Sigma=\mathbb E xx^\top$ có các trị riêng $\lambda_1\ge\dots\ge\lambda_d\ge0$.
- $U\in O(d)$ và $y=Ux$.
- **Quantizer (Q).** Đối xứng $b$ bit, $L=2^{b-1}-1$, scale $s(y)=\|y\|_\infty/L$, có dither trừ (subtractive dither): $Q(y)_j=s\,(\operatorname{round}(y_j/s+u_j)-u_j)$ với $u\sim\mathrm{Unif}[-\tfrac12,\tfrac12]^d$ độc lập. Ta khôi phục $\hat x=U^\top Q(Ux)$.
- $D(U)=\mathbb E\|\hat x-x\|^2$ và $M(U)=\mathbb E\|Ux\|_\infty^2$.
- $g\sim\mathcal N(0,I)$, $F(s)=\mathbb P(|g_1|\le s)=2\Phi(s)-1$, và $\gamma_k=\mathbb E\max_{j\le k}g_j^2$, với $\gamma_1=1$ và $\gamma_k=2\ln k\,(1+o(1))$. Bảng giá trị: $\gamma_{16}=4.55$, $\gamma_{64}=6.91$, $\gamma_{128}=8.15$, $\gamma_{256}=9.40$, $\gamma_{1024}=11.96$, $\gamma_{4096}=14.55$, $\gamma_{8192}=15.86$ [Đã kiểm số, C1].
- **Giả thiết (G)** cho Định lý 2–3: $x\sim\mathcal N(0,\Sigma)$. Mục VI.2 mở rộng sang hỗn hợp tỉ lệ Gaussian.

## IV.2 Các bổ đề

**Bổ đề 1 (đồng nhất thức dither) [Đã chứng minh; lõi là Schuchman 1964].** $D(U)=\dfrac{d}{12L^2}\,M(U)$.

*Chứng minh.* Cố định $y$, đặt $v=y_j/s$. Sai số là $e_j=s\,[\operatorname{round}(v+u_j)-(v+u_j)]$. Với $u_j$ đều trên một chu kỳ, $\operatorname{round}(v+u_j)-(v+u_j)$ có phân phối $\mathrm{Unif}[-\frac12,\frac12]$ với mọi $v$ cố định [Sch64]. Do đó $\mathbb E[e_j^2\mid y]=s^2/12$. Lấy tổng theo $j$, sau đó lấy kỳ vọng theo $y$, và dùng tính bảo toàn chuẩn $\|U^\top e\|=\|e\|$. ∎

*Hệ quả 1′ (mức output của một lớp tuyến tính).* Xét $z=Wx$ với activation được lượng tử hoá trong cơ sở đã quay, tức $\hat z=WU^\top Q(Ux)$. Khi đó $\mathbb E\|\hat z-z\|^2=\frac{\|W\|_F^2}{12L^2}M(U)$.
*Chứng minh.* Theo Bổ đề 1, điều kiện theo $y$ thì $e$ có trung bình 0 và hiệp phương sai $\frac{s^2}{12}I$. Do đó $\mathbb E\|WU^\top e\|^2=\frac{\mathbb E s^2}{12}\operatorname{tr}(WU^\top UW^\top)$. ∎
Như vậy $M(U)$ là đại lượng đúng cần tối ưu, kể cả ở mức output của lớp.

**Bổ đề 2 (đơn điệu dưới nhiễu đối xứng) [Đã chứng minh].** Giả sử $A$ và $W$ độc lập, $W\overset d=-W$, và $f$ lồi. Khi đó $\mathbb Ef(A+W)\ge\mathbb Ef(A)$.
*Chứng minh.* Điều kiện theo $A=a$: $\mathbb Ef(a+W)=\mathbb E\frac{f(a+W)+f(a-W)}2\ge f(a)$. ∎ Ta áp dụng với $f=\|\cdot\|_\infty^2$, hoặc với $f=\psi(\|\cdot\|_\infty)$ trong đó $\psi$ lồi và không giảm.

**Bổ đề 3 (cận trên cho max Gaussian) [Đã chứng minh; kỹ thuật chuẩn].** Giả sử $y$ là Gaussian tâm 0, với tương quan bất kỳ, và $\max_j\mathrm{Var}(y_j)\le m$. Khi đó $\mathbb E\max_jy_j^2\le m\,\varphi(d)$, với $\varphi(d)=\inf_{u\in(0,1)}\frac2u\big(\ln d-\frac12\ln(1-u)\big)$.
*Chứng minh.* Với $0<t<1/(2m)$, Jensen cho $e^{t\mathbb E\max y_j^2}\le\sum_j\mathbb Ee^{ty_j^2}=\sum_j(1-2t\mathrm{Var}\,y_j)^{-1/2}\le d(1-2tm)^{-1/2}$. Lấy logarit rồi đặt $u=2tm$. ∎ Một số giá trị: $\varphi(4096)=20.7$, so với $\gamma_{4096}=14.6$.

**Bổ đề 4 (Brascamp–Lieb dạng hình học) [Đã biết: Ball89, Barthe98].** Giả sử $v_1,\dots,v_m\in S^{k-1}$, $c_j>0$ và $\sum_jc_jv_jv_j^\top=I_k$. Khi đó với mọi $f_j\ge0$ khả tích:
$$\int_{\mathbb R^k}\prod_jf_j(\langle v_j,z\rangle)^{c_j}\,dz\le\prod_j\Big(\int_{\mathbb R}f_j\Big)^{c_j}.$$

**Bổ đề 5 (một hàm lõm) [Mới, đã chứng minh; Đã kiểm số C0].** Với mọi $t>0$, hàm $G_t(c)=c\ln F(t/\sqrt c)$, mở rộng bởi $G_t(0)=0$, lõm trên $[0,\infty)$.
*Chứng minh.* Đặt $h=\ln F$ và $s=tc^{-1/2}$, khi đó $ds/dc=-s/(2c)$. Ta có $G'=h(s)-\frac s2h'(s)$ và
$G''=-\frac{s}{4c}\,[h'(s)-sh''(s)]$.
Vì $F'=2\phi$ và $F''=-sF'$ nên $h''=-sh'-h'^2$. Do đó $h'-sh''=h'(1+s^2+sh')>0$ vì $h'>0$ và $s>0$. Suy ra $G''<0$ trên $(0,\infty)$. Ngoài ra $G_t$ liên tục tại $0$ vì $F(s)\to1$ khi $s\to\infty$. ∎

## IV.3 Các định lý chính

### Định lý 1 (mù phổ của phép quay Haar) [Mới, cần kiểm tra prior art; Đã chứng minh; Đã kiểm số C3]
Giả sử $U\sim\mathrm{Haar}(O(d))$ độc lập với $x$, và $x$ có phân phối **bất kỳ** với $\mathbb E\|x\|^2<\infty$. Khi đó
$$\mathbb E_{U,x}\|Ux\|_\infty^2=\frac{\operatorname{tr}\Sigma}{d}\,\gamma_d .$$
*Chứng minh.* Với $x\neq0$, tính bất biến Haar cho $\theta:=Ux/\|x\|\sim\mathrm{Unif}(S^{d-1})$, độc lập với $x$. Vì vậy $\mathbb E\|Ux\|_\infty^2=\mathbb E\|x\|^2\cdot\mathbb E\|\theta\|_\infty^2$. Với $g\sim\mathcal N(0,I_d)$ ta có $g=\|g\|\theta$, trong đó $\|g\|$ độc lập với $\theta$. Do đó $\gamma_d=\mathbb E\|g\|^2\,\mathbb E\|\theta\|_\infty^2=d\,\mathbb E\|\theta\|_\infty^2$. ∎

*Ý nghĩa.* Theo trung bình, phép quay ngẫu nhiên không "thấy" outlier, spike hay hạng thấp. Nó luôn trả đúng thuế $\gamma_d\approx2\ln d$.

### Định lý 2 (cận dưới Brascamp–Lieb cho mọi phép quay) [Mới, cần kiểm tra prior art; Đã chứng minh; Đã kiểm số C0b, C4, C9]
Giả sử (G) đúng. Với mọi $U\in O(d)$ và mọi $k\in\{1,\dots,d\}$:

(a) Gọi $x'\sim\mathcal N(0,\lambda_kV_kV_k^\top)$, trong đó $V_k$ gồm $k$ vector riêng đầu. Khi đó với mọi $t\ge0$:
$$\mathbb P(\|Ux'\|_\infty\le t)\le\mathbb P\Big(\sqrt{k\lambda_k/d}\;\|g_{(k)}\|_\infty\le t\Big),\qquad g_{(k)}\sim\mathcal N(0,I_k).$$
(b) Với mọi $\psi$ lồi, không giảm trên $[0,\infty)$:
$\mathbb E\psi(\|Ux\|_\infty)\ge\mathbb E\psi\big(\sqrt{k\lambda_k/d}\,\|g_{(k)}\|_\infty\big)$. Đặc biệt
$$M(U)\ \ge\ \max_{1\le k\le d}\frac{k\lambda_k}{d}\,\gamma_k .$$

*Chứng minh.* (a) Viết $x'=\sqrt{\lambda_k}V_kz$ với $z\sim\mathcal N(0,I_k)$. Đặt $B=UV_k\in\mathbb R^{d\times k}$, khi đó $B^\top B=I_k$. Gọi các hàng của $B$ là $b_j$, ta có $\sum_jb_jb_j^\top=I_k$. Với $J=\{j:b_j\ne0\}$, đặt $c_j=\|b_j\|^2$ và $v_j=b_j/\|b_j\|$. Khi đó $\sum_{j\in J}c_jv_jv_j^\top=I_k$ và $\sum_jc_j=k$.
Áp dụng Bổ đề 4 với $f_j(s)=\mathbf 1\{|s|\le\tau/\sqrt{c_j}\}\,\phi(s)$, trong đó $\phi$ là mật độ chuẩn. Do $\sum c_j\langle v_j,z\rangle^2=\|z\|^2$,
$$\prod_jf_j(\langle v_j,z\rangle)^{c_j}=\mathbf 1\{\forall j:|\langle b_j,z\rangle|\le\tau\}\,(2\pi)^{-k/2}e^{-\|z\|^2/2}.$$
Vì vậy vế trái của Bổ đề 4 bằng $\mathbb P(\|Bz\|_\infty\le\tau)$, còn vế phải bằng $\prod_jF(\tau/\sqrt{c_j})^{c_j}=\exp\sum_{j=1}^dG_\tau(c_j)$, trong đó $c_j=0$ với $j\notin J$.
Theo Bổ đề 5 và Jensen, với $d$ số hạng có trung bình $k/d$: $\sum_jG_\tau(c_j)\le dG_\tau(k/d)=k\ln F(\tau\sqrt{d/k})$. Suy ra $\mathbb P(\|Bz\|_\infty\le\tau)\le F(\tau\sqrt{d/k})^k=\mathbb P(\|g_{(k)}\|_\infty\le\tau\sqrt{d/k})$. Thay $\tau=t/\sqrt{\lambda_k}$.

(b) Ta có $\Sigma-\lambda_kV_kV_k^\top\succeq0$, vì các trị riêng của nó là $\lambda_i-\lambda_k\ge0$ với $i\le k$ và $\lambda_i$ với $i>k$. Do đó $x\overset d=x'+x''$ với $x''$ Gaussian độc lập và đối xứng. Bổ đề 2 cho $\mathbb E\psi(\|Ux\|_\infty)\ge\mathbb E\psi(\|Ux'\|_\infty)$. Từ (a), $\|Ux'\|_\infty$ trội ngẫu nhiên so với $\sqrt{k\lambda_k/d}\,\|g_{(k)}\|_\infty$, mà $\psi$ không giảm, nên ta có điều phải chứng minh. ∎

*Ghi chú về tính mới.* Trường hợp trọng số bằng nhau ($c_j$ hằng) chính là kết quả cổ điển: hình lập phương cực đại độ đo Gaussian trong các thể lồi ở vị trí John [SS95, Barthe98]. Phần mới gồm (i) xử lý trọng số $c_j$ bất kỳ và $d>k$ hàng thông qua Bổ đề 5, (ii) phép rút gọn phổ qua Bổ đề 2, và (iii) cách diễn giải cho quantization.

### Định lý 3 (khả đạt: phép quay Eigen‑Block) [Đã chứng minh; Đã kiểm số C4, C5, C8]
Cố định $k<d$ và đặt $\Lambda_k=\sum_{i\le k}\lambda_i$. Chọn kích thước khối $m_i=1+\lfloor\lambda_i(d-k)/\Lambda_k\rfloor$ cho $i\le k$. Vì $\sum_im_i\le d$, ta cộng phần dư vào $m_1$ để $\sum m_i=d$. Gọi $B\in\mathbb R^{d\times k}$ là ma trận có cột $i$ bằng $m_i^{-1/2}\mathbf 1_{\text{khối }i}$ (các khối rời nhau). Gọi $U_{\rm EBH}$ là *bất kỳ* ma trận trực giao nào thoả $U_{\rm EBH}V_k=B$; ma trận như vậy tồn tại vì cả $V_k$ và $B$ đều có cột trực chuẩn. Khi đó với mọi $\varepsilon>0$, dưới (G):
$$M(U_{\rm EBH})\le(1+\varepsilon)\frac{\Lambda_k}{d-k}\gamma_k+(1+\varepsilon^{-1})\lambda_{k+1}\varphi(d).$$
Nếu $\Sigma=\lambda P_r$ là phổ phẳng hạng $r$ và $r\mid d$, ta lấy $k=r$ và $m_i=d/r$. Khi đó $M(U_{\rm EBH})=\frac{r\lambda}{d}\gamma_r$, **bằng đúng cận dưới của Định lý 2**. Vì vậy EBH là tối ưu, và $\min_UM(U)=\frac{\operatorname{tr}\Sigma}{d}\gamma_r$.

*Chứng minh.* Phân tích $x=V_k\Lambda^{1/2}z+x_{\rm rest}$, hai thành phần độc lập, trong đó $\mathrm{Cov}(x_{\rm rest})\preceq\lambda_{k+1}I$ trên phần bù.
Thành phần thứ nhất: $UV_k\Lambda^{1/2}z=B\Lambda^{1/2}z$ có toạ độ thuộc khối $i$ bằng $\pm\sqrt{\lambda_i/m_i}\,z_i$. Vì $m_i>\lambda_i(d-k)/\Lambda_k$ nên $\lambda_i/m_i<\Lambda_k/(d-k)$, do đó $\mathbb E\|\cdot\|_\infty^2\le\frac{\Lambda_k}{d-k}\gamma_k$.
Thành phần thứ hai là Gaussian với mỗi toạ độ có phương sai $\le\lambda_{k+1}$, vì $U\,\mathrm{Cov}\,U^\top\preceq\lambda_{k+1}I$. Bổ đề 3 cho $\mathbb E\|\cdot\|_\infty^2\le\lambda_{k+1}\varphi(d)$.
Cuối cùng dùng $\|a+b\|_\infty^2\le(1+\varepsilon)\|a\|_\infty^2+(1+\varepsilon^{-1})\|b\|_\infty^2$.
Trong trường hợp phổ phẳng, $x_{\rm rest}=0$ và $\|Ux\|_\infty^2=\frac{\lambda r}{d}\|z\|_\infty^2$ đúng một cách chính xác. ∎

### Hệ quả 1 (định luật lợi ích phép quay) [Đã chứng minh]
Đặt $\mathcal G(\Sigma)=\dfrac{\mathbb E_{U\sim\rm Haar}M(U)}{\inf_UM(U)}$. Dưới (G),
$$1\le\mathcal G(\Sigma)\le\hat{\mathcal G}(\Sigma)=\frac{\operatorname{tr}\Sigma\;\gamma_d}{\max_kk\lambda_k\gamma_k}.$$
Với phổ phẳng hạng $r$ và $r\mid d$, $\mathcal G=\gamma_d/\gamma_r$ đúng một cách chính xác. Vì $D\propto L^{-2}\approx4^{-(b-1)}$, lợi ích quy ra bit là $\Delta b=\frac12\log_2\mathcal G$.

| $d$ | $r=2$ | $r=16$ | $r=64$ | $r=256$ | $r=d$ |
|---|---|---|---|---|---|
| 1024 | 1.43 bit | 0.70 | 0.40 | 0.17 | 0 |
| 4096 | 1.58 | 0.84 | 0.54 | 0.31 | 0 |
| 8192 | 1.64 | 0.90 | 0.60 | 0.38 | 0 |

*Chứng minh.* Định lý 1 cho tử số, Định lý 2 cho cận dưới của mẫu số, Định lý 3 cho trường hợp đạt dấu bằng. ∎

**Hệ quả 2 (dữ liệu đẳng hướng).** Nếu $\Sigma=\sigma^2I$ thì mọi phép quay cho cùng một giá trị $M(U)=\sigma^2\gamma_d$. *(Điều này hiển nhiên vì $Ux\overset d=x$. Định lý 2 với $k=d$ tái tạo đúng giá trị này, cho thấy cận dưới sắc nét ở cả hai đầu của phổ.)*

**Hệ quả 3 (group quantization) [Đã chứng minh; Đã kiểm số C6].** Với các group liên tiếp kích thước $g$, mỗi group có scale riêng: $D_g(U)=\frac1{12L^2}\sum_G g\,\mathbb E\max_{j\in G}y_j^2$. Khi đó (i) $\mathbb E_{\rm Haar}D_g=\frac{\mathbb E\|x\|^2}{12L^2}\gamma_g$, với chứng minh giống Định lý 1 vì $\mathbb E\max_{j\in G}\theta_j^2=\gamma_g/d$; (ii) mọi $U$ đều thoả $D_g(U)\ge\frac{\mathbb E\|x\|^2}{12L^2}$, vì $g\max_{G}y_j^2\ge\sum_{j\in G}y_j^2$. Do đó lợi ích của phép quay trên phép quay ngẫu nhiên không vượt $\frac12\log_2\gamma_g$ bit: 1.26 bit với $g=32$ và 1.51 bit với $g=128$. Giới hạn này đúng với mọi phân phối, kể cả phi‑Gaussian.

### Mệnh đề 4 (Hadamard ngẫu nhiên xấp xỉ Haar) [Đã chứng minh với hằng số tuyệt đối không tường minh]
Xét $U=HD$, trong đó $H$ là Hadamard chuẩn hoá và $D=\mathrm{diag}(\epsilon)$ với $\epsilon$ là vector Rademacher. Dưới (G), với xác suất $\ge1-\eta$ theo $\epsilon$:
$$M(HD)\le\frac{\operatorname{tr}\Sigma}{d}\,\varphi(d)\Big[1+K\Big(\sqrt{\tfrac{\ln(2d/\eta)}{r_{\rm eff}}}+\tfrac{\ln(2d/\eta)}{r_s}\Big)\Big],$$
với $r_{\rm eff}=(\operatorname{tr}\Sigma)^2/\|\Sigma\|_F^2$ và $r_s=\operatorname{tr}\Sigma/\|\Sigma\|$.
*Chứng minh.* Ta có $C_{jj}=(U\Sigma U^\top)_{jj}=\frac1d\epsilon^\top A_j\epsilon$ với $A_j=\mathrm{diag}(h_j)\Sigma\,\mathrm{diag}(h_j)$, trong đó $h_j\in\{\pm1\}^d$. Do đó $\operatorname{tr}A_j=\operatorname{tr}\Sigma$, $\|A_j\|_F=\|\Sigma\|_F$ và $\|A_j\|=\|\Sigma\|$. Áp dụng Hanson–Wright [RV13] rồi union bound trên $d$ hàng để chặn $\max_jC_{jj}$, sau đó dùng Bổ đề 3. ∎

## IV.4 Phản ví dụ (khi bỏ giả thiết)

- **CE1. Bỏ tính Gaussian thì Định lý 2 sai. [Đã chứng minh; Đã kiểm số C7]** Lấy $x=H^\top s$ với $s$ Rademacher. Khi đó $\Sigma=I$, nên Định lý 2 sẽ đòi $M\ge\gamma_d$ ($=9.40$ với $d=256$). Tuy nhiên $U=H$ cho $Ux=s$ và $\|Ux\|_\infty^2\equiv1$. Như vậy với dữ liệu phi‑Gaussian có "cấu trúc góc", một phép quay có thể thắng phép quay ngẫu nhiên tới hệ số $\gamma_d$.
- **CE2. Bỏ dither thì Bổ đề 1 chỉ còn là xấp xỉ.** Dữ liệu nằm đúng trên lưới cho sai số 0. Thực nghiệm C2 cho tỉ số MSE tất định / MSE dự đoán bằng 0.81 ở 3 bit, 0.96 ở 4 bit và 0.99 ở 8 bit. Nói cách khác, rounding tất định *tốt hơn* một chút ở bit thấp, một phần vì toạ độ đạt max được lượng tử hoá chính xác.
- **CE3. Phổ không đều thì cận dưới không chặt.** Với spike $(40,30,20,10)$ cộng bulk, cận dưới là 1.97 trong khi tối ưu số là 5.37 (C4). Cận $\max_kk\lambda_k\gamma_k/d$ chỉ dùng được một "mức" phổ. Xem Conjecture 1.

---

# Part V — Proposed Mathematical Mechanism

## V.1 Lý thuyết đã khám phá được gì

Bài toán "chọn phép quay" tương đương với bài toán **tối thiểu hoá độ rộng Gaussian của đa diện $\mathrm{conv}(\pm b_j)$ sinh bởi một tight frame**. Bất đẳng thức Brascamp–Lieb cho thấy *đa diện chéo (cross‑polytope) được căn theo phổ là tối ưu*, và mức tối ưu được quyết định bởi **profile phổ** $k\mapsto k\lambda_k\gamma_k$. Profile này là một đại lượng mới. Nó không phải kurtosis, không phải $\lambda_{\max}/\bar\lambda$, và cũng không phải incoherence.

## V.2 Cơ chế 1: chẩn đoán "ngân sách phép quay" cho từng lớp

Với mỗi điểm lượng tử hoá $\ell$ (đầu vào của các projection, KV, và tương tự), ước lượng $\Sigma_\ell$ từ dữ liệu calibration rồi tính
$$\hat{\mathcal G}_\ell=\frac{\operatorname{tr}\Sigma_\ell\,\gamma_d}{\max_kk\lambda_k\gamma_k}\quad\text{và}\quad\hat{\mathcal G}^{(g)}_\ell\le\gamma_g\ \text{(khi dùng group)}.$$
**Quy tắc suy ra từ định lý.** Nếu $\frac12\log_2\hat{\mathcal G}_\ell<\beta$, chẳng hạn $\beta=0.1$ bit, thì **không cần học phép quay** cho lớp đó, vì Hadamard ngẫu nhiên đã gần tối ưu (Mệnh đề 4). Ngân sách tối ưu hoá chỉ nên dành cho các lớp có $\hat{\mathcal G}_\ell$ lớn. Nếu phương pháp học được vượt $\hat{\mathcal G}_\ell$ ở một lớp, thì lớp đó *phải* phi‑Gaussian (theo CE1). Ta có thể kiểm tra trực tiếp điều này bằng các test Gaussianity sau phép quay.

## V.3 Cơ chế 2: phép quay Eigen‑Block (EBH), dạng đóng và không cần gradient

```
Input : calibration covariance Σ (d×d), spike count k (chosen by the rule below)
1. (λ, V) ← eigh(Σ), sorted in decreasing order; V_k ← top-k eigenvectors
2. Λ_k ← Σ_{i≤k} λ_i ;  m_i ← 1 + floor(λ_i (d−k)/Λ_k) ;  m_1 += d − Σ m_i
3. B ← [m_1^{-1/2} 1_{block 1}, …, m_k^{-1/2} 1_{block k}]          # d×k, disjoint blocks
4. Build an orthogonal W with W V_k = B:
     W ← product of ≤ 2k Householder reflections (QR / compact-WY of [V_k, B])
5. Optional: compose on the complement with a random Hadamard, U = W' (HD on B^⊥),
   so the bulk is incoherent as well (Proposition 4)
6. Choose k* = argmin_k  (Λ_k/(d−k)) γ_k + λ_{k+1} φ(d)              # upper bound of Theorem 3
Output: U_EBH
```

**Độ phức tạp.** Offline: $O(d^3)$ cho phân rã riêng, làm một lần cho mỗi lớp. Online: áp dụng $k$ phép phản xạ Householder tốn $O(kd)$ mỗi token, cộng $O(d\log d)$ nếu dùng thêm Hadamard. Bộ nhớ: $O(kd)$. Với $k\ll d/\log d$, chi phí tương đương QuaRot.

**Tại sao về lý thuyết thì tốt hơn.** Theo Định lý 3, khi phổ phẳng hạng $r$ thì EBH đạt *chính xác* cận dưới của mọi phép quay, trong khi Hadamard và Haar trả $\gamma_d$. Trong mô hình massive activations (C8, $d=1024$, 4 spike), lợi ích tăng từ 0 bit khi năng lượng spike/bulk $\rho\le0.1$ lên 0.59 bit ($\rho=10$) và 1.07 bit ($\rho=1000$), tiến dần tới giới hạn $\frac12\log_2(\gamma_d/\gamma_4)=1.14$ bit.

**Khi nào thất bại.** (i) Dữ liệu phi‑Gaussian có cấu trúc góc: khi đó phép quay học được có thể vượt EBH. (ii) Hiệp phương sai trôi giữa calibration và triển khai. (iii) Phép quay dùng chung cho weight và activation: EBH tối ưu phía activation nhưng có thể làm hỏng incoherence của trọng số. Đây chính là trade‑off mà OptRot quan sát được ở W4A4. (iv) Mục tiêu MSE không trùng với loss của tác vụ.

## V.4 Cơ chế 3 (hệ quả): phá giới hạn bằng cách đổi quantizer, không phải đổi phép quay

Định lý 2 là giới hạn cho cặp (phép quay, *absmax đối xứng*). EBH đưa mỗi spike về một vector **hằng theo khối**. Nếu dùng **group bất đối xứng (min‑max) có group trùng với khối**, thành phần hằng theo khối sẽ bị offset (zero‑point) hấp thụ hoàn toàn, nên sai số do spike bằng 0, vượt hẳn giới hạn $\gamma_k$. Lý thuyết này vì vậy **giải thích** tại sao cách căn không gian riêng với không gian hằng theo group (PrismQuant) lại hiệu quả. Đồng thời nó tách bạch hai nguồn lợi ích: phép quay chỉ cho tối đa $\frac12\log_2\hat{\mathcal G}$ bit, phần còn lại đến từ quantizer.

## V.5 So sánh với prior art (đánh giá như reviewer khó tính)

| Công trình | Có cái gì | Thiếu cái gì mà tài liệu này cung cấp |
|---|---|---|
| QuIP / QuIP# / RHT‑proof | Cận trên incoherence cho Hadamard ngẫu nhiên; Gaussian hoá từng toạ độ | Cận dưới cho phép quay tối ưu; đẳng thức Haar chính xác |
| OptRot | Cận trên mục tiêu GPTQ theo incoherence; tối ưu proxy $\ell_4$ | Không có cận dưới, không biết khi nào việc tối ưu là vô ích |
| SpinQuant / OSTQuant / ConQuR | Học phép quay end‑to‑end, Procrustes, căn theo góc hypercube | Không có lý thuyết giới hạn. Mục tiêu "corner alignment" của ConQuR chính là cấu trúc CE1, tức chỉ có ý nghĩa vượt $\hat{\mathcal G}$ nếu dữ liệu phi‑Gaussian |
| **PrismQuant (preprint 09/2026)** | Căn không gian riêng chính với không gian hằng theo group, nghiệm dạng đóng (Ky Fan), Householder compact‑WY | **Chồng lấn đáng kể với cơ chế EBH.** Ở mức abstract, khác biệt nằm ở đối tượng: PrismQuant làm cho quantizer bất đối xứng, còn tài liệu này đưa ra cận dưới cho mọi phép quay với absmax đối xứng, và chứng minh tính tối ưu của cross‑polytope. **Kết luận trung thực: EBH như một thuật toán không nên được coi là đóng góp mới. Đóng góp chính là Định lý 1–2 và Hệ quả 1.** |
| NucLB (preprint 2026) | Cận dưới cho dithered scalar quantization của tích ma trận, Hadamard tối ưu | Thiết lập khác: chuẩn hạt nhân của tích, không phải absmax per‑token. Cần đọc kỹ để loại trừ trùng lặp |
| Ordentlich–Polyanskiy, TurboQuant | Giới hạn rate‑distortion và quantizer gần tối ưu sau phép quay ngẫu nhiên | Không xét câu hỏi phép quay ngẫu nhiên so với phép quay tối ưu trong họ scalar absmax |

---

# Part VI — Theoretical Stress Testing

## VI.1 Kiểm tra từng giả thiết

| Giả thiết | Dùng ở đâu | Bỏ đi thì sao |
|---|---|---|
| Dither trừ | Bổ đề 1 | Bổ đề 1 chỉ còn đúng gần đúng. Sai lệch 1–19% trong C2. Thứ tự giữa các phép quay khó bị đảo ngược nhưng chưa có chứng minh |
| Gaussian | Định lý 2, 3 | Sai (CE1). Mở rộng được sang hỗn hợp tỉ lệ (VI.2) |
| Định lý 1 | — | **Không cần giả thiết phân phối** (C3 kiểm với multivariate‑t) |
| Hệ quả 3 | — | Không cần giả thiết phân phối |
| Scale absmax đối xứng per‑token | Toàn bộ | Với clipping MSE‑tối ưu hay quantizer bất đối xứng, giới hạn thay đổi (V.4) |
| Các token i.i.d. | Kỳ vọng | Chỉ cần $\Sigma$ là hiệp phương sai trung bình. Mọi phát biểu đều tuyến tính theo phân phối của token |
| MSE là proxy | Toàn bộ | Hệ quả 1′ biện minh ở mức output của lớp tuyến tính. Liên hệ với loss toàn cục cần HIGGS hoặc Hessian |

## VI.2 Mở rộng có chứng minh: hỗn hợp tỉ lệ Gaussian

Giả sử $x=\sqrt\tau\,\tilde x$ với $\tilde x\sim\mathcal N(0,\Sigma_0)$ và $\tau\ge0$ độc lập (bao gồm multivariate‑t và Laplace đa chiều). Điều kiện theo $\tau$ rồi áp dụng Định lý 2 cho $\mathcal N(0,\tau\Sigma_0)$, ta được $M(U)\ge\mathbb E\tau\cdot\max_k\frac{k\lambda_k(\Sigma_0)}{d}\gamma_k=\max_k\frac{k\lambda_k(\Sigma)}{d}\gamma_k$, vì $\Sigma=\mathbb E\tau\,\Sigma_0$. Như vậy **heavy‑tail kiểu elliptic không phá được giới hạn.** Chỉ có phi‑Gaussian *không elliptic*, tức có cấu trúc định hướng như các góc hypercube, mới vượt được giới hạn. **[Đã chứng minh]**

## VI.3 Các trường hợp biên

- $k=d$: cận dưới bằng $\lambda_d\gamma_d$. $k=1$: cận dưới bằng $\lambda_1/d$, ứng với một spike được trải đều tuyệt đối.
- $r\nmid d$: EBH dùng các khối không đều, sai số không vượt quá thừa số $d/(d-r)$.
- Hạng của $\Sigma$ nhỏ hơn $k$: khi đó $\lambda_k=0$, cận ở mức $k$ bằng 0, và phép lấy max tự động bỏ qua.
- $d$ nhỏ: $\gamma_d$ nhỏ nên mọi lợi ích đều nhỏ. Hệ quả thực tiễn: với KV per‑head có $d_h=128$, lợi ích tối đa trên phép quay ngẫu nhiên là $\le\frac12\log_2\gamma_{128}=1.51$ bit, ngay cả với dữ liệu cực kỳ hạng thấp.

## VI.4 Những gì chưa giải quyết

**Conjecture 1 (EBH tối ưu tới hằng số).** Dưới (G), $\inf_UM(U)\ge c\cdot\min_k\big[\frac{\Lambda_k}{d}\gamma_k+\lambda_{k+1}\gamma_d\big]$ với một hằng số tuyệt đối $c>0$. Bằng chứng: trong mọi trường hợp của C4, tối ưu Riemann khởi tạo từ cả EBH lẫn Haar không thắng được EBH (chênh lệch nằm trong nhiễu Monte Carlo). Hướng chứng minh: Brascamp–Lieb tổng quát của Lieb [Lieb90] với dữ liệu không đẳng hướng, trong đó hằng số BL được tính bằng tối ưu định thức.

**Conjecture 2 (cận dưới theo group).** Với group kích thước $g$, dưới (G), và với $\Sigma$ có phổ phẳng hạng $r$: $\inf_UD_g(U)\ge c\,\frac{\mathbb E\|x\|^2}{12L^2}\,\gamma_{\min(r,g)}$. Khó khăn là các hàng của một group chỉ tạo thành một frame *không chặt*, nên Bổ đề 4 không áp dụng trực tiếp. Hiện tại mới có cận dưới phổ quát $\frac{\mathbb E\|x\|^2}{12L^2}$ (Hệ quả 3).

**Mở 3.** Phát biểu chặt cho rounding tất định (không dither).

**Mở 4.** Phép quay dùng chung cho weight và activation: đây là bài toán min‑max hai phía.

---

# Part VII — Minimal Validation Plan

## VII.1 Đã thực hiện (numerical sanity checks, CPU, khoảng 2 phút)

`python3 experiments/rotation_limits.py`. Kết quả nằm trong `experiments/rotation_limits_output.txt`.

| Mã | Kiểm cái gì | Kết quả |
|---|---|---|
| C0 | Bổ đề 5 (lõm) | Sai phân bậc hai lớn nhất $\le2.5\times10^{-16}$ |
| C0b | Định lý 2(a), trội ngẫu nhiên | Đúng tại mọi $t$ được kiểm |
| C1 | $\gamma_N$ | Bảng giá trị |
| C2 | Bổ đề 1 | Tỉ số 0.998–1.000 với dither |
| C3 | Định lý 1, với 5 phân phối kể cả heavy‑tail | Khớp lý thuyết trong khoảng sai số MC |
| C4 | Cận dưới ≤ tối ưu số ≤ EBH | Phổ phẳng: LB = tối ưu = EBH. Spike không đều: LB 1.97, tối ưu 5.37 |
| C5 | Lợi ích $=\gamma_d/\gamma_r$ | Ví dụ $d=4096,r=16$: đo 3.18, lý thuyết 3.20 |
| C6 | Group: Haar $=\operatorname{tr}\Sigma\,\gamma_g/d$ | Khớp |
| C7 | CE1 | $M(H)=1$, trong khi cận Gaussian là $9.40$ |
| C8 | Massive activations, quét $\rho$ | Lợi ích 1.00 → 4.38, tiến tới giới hạn 4.84 |
| C9 | Kẹp với phổ phẳng | LB = khả đạt |

## VII.2 Các dự đoán kiểm chứng được trên LLM thật (đề xuất, chưa chạy)

Thiết lập tối thiểu: Llama‑3‑8B và Qwen2.5‑7B, 128 chuỗi calibration. Ghi $\Sigma_\ell$ tại đầu vào mỗi linear sau RMSNorm. Phép đo chỉ dùng phép tính trên activation, không cần fine‑tune.

- **P1 (giới hạn phổ).** Với mỗi lớp, MSE(QuaRot) / MSE(SpinQuant hoặc OSTQuant) không vượt $\hat{\mathcal G}_\ell$, trừ những lớp trượt test Gaussianity sau phép quay (thống kê $\|\cdot\|_\infty$ so với $\gamma_d$, hoặc kurtosis theo nhiều hướng ngẫu nhiên).
- **P2 (vị trí).** $\hat{\mathcal G}_\ell$ đạt đỉnh tại các lớp có massive activations (1–2 lớp đầu sau khi chúng xuất hiện), phù hợp với mô tả của [Massive].
- **P3 (phi‑Gaussian).** Phần lợi ích vượt $\hat{\mathcal G}_\ell$ tương quan dương với mức phi‑Gaussian có hướng của activation.
- **P4 (group).** Với $g=128$, chênh lệch MSE giữa mọi phép quay và phép quay ngẫu nhiên không vượt 1.51 bit tương đương. Đây là giới hạn đúng với mọi phân phối.
- **Tiêu chí bác bỏ.** Nếu P1 sai ở các lớp *đạt* test Gaussianity, thì Lemma 1/dither hoặc proxy MSE là điểm gãy, và phải xem lại.

---

# Part VIII — Research Paper Blueprint

**Proposed title.** *How Much Can a Rotation Buy? Sharp Brascamp–Lieb Limits for Rotation‑Based LLM Quantization*

**Abstract.** Orthogonal rotations are central to modern LLM quantization. Random Hadamard transforms and learned rotations are used for both weights and activations. Yet it is unknown how much an optimized rotation can improve over a random one. We study symmetric absmax uniform quantization with subtractive dither and show three results. First, under a Haar‑random rotation the expected distortion equals $\operatorname{tr}\Sigma\,\gamma_d/d$ for any input distribution, so random rotations are exactly blind to spectral structure. Second, for Gaussian inputs every rotation incurs distortion at least $\max_k k\lambda_k\gamma_k/d$; the proof combines the geometric Brascamp–Lieb inequality with a new concavity lemma. Third, a closed‑form eigen‑block rotation attains this bound exactly for flat spectra. Together these give a rotation‑gain law, $\gamma_d/\gamma_r\approx\ln d/\ln r$, which caps what any rotation can achieve at well under one bit for realistic effective ranks. It also implies that gains beyond the law must come from non‑Gaussian structure in the activations. Numerical checks confirm each statement. The law yields a per‑layer diagnostic that predicts where learned rotations can help.

**Introduction.** Motivation: Part I.2 and I.3. Contributions: Part III.

**Related work.** Part V.5 and I.4, with emphasis on PrismQuant, OptRot, the RHT proof and NucLB.

**Mathematical preliminaries.** Dither (Bổ đề 1), BL (Bổ đề 4), max Gaussian (Bổ đề 3).

**Method / Theory.** Định lý 1–3, Hệ quả 1–3, Mệnh đề 4, VI.2.

**Theoretical analysis.** Phản ví dụ CE1–CE3, các trường hợp biên.

**Experiments (minimal).** VII.1 và VII.2 (P1–P4).

**Discussion.** Phép quay so với quantizer (V.4); vai trò của tính phi‑Gaussian.

**Limitations.** Proxy MSE, dither, giả thiết Gaussian, chưa có cận chặt cho phổ không đều (Conjecture 1), phép quay dùng chung cho weight và activation.

**Conclusion.** Giới hạn của "incoherence processing" là thuộc tính của cặp (phổ, quantizer). Từ đây, việc tối ưu phép quay nên được dẫn dắt bởi chẩn đoán $\hat{\mathcal G}_\ell$, thay vì được áp dụng đại trà.
