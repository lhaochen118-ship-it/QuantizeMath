# QuantizeMath V3 · Phép quay sau lượng tử hóa có damping mạnh

17/12/2026 · [Nhánh nghiên cứu](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/research/minimax-rotation-feedback) · [Chứng minh T2 thứ hai](rotation_proof_audit.md) · [Log kiểm toán](../experiments/results/rotation3/summary.txt)

## Quyết định

**Giữ T2 làm kết quả lý thuyết và block16 làm ứng viên thực dụng cần kiểm tiếp.** T2 mô tả rủi ro khi học phép quay với dither, Gram không ridge và covariance không bị chặn. Khi lưới hữu hạn và damping mạnh, khởi tạo bằng nghiệm GPTQ tốt, tối ưu mã và scale, sau đó chỉ quay trong lớp trực giao đã chọn. V3 đạt tiêu chí MSE đã khóa trên một mô hình nhỏ. Tín hiệu PPL riêng của rotation còn yếu. Không nhận đây là xác nhận T2 trên LLM, không tuyên bố SOTA.

**Kết quả phản biện.** Không tìm được phản ví dụ T2 trong lớp quyết định đã phát biểu. Chứng minh mới ghép dãy prior xác suất trên từng hồi quy, diễn tả posterior bằng ma trận Bartlett có trọng số rồi dùng Fatou và Schur complement. Chứng minh cũ dùng hộp xấp xỉ bất biến của nhóm tam giác. Hai đường suy luận do cùng tác giả thực hiện. Chưa có xác nhận bên ngoài. Chi tiết và điều kiện thất bại ở [audit](rotation_proof_audit.md).

## 1. Câu hỏi thực nghiệm và dữ liệu

Tại sao phương pháp v1 trội plug-in nhưng thua damping mạnh? Ba thay đổi có thể tách được bằng đối chứng. Thứ nhất là metric $A=X^\top X/n+uI$ với $u=\mathrm{tr}(X^\top X/n)/d$. Thứ hai là chất lượng mã integer và scale. Thứ ba là phép quay. Với ridge, $A$ không theo Wishart như Gram gốc. Dùng lại correction T1 cho $A$ chỉ là heuristic. Trong V3 nó thắng fixed1 ở 16/72 trường hợp trên Tiny Shakespeare và 24/72 trên WikiText‑2. Giữ kết quả này để tránh quy lợi ích cho công thức cũ.

- [EleutherAI/pythia-14m](https://huggingface.co/EleutherAI/pythia-14m), chỉ lượng tử sáu ma trận MLP up $512\times128$. Forward NumPy FP64 từ checkpoint FP16 theo [GPT-NeoX](https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/models/gpt_neox/modeling_gpt_neox.py). Kiểm nhân quả bằng so prefix với chuỗi đầy đủ ở sáu lớp. Chưa đối chiếu logit với một triển khai Transformers độc lập.
- Calibration [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare), ba offset, hai n, hai mức bit, sáu lớp. Tổng 72 cấu hình ghép cặp mỗi corpus. Đo MSE đầu ra trước GELU trên activation của mô hình gốc, chia cho năng lượng đầu ra tuyến tính trước bias. Cùng model, offset lồng nhau theo n, không phải 72 quan sát độc lập.
- Test cùng miền ở đoạn Tiny Shakespeare tách biệt và ngoài miền ở [WikiText-2 raw test](https://huggingface.co/datasets/Salesforce/wikitext). Mỗi tập 16 đoạn 128 token không chồng, bỏ target đầu mỗi đoạn. PPL là exp của NLL trung bình 2.032 dự đoán, calibration offset 32768, n=512 duy nhất. Thay cùng lúc cả sáu up projection, mọi thành phần khác giữ nguyên. Đây là PPL của mô hình lượng tử hóa một phần trên đoạn ngắn. Không đối chiếu trực tiếp với số PPL toàn bộ corpus hay thiết lập độ dài khác.
- [V3](ROTATION_V3_FREEZE.md) đã chốt trước. [V3.1](ROTATION_V31_FREEZE.md) và [V3.2](ROTATION_V32_FREEZE.md) là kiểm tra sau khi quan sát dữ liệu, cùng test. Không dùng chúng thay endpoint chính.

## 2. Kết quả có đối chứng

Bên trái là số cặp có MSE thấp hơn, tiếp theo là trung vị $100(1-L_{\rm mới}/L_{\rm đối\ chứng})$. Không cộng các trung vị để phân bổ nguyên nhân.

| Mới so với đối chứng | Tiny Shakespeare | WikiText‑2 |
|---|---:|---:|
| GPTQ + tối ưu mã và scale (matched) so với fixed1 | 72/72 · +18,34% | 72/72 · +14,04% |
| Block16 so với fixed1 | 72/72 · +21,63% | 72/72 · +16,35% |
| Block16 so với matched, giữ nguyên mã và scale | 72/72 · +2,70% | 72/72 · +2,86% |
| Block16 so với Procrustes khối 16 | 72/72 · +3,47% | 70/72 · +1,23% |
| Block16 lưu scale và R bằng FP16 so với matched | 72/72 · +2,70% | 72/72 · +2,87% |
| Full khởi tạo I so với Procrustes full | 31/72 · −1,27% | 9/72 · −5,55% |
| Full khởi tạo Procrustes so với Procrustes full | 72/72 · +6,48% | 72/72 · +3,16% |

Lớp 0 riêng, block16 thắng 12/12 trước fixed1 ở cả hai tập. Đối với full, điểm xuất phát I thua Procrustes về trung vị. Bản V3.2 đổi duy nhất điểm khởi tạo sang Procrustes và cải thiện cả 4 cặp PPL so Procrustes. Tín hiệu phù hợp với việc quỹ đạo tối ưu hữu hạn phụ thuộc điểm bắt đầu. Không suy ra nghiệm cực tiểu toàn cục.

| Corpus | Bit | GPTQ rel 1 | Matched | Block16 | Procrustes 16 | Procrustes full | Full khởi tạo Procrustes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tiny | 3 | 465,620 | 317,253 | 317,029 | 333,655 | 317,204 | 310,735 |
| Tiny | 4 | 228,205 | 217,123 | 216,821 | 218,854 | 214,680 | 213,909 |
| Wiki | 3 | 830,030 | 589,938 | 586,182 | 618,019 | 538,092 | 537,267 |
| Wiki | 4 | 346,854 | 328,457 | 326,386 | 328,306 | 320,092 | 319,733 |

Mốc checkpoint chưa lượng tử hóa tương ứng 187,618 và 258,046. Tất cả phương án còn tổn thất. Block16 thắng fixed1 và matched ở 4/4 PPL, đạt ngưỡng thăm dò đặt trước. Mức giảm PPL so matched chỉ 0,071%, 0,139%, 0,637% và 0,631%. Khoảng percentile 95% ghép cặp thăm dò trên 16 đoạn, 10.000 bootstrap seed 321, lần lượt [−0,628%, 0,775%], [−0,218%, 0,460%], [−0,443%, 1,771%], [0,207%, 1,054%]. Các đoạn lân cận có thể phụ thuộc nhau. Không dùng khoảng này thay độ bất định theo calibration, seed hoặc model.

**Giá phải trả.** Nếu lưu mỗi block R dense FP16, chi phí thêm $16b/512$ bit mỗi trọng số up. Bằng 0,5 cho block16 và 4 cho full, ngoài codes và scale. Full là đối chứng chất lượng đắt. Matched không thêm R. Store16 làm tròn scale và R về FP16 rồi tính lại bằng FP64, không đo kernel FP16. Chưa có đo latency, packed memory hay so cùng ngân sách bit thực. Vì vậy hiện ưu tiên matched nếu không thể trả thêm chi phí.

## 3. Đặc tả bổ sung V3 và lập luận toán

### F1. Tối ưu trên mã hữu hạn

Với $A\succ0$, $J_A(E)=\mathrm{tr}(EAE^\top)$, $Q=\mathrm{diag}(s)Z$, $Z_{ij}\in[-K,K]\cap\mathbb Z$, $K=2^{b_{\rm bit}-1}-1$, $s_i\ge0$. Mỗi hàng độc lập khi cố định A. Khởi tạo từ GPTQ rel=1 theo chiều d giảm dần, symmetric absmax từng hàng.

Giữ z, giá trị $s$ tốt nhất là $\max(0,zAw^\top/(zAz^\top))$ với z khác 0, vì mục tiêu là tam thức bậc hai hệ số đầu dương. Với z bằng 0 giữ scale. Giữ s dương và các tọa độ khác, đặt $e=sz-w$. Thay mã j thêm t làm thay đổi mục tiêu $2st(eA)_j+s^2t^2 A_{jj}$. Do đó update bằng làm tròn và clip $z_j-(eA)_j/(sA_{jj})$. Cập nhật e ngay sau mỗi tọa độ. Với s=0 giữ mã. Từng bước không tăng loss. Sau một refit ban đầu và bốn sweep kèm refit, thu được M, tức matched. Không gán tính mới cho coordinate descent hay scale refit.

### F2. Phép quay theo metric sau khi cố định mã

Tối ưu $f(R)=J_A(MR-W)$ trên tích các nhóm trực giao của các khối cố định. Đặt $G=M^\top(MR-W)A$. Với $P=\operatorname{polar}_{\rm block}(R-G/L)$ và $D=P-R$, phép chiếu Frobenius có nghiệm từng khối $UV^\top$ từ SVD $U\Sigma V^\top$ của khối chéo. Thật vậy bình phương khoảng cách bằng hằng số trừ hai lần trace tích vô hướng. Chuyển cơ sở bằng U,V cho tổng singular values nhân các phần tử chéo của ma trận trực giao, từng phần tử không vượt 1 và đồng thời đạt 1. Các phần ngoài khối không tác động tới minimizer.

Do R khả thi, so sánh khoảng cách tới R cho $2\langle G,D\rangle+L\|D\|_F^2\le0$. Khai triển chính xác
$$
f(P)-f(R)=2\langle G,D\rangle+J_A(MD).
$$
Chấp nhận khi $J_A(MD)\le0.9L\|D\|_F^2$. Lúc này giảm ít nhất $0.1L\|D\|_F^2$. Tồn tại L hữu hạn do $J_A(MD)\le\|M\|_2^2\|A\|_2\|D\|_F^2$. Cài đặt thêm sai số $10^{-14}\max(1,f(R_0))$ và kiểm chênh tuyệt đối $10^{-9}$. Không có bảo đảm giảm PPL hoặc MSE ngoài mẫu.

### F3. Bán kính giữ thứ hạng theo covariance

Cho sai số đối chứng $E_0$, sai số mới $E$, $A=LL^\top\succ0$, $D=L^\top(E_0^\top E_0-E^\top E)L$. Với $0\le r\le1$ xét mọi $H=L(I+U)L^\top$, $U=U^\top$, $\|U\|_{\rm op}\le r$. Giá trị nhỏ nhất của $J_H(E_0)-J_H(E)$ chính xác bằng $\mathrm{tr}D-r\|D\|_*$. Chéo hóa D, mỗi entry chéo U trong cơ sở đó có độ lớn không quá r, đạt dấu bất lợi bằng $U=-r\,\mathrm{sign}(D)$. Cách chọn này vẫn cho H PSD. Do đó nếu D khác 0 và trace không âm, ngưỡng là $\mathrm{tr}D/\|D\|_*$. Nếu D bằng 0 hai bên hòa ở mọi H. Trace âm thì không trội ngay tâm.

**Kiểm bất lợi.** Dù cho phép rescale Gram test dương để giữ thứ hạng, bán kính cần là $(\lambda_{\max}-\lambda_{\min})/(\lambda_{\max}+\lambda_{\min})$ từ eigenvalue tổng quát cặp Gram test và A. Công thức do cân bằng hai sai số ở đầu phổ. So block16 với matched, không có cấu hình nào trong 72 trên mỗi tập được chứng nhận. Hình cầu nhiễu toàn phổ quá bảo thủ cho pilot này. Không trình bày các trận thắng thực nghiệm như dự báo bởi F3.

### Giới hạn novelty

[QuantEase](https://arxiv.org/abs/2309.01885) đã dùng coordinate descent. [JointQ](https://arxiv.org/abs/2611.20384) nghiên cứu đồng tối ưu scale và integer. [SpinQuant](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e5b1c0d4866f72393c522c8a00eed4eb-Abstract-Conference.html) đã học phép quay. [DRQ](https://arxiv.org/abs/2610.11226), Thm 3.1–3.2, đã phân tích đảo thứ hạng và robust refinement cho perturbation PSD giới hạn trace. F3 xét tập hai phía có chặn phổ tương đối. Chứng minh F3 dựa trên đối ngẫu chuẩn quen thuộc. Không nhận ưu tiên cho individual update, Procrustes, projected gradient hay robust quantization. T2 theo khối vẫn là ứng viên lý thuyết cần kiểm ưu tiên.

## 4. Thực thi, kiểm toán và điều kiện dừng

```text
A = X.T X / n + trace(X.T X / n) / d * I
Q,s = GPTQ(W,A,descend=True,per_row_absmax=True)
M = refit_scale_then_4_coordinate_sweeps(Q,s,A,W)
R = I                         # V3 block16 và full
R = polar_block(M.T W)        # chỉ thay dòng khởi tạo ở V3.2
repeat 6 times:
    L = mean(diag(M.T M)) * mean(diag(A))
    G = M.T (M R - W) A
    double L until polar_block(R-G/L) passes F2, at most 60 trials
    update R
return M,R                    # lưu riêng, không đóng gói MR dense
```

Các lệnh dưới đây từ root, Python 3.12.16, numpy 2.3.5, scipy 1.17.0, tokenizers 0.21.4, pyarrow 19.0.1. Chỉ chạy kiểm số nếu đã có báo cáo. Không cần model cho hai lệnh này.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
python experiments/finite_smoke.py
python experiments/finite_audit.py
```

Để tái lập độc lập khi thật sự cần, dùng **bản sao sạch**, lấy bốn file model, tokenizer, config và Tiny Shakespeare theo [đặc tả gốc §6](Research_Execution_Specification.md). Thêm parquet dưới đây. Không chạy lại nếu đầu ra hợp lệ đã có. Hash của cả năm tệp được kiểm trước khi đọc. Mọi biến thể dùng cùng cỡ mẫu, offsets và dtype của bản chốt.

```bash
curl -fLsS https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/test/0.parquet -o inputs/wt2_test.parquet
python experiments/finite_pilot.py inputs
python experiments/finite_controls.py inputs
python experiments/finite_coverage.py inputs
python experiments/finite_warm.py inputs /tmp/quantizemath-v32
python experiments/finite_audit.py
```

- `qcalib/finite_rotation.py` triển khai F1–F3. `experiments/pythia_cpu.py` đọc trọng số, tạo activation và logit. File kết quả nằm trong `experiments/results/rotation3/`. Tên khóa PPL là phép nối tên method và số bit, ví dụ `block163` nghĩa là block16, 3 bit.
- Test bắt buộc gồm dấu posterior, khai triển đường đi, không tăng objective, đơn vị trực giao, nghiệm perturbation bất lợi, Procrustes, prefix causal, hash, độ đủ 72 khóa, không NaN, đối chiếu log và tái tính NLL. Lỗi kỹ thuật chặn claim liên quan. Không đánh FAIL khoa học từ lỗi kỹ thuật.
- V3.2 chạy song song CPU, cố định một luồng BLAS mỗi tiến trình. Bộ nhớ đệm băm mã, cấu hình và dữ liệu. Không chạy lại PPL cũ. Audit phát hiện log bước 0 dùng I thay cho R khởi tạo. Đã sửa hàm, lưu log cũ trong `v32_initial_trace_original.json`, kiểm lại toàn bộ các bước bằng `experiments/finite_trace_audit.py` trên calibration mà không chấm test. Các giá trị bước 1–6 khớp và bước 0 nay khớp Procrustes cho đủ 72 ca. Script sửa lịch sử chỉ dùng cho đầu ra cũ, không chạy lại ở bản hiện hành.
- V3 và V3.1 đạt điều kiện MSE đã đặt trước đối với block16. PPL đạt ngưỡng thăm dò, kết luận tổng quát là PARTIAL. V3.2 đạt tiêu chí thăm dò trước Procrustes full, chi phí bộ nhớ còn cao. Bảo đảm coverage F3 trên dữ liệu thật là NOT YET.

## 5. Bước nghiên cứu tiếp theo

Giữ mô hình nhỏ làm regression test. Trước khi tiêu GPU, chốt protocol kiểm cùng ngân sách byte trên một mô hình khác, corpus và seed chưa dùng, đối chứng matched có thêm ngân sách bằng chi phí lưu rotation. Báo NLL ghép cặp, packed bytes, thời gian token và phí quay. Hướng đáng thử là khởi tạo Procrustes trong block hẹp hoặc biểu diễn trực giao tiết kiệm tham số, sau đó đo trực tiếp so block16. Tách kiểm nghiệm này khỏi bài toán T2. Không suy ra khả năng accept từ các số trên.
