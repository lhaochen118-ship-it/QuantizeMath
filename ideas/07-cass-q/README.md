# Bài số 3 · CASS-Q · Chứng nhận sai số bộ nhớ trạng thái SSM

**Quyết định hiện tại — PARTIAL cho cận trạng thái, NOT YET cho đóng góp mới về đầu ra.** Câu hỏi tiếp theo là liệu thông tin đã có khi lượng tử hóa có cho phép dự báo chặt sai số đầu ra của Mamba2 với chi phí đủ thấp để dùng trong suy luận. Ưu tiên C4/O8, cụ thể là phép chiếu sai số có dấu và ma trận Gram quan sát. Đây là bài riêng về bộ nhớ trạng thái, độc lập với GPTQ và các thí nghiệm xoay trọng số.

- **Nhánh mã nguồn** [research/cassq-v1](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/research/cassq-v1). Mốc đối chiếu [`67ee02b25884668a0eb2f361cabcbea710b64a88`](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/67ee02b25884668a0eb2f361cabcbea710b64a88).
- **Đọc trước** [quy tắc chung](../../docs/RULES.md), [tổng bàn giao tại nhánh CASS-Q](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/HANDOFF.md), [quyết định và thay đổi D0–D11](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/DECISION_LOG.md), [sổ chứng minh](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/PROOF_LEDGER.md).
- **Đọc khi thiết kế phép thử** [đặc tả ban đầu](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/SPECIFICATION.md), [bảng kiểm tính mới](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/PRIOR_ART_AUDIT.md), [hàng đợi và trạng thái từng việc](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/NEXT_RUNS.md), [tái lập](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/REPRODUCE.md).
- **Kiểm độc lập ngay trong thư mục này** [RESULTS.md](RESULTS.md), [verify_snapshot.py](verify_snapshot.py), [check_c4.py](check_c4.py). Đoạn yêu cầu để mở phiên mới ở cuối trang.

## Trực giác

Mỗi head của Mamba2 ghi thêm thông tin vào trạng thái và làm suy giảm phần đã tích lũy. Khi xử lý một đoạn token (chunk), ta có thể tóm tắt cả đoạn bằng một phép biến đổi affine. Khi sinh từng token (decode), ta cập nhật tuần tự. Hai đường tính có thể làm tròn ở những điểm khác nhau. Một cận sai số tốt cho biết chênh lệch tối đa giữa hai trạng thái để quyết định có cần tính lại từ checkpoint hay không.

Biết độ lớn của sai số trạng thái vẫn bỏ sót thông tin về hướng. Nếu sai số nằm trong các cột mà bộ đọc không dùng thì đầu ra gần như không đổi. Nếu nó thẳng hàng với véc-tơ đọc thì cận Cauchy–Schwarz có thể đạt dấu bằng. Đó là lý do nên tách hai mục tiêu.

1. **Theo token.** Muốn cải thiện trong trường hợp xấu nhất phải giữ thêm thông tin về hướng sai số. Khi làm tròn, ta biết cả giá trị trước và sau nên có thể thử giữ sai số cục bộ có dấu.
2. **Theo chunk.** Cùng một sai số đầu vào tác động lên nhiều véc-tơ đọc. Ma trận Gram đo mức các véc-tơ này tập trung vào cùng một hướng. Khi chúng trải đều, cận năng lượng toàn đoạn có thể chặt hơn cộng bình phương các cận theo token.

Giới hạn quan trọng là những véc-tơ đọc tương lai chỉ có sẵn khi đã xử lý đoạn tương ứng. Phương pháp theo chunk thích hợp với prefill hoặc kiểm toán sau khi đoạn kết thúc. Muốn dùng cho decode trực tuyến phải dùng riêng dữ liệu đã có tại từng bước.

## Công thức

### Nền tảng đã có trên nhánh nguồn

Với một lớp và một head, đặt $H_t\in\mathbb R^{P\times N}$, $x_t\in\mathbb R^P$, $B_t,C_t\in\mathbb R^N$, $A<0$ và $\Delta t_t\ge0$. [Adapter Mamba2](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/cassq/model/mamba2_adapter.py) thực hiện

$$
a_t=\exp(A\Delta t_t),\qquad H_t=a_tH_{t-1}+\Delta t_t x_tB_t^\top,\qquad y_t=H_tC_t+D x_t.
$$

Tóm tắt $F(H)=aH+b$ ghép theo thứ tự thời gian $F_R\circ F_L=(a_Ra_L,a_Rb_L+b_R)$. Có tính kết hợp trên số thực, nói chung không giao hoán. Mỗi nút $v$ bao phủ đoạn $[l_v,r_v]$. Gọi $R_v(H)=E_vH+e_v$ là sai khác giữa phép biến đổi được lưu và phép ghép chính xác của **hai nút con đã tính**. Ở lá, lấy sai khác so với lá gốc. Như vậy mỗi lỗi chỉ bị tính một lần.

**T1 và T1-c.** Với một đầu ra $o$, khai triển cây phụ thuộc cho đúng đầu ra ấy. $S_v$ là tích các hệ số chuyển tiếp đã làm tròn của những nút anh em bên phải trên đường tới gốc. Nếu $\kappa_v\ge\|S_v\|_2$ và $M_v\ge\|H_{l_v-1}\|_F$ thì

$$
\widehat H_o-H_o=\sum_v S_v(E_vH_{l_v-1}+e_v),\qquad
B_o=\sum_v\kappa_v(\|E_v\|_2 M_v+\|e_v\|_F)\ge\|\widehat H_o-H_o\|_F.
$$

Đẳng thức theo phép thế $\Delta F_v=\widehat a_R\Delta F_L+\Delta F_R\circ F_L+R_v$. Với suy giảm vô hướng, dùng trị tuyệt đối cho chuẩn toán tử. Phải tính cả làm tròn khi ghép, lưu scale và cộng các số hạng. Trường hợp ma trận không chuẩn có thể cho tích chuẩn cực lớn. Xem [cách tính hệ số](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/cassq/bounds/suffix_gain.py) và [cận trạng thái](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/cassq/bounds/certificate.py).

**T1-chain và T3.** Trong decode, cập nhật $B_t=|\widehat a_t|B_{t-1}+|\widehat a_t-a_t|M_t^{\rm in}+\epsilon_t^{\rm fp}+\epsilon_t^q$, với $M_t^{\rm in}\ge\|H_{t-1}\|_F$. Hai đường P và D có cùng đầu vào và cùng truy hồi tham chiếu thỏa $\|\widehat H^P-\widehat H^D\|_F\le B^P+B^D$. Điều này cho độ lệch cho phép. Nếu chính hai tham chiếu có sai khác số học, cần cộng cận chênh lệch đó khi triển khai. [Lệnh decode gốc](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/scripts/run_model_eval.py) chỉ đo T3 tại **trạng thái cuối**.

**RN, R1 và R2.** Với scale dương $s$ làm tròn lên, không clipping, $u=2^{-53}$, làm tròn gần nhất (RN) cho $|q s-x|\le s/2+u|x|$ theo điều kiện của bổ đề Q-RN. R1 lấy cận của chuẩn sai khác thực tế $\|Q(X)-X\|_F$ ngay lúc lượng tử hóa, bao gồm sai số khi tính chuẩn. R2 tách scale cột $c_n>0$ và scale hàng hoặc nhóm $s_{pg}$, lượng tử hóa $H_{pn}/c_n$ rồi khôi phục $q_{pn}s_{pg}c_n$. Cận R2 dùng $\|sc/2\|_F+5u\|H\|_F$ kèm hệ số làm tròn trong [mã bộ lượng tử](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/cassq/quant/summary_quantizer.py). Nhánh này mới chứng minh R2 cho RN.

**T7 v3b.** Với làm tròn ngẫu nhiên (SR), chuyển tiếp được làm tròn tất định, scale và phần lẻ $p_i$ đã biết trước mỗi lần rút ngẫu nhiên độc lập. Đặt $V=\sum_v\kappa_v^2\sum_i p_i(1-p_i)s_i^2$, $M=\max_{v,i}\kappa_v s_i\max(p_i,1-p_i)$. Trên lưới cố định $\Lambda$ có $K$ giá trị dương, cận đề xuất cho một đầu ra và một head ở mức rủi ro $\delta$ là

$$
B_{\rm det}+\min_{\lambda\in\Lambda}
\frac{\lambda^2 V\exp(\lambda M)/2+\log(2K/\delta)}{\lambda}.
$$

$B_{\rm det}$ gồm cả độ lệch do phép chia dấu phẩy động. Còn phải xác minh bước bất đẳng thức Pinelis ở O4. Muốn bảo đảm đồng thời nhiều head hoặc đầu ra phải phân bổ ngân sách xác suất. V1 và v2 gặp hiện tượng các cận scale tăng theo cấp số nhân trên chuỗi dài, xem [phản ví dụ](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/counterexamples).

### C4/O8 · Đề xuất chưa đo trên mô hình

Giữ nguyên đầu vào và các phép tính nội bộ chunk. Chỉ trạng thái đi **vào** chunk có sai số $\Delta=\widehat H_{\rm in}-H_{\rm in}$, $\|\Delta\|_F\le B$. Đặt $d_t=\prod_{j=s}^t a_j$, $v_t=d_t C_t$, $V_c=[v_s,\ldots,v_e]$. Cận T5 hiện có là $b_t=B\|v_t\|_2+\epsilon_t$. $\epsilon_t$ phải gồm sai số số học của cả hai lượt đọc. Để thu được cùng thước đo, đặt $Y_c=[y_s,\ldots,y_e]$ và $\eta=\|(\epsilon_t)_t\|_2$.

$$
G_c=V_cV_c^\top,\qquad
\|\Delta V_c\|_F^2=\operatorname{tr}(\Delta G_c\Delta^\top)
\le B^2\lambda_{\max}(G_c)\le B^2\operatorname{tr}(G_c).
$$

**C4-Gram.** Gọi $U$ là một cận trên đã kiểm chứng của $\lambda_{\max}(G_c)$. Trên số thực, có thể lấy giá trị nhỏ nhất trong $\operatorname{tr}(G_c)$, $\|G_c\|_F$ và $\max_i\sum_j |G_{c,ij}|$. Khi tính bằng máy phải cộng cận sai số tạo Gram và đánh giá từng chuẩn trước khi lấy min. Cận cho sai số cả đoạn là $B\sqrt U+\eta$. So với $\|(b_t)_t\|_2$ trên chính đoạn ấy, lấy min của hai cận hợp lệ. Rayleigh quotient từ vài bước lặp lũy thừa có thể **thấp hơn** trị riêng lớn nhất. Không dùng trực tiếp để cấp chứng nhận.

**C4-chiếu.** Tách $\Delta=L+R$ với $L$ là ma trận sai số có dấu của lần lượng tử hóa cuối tại biên. Tính $B_R\ge\|R\|_F$ bằng T1-c bỏ đúng hạng lượng tử hóa đã đưa vào $L$, giữ nguyên lỗi chuyển tiếp và ghép. Nếu $L$ bị nén hoặc làm tròn, chuyển cận phần mất vào $B_R$. Khi ấy

$$
b'_t=\|L v_t\|_2+B_R\|v_t\|_2+\epsilon'_t,\qquad
b'_c=\|L V_c\|_F+B_R\sqrt U+\eta'.
$$

Phần có dấu được chiếu trực tiếp. Phần chưa biết hướng vẫn dựa vào cận chuẩn. $\epsilon'_t,\eta'$ phải bao luôn sai số của phép chiếu, tổng và chuẩn. Không trừ hai cận trên để suy ra cận phần dư. Nếu không giữ được $L$ thì dùng $L=0$, $B_R=B$. Khi chỉ biết $B$, chọn $\Delta=B u v_t^\top/\|v_t\|_2$ với $\|u\|_2=1$ đạt đúng $B\|v_t\|_2$ cho $v_t\ne0$. Vì vậy Gram đơn thuần không thể cải thiện trường hợp xấu nhất ở từng token.

## Bằng chứng

Nguồn là [37 tệp JSONL](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/runs) với **0 vi phạm được ghi nhận trong 593.540.432 phép kiểm**, cộng cả các lần thử lịch sử và T3. Đây là số phép so sánh nội bộ, có phụ thuộc và trùng đầu vào. Không dùng làm cỡ mẫu độc lập hay bằng chứng bảo đảm xác suất. [Bảng đối chiếu](RESULTS.md) ghi tên tệp, số cửa sổ, cấu hình và cách gộp.

| Câu hỏi | Kết quả đã đo | Hệ quả |
|---|---|---|
| Cận trạng thái có đủ để kiểm soát đầu ra? | Mamba2-130M, 4 cửa sổ × 2.048 token, chunk 256, tuần tự, INT8 RN. Trung vị cận/sai số trạng thái và đầu ra lần lượt là 3,48× và 45,92× khi lượng tử hóa mọi nút. Chỉ lượng tử hóa trạng thái lưu và dùng R1 cho 1,00× và 14,88×. | C4 phải so với 14,88× trong thiết lập R1. Cận trạng thái gần 1× phần lớn do suy giảm nhanh khiến lỗi cuối chi phối. |
| R1 có ích khi nhiều lỗi tích lũy? | Decode INT8 RN ở 2K giảm 5,95× xuống 3,01× trên 48 cặp cửa sổ × lớp. Ở 8K giảm 6,13× xuống 2,70× trên 24 cặp. | Tín hiệu tích cực cho chuỗi dài. Đó là trung vị các trung vị, không phải phân vị gộp. |
| P5 có đạt 70% nhóm head với cận tương đối ≤ 1% tại mọi biên khác 0? | INT8 g32, outputs + realized đạt 59,07%, 51,97%, 66,49% ở 130M, 780M, 1.3B. | 0/3 đạt ngưỡng. PARTIAL. Không thay bằng số từ các lớp chẩn đoán chọn trước. |
| Có mở rộng được không? | INT8 RN mặc định đạt 3,48× cho trạng thái ở 130M, 370M, 780M, 1.3B tại 2K. 32K ở 130M đạt 3,48× trên các lớp 0, 6, 12, 18. | P2 chỉ có bốn lớp, một cửa sổ. Các cỡ mô hình không có cùng số cửa sổ. |
| R2 có ích cho chất lượng? | Mức tăng PPL INT4 theo hàng so với r1 g32 là +3,23% → +0,58% ở 130M, +2,57% → +0,26% ở 370M, +1,92% → +0,29% ở 780M. | Tích cực 3/3 so với theo hàng. Tính cả bộ nhớ scale khi so sánh. PPL là phép đo riêng, không được suy ra từ T5. |
| T4 phân bổ bit có tiết kiệm? | Mục tiêu 1% khả thi 48/48, trung vị tiết kiệm 50,05% so với bit nguyên đồng đều trong mỗi head. Mục tiêu 0,1% chỉ khả thi 25/48. | Chỉ cho bàn giao trạng thái cuối. Không suy rộng sang tốc độ prefill. |
| Chi phí triển khai? | Trên Tesla T4, kích thước lớp 1.3B, batch 1 và 32, bổ sung cận tốn thêm 55,34% và 39,21% so với bước INT8. | Cả hai vượt mục tiêu 30%. Chỉ có phép đo PyTorch rời, chưa đo kernel hợp nhất hoặc vLLM. |

### Đính chính và giới hạn khi dùng lại

- [Kiểm toán D8–D9](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/DECISION_LOG.md) sửa cách đếm thiếu thư mục Kaggle, bổ sung $u\|x\|$ cho RN và điều chỉnh hệ số làm tròn R2. Một số lượt cũ dùng công thức trước sửa. Các số ở đây phản ánh đúng tệp lịch sử.
- Cờ `--layers` từng bị bỏ qua ở `cert`. R2 chẩn đoán thực tế dùng toàn bộ lớp. Sau khi sửa, lượt 32K thành công chạy cục bộ bằng backbone, giữ riêng bốn lớp nói trên. Các lượt Kaggle 32K hết bộ nhớ. Kiểm trường `layers` của từng tệp mới.
- [Báo cáo Kaggle](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/reports/KAGGLE_BATCH_REPORT.md) làm tròn giờ chạy trước khi chia ở batch 1. Tỷ số INT8/FP32 từ [giá trị gốc](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/runs/kaggle/gpu_cache_bench.jsonl) là **3,13×**. Dùng số chưa làm tròn để tính tỷ số.
- Không dùng cận co rút từ lá nếu phép ghép đã làm tròn. T5 phải tính sai số FP64 ở cả hai đường. Tệp JSONL chỉ lưu tổng hợp, không thể dựng lại Gram hoặc véc-tơ sai số từng token từ đó.
- [Kiểm tra prior art của nhánh nguồn](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/PRIOR_ART_AUDIT.md) xếp T1/T2 vào phân tích nhiễu cổ điển. T7 v3b gần các công trình về martingale trên DAG và cận Bernstein. R2 có tiền lệ [Q-Mamba DSQ](https://doi.org/10.18653/v1/2025.findings-acl.551), còn thiếu phép đối sánh công thức chính xác. ReplaySSM là đối chứng cho checkpoint và bộ đệm ngắn theo kiểm toán gốc. C4 sử dụng đại số Gram chuẩn. Tính mới của quy trình chứng nhận tiết kiệm chi phí còn **chưa kiểm**.
- Tình huống ma trận không chuẩn, cận dưới độ chặt, Pinelis O4, R2-SR và C4 vẫn mở. Không coi v3b hay R2-SR là định lý hoàn tất cho mọi loại truy hồi.

## Thực thi

### Kiểm tài liệu mà không chạy lại mô hình

Từ gốc kho đang chứa thư mục này, chỉ cần Python có thư viện chuẩn và Git. Nếu thiếu commit nguồn thì fetch nhánh `research/cassq-v1` trước. Hai lệnh sau không đổi nhánh.

```bash
python ideas/07-cass-q/verify_snapshot.py
python ideas/07-cass-q/check_c4.py
```

Lệnh đầu đọc đối tượng Git cố định và so toàn bộ [RESULTS.md](RESULTS.md). Lệnh sau kiểm đẳng thức Gram, trường hợp hạng một và hướng vô hình, phần dư sau khi tách lỗi có dấu, và phản ví dụ Rayleigh bằng số nguyên. Đây là kiểm tra đại số. Chưa có kiểm chứng FP64 cho C4.

### Lượt thử mới đề xuất

Mở cây làm việc của `research/cassq-v1` riêng. Dùng [hướng dẫn môi trường, checksum và seed](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/REPRODUCE.md). Chạy `python scripts/verify_claims.py` và kiểm cả số `missing` vì phiên bản nguồn chỉ trả lỗi khi có `mismatch`. Xem [bộ thử gốc](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/67ee02b25884668a0eb2f361cabcbea710b64a88/tests) trước khi thêm kiểm thử. Chưa có lệnh CLI cho C4. Đặt mã cận trong [output_bounds.py](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/cassq/bounds/output_bounds.py), ghi phần dư tại [prefill.py](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/cassq/runtime/prefill.py), thêm chế độ riêng trong [run_model_eval.py](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/scripts/run_model_eval.py).

```text
với từng bộ (cửa sổ, lớp, head, chunk) đã khóa
    lấy đầu vào và trạng thái biên từ cache đúng fingerprint
    nếu thiếu thì dựng một lần các đầu vào cần cho C4
    lấy B của trạng thái đi vào chunk, kể cả chunk đầu có trạng thái khởi tạo
    giữ L khi làm tròn, cộng riêng các hạng chưa chiếu để được B_R
    xây V_c từ C_t và tích suy giảm trong chunk, kể cả chunk cuối ngắn
    tính U có chặn sai số số học, tính các cận token và chunk tương ứng
    nếu không hữu hạn hoặc thiếu cận số học thì ghi lý do và dùng cận hợp lệ dự phòng
    sau khi khóa cận, đối chiếu với sai số tham chiếu FP64 cùng đầu vào
    lưu từng phép so, thời gian, bộ nhớ đỉnh, số ca dự phòng và cấu hình thực dùng
```

1. **Đăng ký trước.** Ghi dự đoán và ngưỡng dưới đây vào `research/cassq/DECISION_LOG.md` trước khi xem kết quả mới. Khóa tập kiểm, phiên bản code, model/tokenizer, SHA-256 dữ liệu, seed, lớp, topology, kiểu làm tròn, phạm vi, precision, cờ và công thức gộp. Đối chiếu hàng đợi trước khi tạo job.
2. **Kiểm toán số học.** Thử trực giao, thẳng hàng, suy giảm triệt tiêu, suy giảm gần một, khởi tạo khác 0, $C_t=0$, lỗi bị triệt tiêu, số rất nhỏ và tràn. So với số hữu tỉ hoặc độ chính xác cao. Kiểm lỗi ngoài giả định và trường hợp không thể cấp chứng nhận. Đầu vào tham chiếu chỉ dùng để chấm sau khi tính cận.
3. **Thử chính.** 130M trên WikiText-2 raw test, 4 cửa sổ liên tiếp × 2.048, mọi lớp, chunk 256, tuần tự, INT8 RN, `scope=outputs`, `defect=realized`. Thử riêng Gram, chiếu và kết hợp. Tái sử dụng kết quả cũ. Khi cần đầu vào mới chỉ tính các đại lượng cần cho phép so ghép cặp C4, không chạy lại các job MAIN, PPL hay GPU đã có.
4. **Đối chứng.** Với token, so $\min(b_t,b'_t)$ với T5. Với chunk, so cận mới với $\|(b_t)_t\|_2$ và cùng mẫu số $\|\widehat Y_c-Y_c\|_F$. Cần lưu cả cận trước khi lấy min. Ghi trung vị, p90, số mẫu sai số bằng 0, không hữu hạn, thiếu và vi phạm. Tách số ca dự phòng, không loại âm thầm. Đánh giá biến thiên theo cửa sổ và lớp.
5. **Xác nhận.** Nếu có tín hiệu, chuyển nguyên thiết lập sang 370M với hai cửa sổ và biến thể chunk 64 trên 130M. Đo thêm bộ nhớ $L$ kích thước $P\times N$, Gram $N\times N$, chi phí tạo Gram $O(T_cN^2)$ và chiếu $O(T_cPN)$ cho độ dài đoạn $T_c$. Tách chi phí phân tích ngoại tuyến và truy vấn trực tuyến.
6. **Lưu vết.** Lưu JSONL riêng, lệnh tái lập, môi trường, checksum, seed và giả thuyết gốc. Thêm từng số vào [verify_claims.py](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/scripts/verify_claims.py). Ghi cả kết quả âm và thay đổi thiết lập vào hàng đợi [NEXT_RUNS.md](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/NEXT_RUNS.md).

## Điều kiện quyết định

Các ngưỡng C4 sau là **đề xuất cho lượt mới**, chưa phải kết quả hoặc tiêu chí D4/D6 đã đăng ký. Dự đoán phép chiếu có lợi nhất khi lỗi cuối chi phối. Gram có thể gần như không cải thiện nếu chỉ một hướng đọc hoặc một token chi phối.

| Quyết định | Điều kiện đề xuất |
|---|---|
| Chặn do lỗi kỹ thuật | Bất kỳ vi phạm xác nhận nào của cận tất định, dùng dữ liệu tương lai trong decode, hoặc thiếu hạng làm tròn. Giữ phản ví dụ, sửa lỗi và kiểm lại ca lỗi trước khi đánh giá khoa học. |
| PASS theo token | Không vi phạm, không bỏ mẫu, trung vị tỷ số cận trên sai số giảm ít nhất 2× so với T5 cùng cấu hình ở cả 130M và 370M, p90 không tăng. |
| PASS theo chunk | Cùng điều kiện cho chuẩn Frobenius toàn chunk, so với T5 gộp trên cùng đoạn. Công bố riêng từng mục tiêu. |
| PARTIAL | Chỉ cải thiện ở một cỡ mô hình, mức giảm dưới 2× hoặc chi phí triển khai cao. Thử chiếu theo nhóm hoặc giữ phần lỗi lớn nhất, kèm cận phần bỏ đi. |
| NOT YET | Chưa xác nhận số học, thiếu đối chứng ghép cặp hoặc thiếu dữ liệu để tách nguyên nhân. |
| FAIL | Chỉ khi kết quả rất tiêu cực sau khi rà mã, đơn vị, chiều, chỉ số, baseline và ít nhất một thiết lập khác. Không đổi mục tiêu ban đầu sau khi xem kết quả. |
| Tuyên bố về hệ thống | Cần đo kernel hợp nhất hoặc đường phục vụ thực, tính đủ byte cho scale, phần dư và buffer, so với replay ngắn trên cùng thiết bị. Theo dõi riêng ngưỡng chi phí tăng tối đa 30% của P7. |

Nếu cận toán học hữu ích nhưng quá đắt, giữ kết quả cho kiểm toán ngoại tuyến. Hướng phụ R3 thử checkpoint lượng tử hóa và replay ngắn với cận sai số checkpoint nhân tích suy giảm cộng lỗi buffer. Chưa có số cho R3 trong mốc nguồn. Các hướng O1, O2, O4, R2b–g và R3a–c giữ ID cũ để tránh trùng job.

## Bàn giao

Bản thảo phù hợp nhất hiện nay xoay quanh chứng nhận bộ nhớ trạng thái và tính nhất quán prefill/decode có sai số bị chặn. [Kế hoạch bài gốc](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/reports/FINAL_REPORT.md) có các số tổng lịch sử ở một số mục. Dùng [RESULTS.md](RESULTS.md) và mốc D9–D11 khi trích số. Còn thiếu xác nhận C4, đối chứng DSQ đúng công thức, đánh giá replay trong điều kiện tương đương và đo triển khai.

**Sao chép nguyên đoạn sau vào phiên mới.**

```text
Tiếp tục riêng Bài số 3 CASS-Q trong repo lhaochen118-ship-it/QuantizeMath.
Đọc ideas/07-cass-q/README.md, RESULTS.md, check_c4.py và docs/RULES.md
trên nhánh research/minimax-rotation-feedback trước khi mở cây làm việc riêng
cho nhánh mã nguồn research/cassq-v1. Mốc đối chiếu lịch sử là
67ee02b25884668a0eb2f361cabcbea710b64a88. Nếu HEAD đã tiến, rà phần mới trước.
Đọc research/cassq/{HANDOFF,DECISION_LOG,PROOF_LEDGER,PRIOR_ART_AUDIT,
NEXT_RUNS,REPRODUCE}.md và kiểm scripts/verify_claims.py, kể cả missing.
Không chạy lại benchmark có số hợp lệ. Giữ độc lập với các bài GPTQ.

Ưu tiên C4/O8. Ghi dự đoán, tiêu chí và cách gộp trước khi thử. Chứng minh
cận Gram theo chunk và cận chiếu sai số cục bộ có dấu theo token, gồm phần dư
và làm tròn. Viết kiểm thử số học trước. Chỉ chạy phần C4 còn thiếu, tái sử
dụng đầu vào và đối chứng. Dùng 130M outputs + realized INT8 RN làm thiết lập
chính, 370M làm xác nhận. Không dùng trạng thái chính xác để tính cận.
Báo riêng từng mục tiêu, số vi phạm, ca dự phòng, độ chặt, chi phí và số ca.
Tra prior art trước khi nhận tính mới. Ghi dữ liệu thô, mã kiểm số, lệnh,
môi trường, checksum, seed và việc còn mở. Không tạo PR khi chưa được yêu cầu.
Trả lời ngắn bằng tiếng Việt.
```
