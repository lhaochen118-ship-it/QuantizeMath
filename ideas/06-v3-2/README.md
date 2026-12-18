# 06 · V3.2 · Khởi tạo phép quay bằng Procrustes

**Phép thử tách tác dụng của điểm bắt đầu trong bài 2.** Giữ nguyên mã, scale, metric và sáu bước tối ưu. Với phép quay toàn chiều trên Pythia-14M, thay ma trận đơn vị bằng nghiệm Procrustes giúp giảm MSE ở mọi cặp đã đo. Đây là kết quả thăm dò trên tập đã xem và phép quay toàn chiều có chi phí lưu cao.

## Trực giác

Một thử nghiệm [V3](../05-v3/README.md) có kết quả đáng chú ý. Tối ưu có xét activation từ $I$ thường thua một phép quay Procrustes chỉ nhìn trọng số. Damping mạnh đưa vào hàm mất mát một thành phần tỉ lệ với bình phương khoảng cách Frobenius. Procrustes có thể giải chính xác thành phần đó ngay khi bắt đầu. Khi chỉ có sáu bước, dành chúng cho phần phụ thuộc activation có thể hiệu quả hơn.

Ba đối chứng trả lời ba câu hỏi. So `warm` với `proc` đo giá trị của sáu bước sau Procrustes. So `warm` với `full` đo giá trị của việc đổi khởi tạo khi giữ sáu bước. So `warm` với `matched` đo tổng tác dụng của phép quay và quá trình tối ưu.

## Công thức

Cho $W\in\mathbb R^{512\times128}$ và $X\in\mathbb R^{n\times128}$. Đặt $S=X^\top X/n$, $u=\operatorname{tr}(S)/128$, $A=S+uI$. Dùng GPTQ từ cột cuối về đầu, lưới đối xứng $[-K,K]$ với $K=2^{b-1}-1$, một scale absmax mỗi hàng. Sau refit ban đầu và bốn lượt cập nhật mã kèm refit, cố định $M=\operatorname{diag}(s)Z$ là `matched`. Với $E=MR-W$,

$$
f(R)=\operatorname{tr}(EAE^\top)=\|XE^\top\|_F^2/n+u\|MR-W\|_F^2,
\qquad R^\top R=I.
$$

**Khởi tạo.** Khai triển thành phần đẳng hướng cho

$$
\|MR-W\|_F^2=\|M\|_F^2+\|W\|_F^2-2\operatorname{tr}(R^\top M^\top W).
$$

Nếu $M^\top W=U\Sigma V^\top$, trace cần cực đại là tổng các trị kỳ dị nhân phần tử chéo của $U^\top RV$. Mỗi phần tử chéo không vượt quá 1. Chọn $R_0=UV^\top$ đạt đồng thời các cận. Khi thiếu hạng, nghiệm có thể không duy nhất. Mã dùng nhóm trực giao $O(d)$ nên có thể cho định thức âm. Không tự động ép định thức thành $+1$.

**Sáu bước theo metric.** Đặt $G=M^\top(MR-W)A$ và $P=\operatorname{polar}(R-G/L)$, $D=P-R$. Chấp nhận khi

$$
\operatorname{tr}(MDAD^\top M^\top)\le0.9L\|D\|_F^2+\epsilon,
\qquad \epsilon=10^{-14}\max(1,f(R_0)).
$$

Từ tính chất chiếu gần nhất, $2\langle G,D\rangle\le-L\|D\|_F^2$. Khai triển bậc hai cho $f(P)-f(R)\le-0.1L\|D\|_F^2+\epsilon$. Chứng minh chỉ kiểm mức giảm trên từng quỹ đạo. Hai quỹ đạo có thể tới hai nghiệm khác nhau khi dừng sớm. Nếu $A$ là bội dương của $I$, Procrustes đã tối ưu toàn cục cho bài toán cố định $M$. Đây là đối chứng toán học nên thử trước khi triển khai.

## Bằng chứng

[Giao thức V3.2](../../docs/ROTATION_V32_FREEZE.md) được viết sau khi xem kết quả `full` của V3. Cùng Pythia-14M, sáu MLP up, 3 và 4 bit, $n=256,512$, Tiny Shakespeare tại offset hiệu chuẩn 32768, 49152, 65536. Test 2 048 token Tiny Shakespeare từ 98304 và 2 048 token đầu WikiText-2 raw test. Mỗi tập có 72 khóa ghép cặp dùng chung dữ liệu. MSE là năng lượng lỗi đầu ra trước GELU chia năng lượng đầu ra tuyến tính gốc, tính trên activation mô hình gốc.

| Mới / mốc | Tiny Shakespeare | WikiText-2 |
| --- | ---: | ---: |
| full / proc | 31/72 · −1,265% | 9/72 · −5,545% |
| warm / proc | 72/72 · +6,475% | 72/72 · +3,163% |
| warm / full | 72/72 · +6,208% | 72/72 · +8,233% |
| warm / matched | 72/72 · +14,653% | 72/72 · +16,497% |

Mỗi ô ghi số cặp thắng và trung vị $100(1-L_{\rm mới}/L_{\rm mốc})$. PPL được đo trên 16 chuỗi 128 token mỗi tập, bỏ target đầu mỗi chuỗi, thay cả sáu up projection cùng lúc với hiệu chuẩn $n=512$ tại 32768. NLL lấy trung bình trước khi tính exp.

| Tập | Bit | PPL proc | PPL full | PPL warm |
| --- | ---: | ---: | ---: | ---: |
| Tiny | 3 | 317,204 | 308,473 | 310,735 |
| Tiny | 4 | 214,680 | 214,929 | 213,909 |
| Wiki | 3 | 538,092 | 557,367 | 537,267 |
| Wiki | 4 | 320,092 | 325,531 | 319,733 |

Warm thắng proc 4/4 về PPL. Trên Tiny 3 bit, full vẫn đạt PPL thấp hơn warm. Nếu lưu $R$ đặc FP16, chi phí tăng $16\cdot128^2/(512\cdot128)=4$ bit trên mỗi trọng số, so với 0,5 bit với khối 16. Đây là ước tính dung lượng. Kết quả MSE và PPL dùng FP64 và chưa kiểm đóng gói full.

## Thực thi

Dùng [mã V3.2](../../experiments/finite_warm.py), [bộ tối ưu chung](../../qcalib/finite_rotation.py) và [forward](../../experiments/pythia_cpu.py). Tái dùng số đối chứng đã lưu. Mã giả cho một cấu hình như sau.

```text
key = (start, n, bits, layer)
S = X.T @ X / n
A = S + mean(diag(S)) * I
C = reverse_both_axes(feedback_matrix(reverse_both_axes(A)))
Q, _, s, _ = quantize(W, C, I, bits=bits)
M, _ = fit_codes(W, Q, s, A, 2**(bits-1)-1)
R0 = polar_block(M.T @ W, width=128)
assert close(R0.T @ R0, I)
R, trace = refine_rotation(W, M, A, width=128, steps=6, initial=R0)
assert length(trace) == 7
assert close(trace[0], stored_ridge_loss("proc", key))
assert max(diff(trace)) < 1e-9
assert close(trace[6], loss(M @ R - W, A))
record(key, trace, M @ R)
```

Ở mỗi bước, `refine_rotation` đặt lại $L$ bằng tích hai trung bình đường chéo của $M^\top M$ và $A$, sau đó nhân đôi đến khi đạt điều kiện, tối đa 60 lần thử. Nếu tích ban đầu bằng 0 hàm trả ngay điểm khởi tạo. Khi kiểm biến thể theo khối, cả $R_0$ và mọi phép chiếu phải cùng phân hoạch. Cắt khối từ một nghiệm full nói chung sẽ phá trực giao.

**Lỗi lịch sử đã sửa.** Log ban đầu tính bước 0 tại $I$ dù thuật toán khởi tạo từ Procrustes. [Bản cũ](../../experiments/results/rotation3/v32_initial_trace_original.json) còn lưu để kiểm tra. [Đối chiếu trên calibration](../../experiments/finite_trace_audit.py) xác nhận bước 1–6 giữ nguyên và bước 0 đã khớp proc cho cả 72 cấu hình. Không chạy lại script sửa lịch sử trên kết quả hiện tại.

Kiểm từ thư mục gốc bằng [audit](../../experiments/finite_audit.py), dùng [V3](../../experiments/results/rotation3/v3.json) cho MSE proc và full, [V3.1](../../experiments/results/rotation3/v31.json) cho NLL proc, [V3.2](../../experiments/results/rotation3/v32.json) cho warm. [Báo cáo tổng](../../docs/QuantizeMath_V3.md) có hash đầu vào qua JSON, phiên bản và lệnh gốc.

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python experiments/finite_audit.py | diff -u experiments/results/rotation3/summary.txt -
```

## Điều kiện quyết định

**Đã chốt.** Trước proc, cần ít nhất 48/72 thắng và giảm trung vị ít nhất 1% trên từng tập, PPL kỳ vọng thắng ít nhất 3/4. Đạt tiêu chí thăm dò. Giữ nguyên kết luận chính của V3 cho block16.

**Giả thuyết mới, chưa chạy.** Nếu lợi ích đến từ việc giải trước phần đẳng hướng, khởi tạo Procrustes ngay trong từng khối 16 vẫn có thể giúp khi giới hạn số bước. Trên checkpoint và văn bản chưa dùng, giữ chung $M,A$ rồi so bốn nhánh $I$, Procrustes khối, $I$ cộng sáu bước và Procrustes khối cộng sáu bước. Lưu cả kết quả sau bước thứ hai. Chốt trước đối chứng chính là hai nhánh sáu bước ở cùng định dạng lưu. So thêm theo ngân sách thời gian thực vì SVD ban đầu có chi phí.

Đề xuất tiêu chí chuyển sang bước đóng gói nếu khởi tạo Procrustes thắng ít nhất 2/3 số cặp và giảm trung vị ít nhất 1% trên từng tập, PPL tốt hơn ít nhất 3/4. Kiểm riêng nghiệm hạng thấp, $A=cI$, sai số trực giao sau lưu và trị kỳ dị nhỏ nhất của $I+R$. Với trị riêng $-1$, [bộ mã Cayley](../03-sign-bit-cayley/README.md) không áp dụng trực tiếp. Ghi tỷ lệ không mã hóa được, tránh loại các ca khó khỏi mẫu. Nếu chỉ full có lợi, giữ full làm đối chứng chất lượng.

## Bàn giao

> Mở [lhaochen118-ship-it/QuantizeMath](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/research/minimax-rotation-feedback) trên nhánh `research/minimax-rotation-feedback`. Đọc `ideas/06-v3-2/README.md`, `docs/RULES.md`, `docs/HANDOFF.md` và `docs/ROTATION_V32_FREEZE.md`. Kiểm bảng warm bằng JSON và xác nhận log bước 0. Không chạy lại pilot hoặc script sửa log cũ. Tra các báo cáo mới hơn rồi khóa phép thử Procrustes khối 16 nếu còn thiếu. Tách giá trị của điểm đầu, số bước, chi phí SVD và khả năng mã hóa. Báo chính xác đối chứng cho từng kết luận bằng tiếng Việt.
