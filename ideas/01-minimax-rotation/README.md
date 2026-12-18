# 01 · Minimax Rotation — trục chính của paper 1

**Cập nhật V9–V10.** Ưu tiên [chọn cơ sở theo hàng](schur-bank/README.md) với [đối chứng dùng chung](shared-control/README.md) và [đối chứng đóng gói chặt](compact-coset/README.md). PPL tốt hơn đối chứng dùng chung 9/10 ca mô tả trên hai checkpoint, gồm các lượt xác nhận riêng. So dịch lưới cùng 117 bit/nhóm thắng 6/6, trung vị giảm 6,6970%. [Minimax regret](row-regret/README.md) gần như không thay quyết định so với chọn lỗi nhỏ nhất. [V10](sharing-limit/README.md) nêu bài toán trường hợp xấu nhất trên lưới hữu hạn, tách khỏi định lý P về dither. Dùng [audit](../../experiments/schur_audit.py) trên dữ liệu đã lưu. Các ghi chú V7–V8 dưới đây giữ vai trò lịch sử.


**Quyết định ngày 18/12/2026.** Dẫn bài bằng giá của việc học và lưu một phép quay. Dùng [GPTQ Calibration](../02-gptq-calibration/README.md) để mô tả dữ liệu đầu vào và kiểm tra độ nhạy với cách ước lượng. Giữ hai nhánh [Stein](../09-stein-gptq/README.md) và [CV](../10-cv-damping/README.md) ở vai trò bổ trợ. Bản tiếng Anh nằm ở [ROTATION_PAPER.md](../../docs/ROTATION_PAPER.md). Đọc cả [lượt phản biện AI](AI_REVIEW.md), không xem đây là xác nhận của reviewer bên ngoài.

Mục tiêu hiện hành là 90% khả năng được nhận tại NeurIPS. Mọi kết quả được đánh giá theo thí nghiệm và phạm vi định lý, chưa có mô hình xác suất nhận bài đã hiệu chuẩn.

## Trực giác

Giả sử hai kênh có năng lượng 1 và 16, không tương quan. Làm tròn với nhiễu độc lập cùng phương sai cho chi phí tỷ lệ 17. Nếu quay để phương sai đầu là 4, hồi tiếp phần có thể dự báo của tọa độ kia thì phần còn lại cũng là 4, tổng 8. Vì định thức vẫn bằng 16, đây là mức tốt nhất theo AM–GM. Hai câu hỏi xuất hiện ngay. Làm sao biết phải quay theo hướng nào từ ít mẫu? Nếu decoder chỉ nhận vài bit, nó có thể tái tạo một hướng đủ tốt không?

Ở $d$ chiều, để lưu một phép quay tùy ý cần mô tả nhiều góc. Mục tiêu của ta chỉ yêu cầu các phương sai có điều kiện trong một khối bằng nhau. Tích của chúng đã cố định. Khối rộng $b$ chỉ còn $b-1$ điều kiện cân bằng. Số chiều này xuất hiện ở cả cận trên và phản ví dụ cho mọi codebook. Đây là điểm nên đặt lên đầu bài.

## Công thức

Cho $n$ hàng calibration, $d$ chiều, moment hai của test $\Sigma$. Với phân hoạch liên tiếp cố định $\mathcal P$, $R$ trực giao trong từng khối, $C$ tam giác dưới có đường chéo 1, xử lý cột từ cuối về đầu. $F=CR$. Dưới dither trừ độc lập, lưới vô hạn, bước cố định, chuẩn hóa theo oracle cùng partition,

$$
\ell_\Sigma(F)=\frac{\operatorname{tr}(F\Sigma F^\top)}
{\sum_{J\in\mathcal P} b_J\det(\Sigma_{J\mid <J})^{1/b_J}}.
$$

$\Sigma_{J\mid <J}$ là Schur complement sau khi loại những khối trước. Đổi partition có thể đổi mẫu số. Với Gram proxy $Q$ và $L=\operatorname{chol}(RQR^\top)$, chọn $C=\operatorname{diag}(L_{ii})L^{-1}$. Khi đó $C R Q R^\top C^\top$ chéo với pivot $L_{ii}^2$. Mọi lựa chọn $C$ khác thêm các bình phương ngoài đường chéo của $CL$. Bài toán còn lại là chọn $R$.

Đặt $k=|\mathcal P|$, $s=d-k$, $K$ giới hạn condition number, $B$ tổng bit chỉ mục phép quay. Với $d,K_0$ cố định, $K\le K_0$, $n\ge1$,

$$
V-1\asymp_{d,K_0}
\min\{(K-1)^2,1/n\}+(K-1)^2 2^{-2B/s}.
$$

Bỏ hạng thứ hai khi $s=0$. Khi $K>1$ cố định, cân bằng hai hạng cho $B\approx(s/2)\log_2 n$ cộng một hằng số. Đây là quy luật bậc, không dự đoán số bit vận hành tối ưu khi hằng số còn lớn. $B$ chỉ mua chỉ mục từ danh sách công khai thiết kế trước dữ liệu. Không tính đó là số bit mỗi trọng số. Giữa $B$ và dữ liệu không được có kênh phụ.

**Miền đúng.** Cận hai phía cho Gaussian, hoặc minimax lấy supremum trên cả lớp luật bán kính dương chưa biết có chứa Gaussian. Không đúng nếu phát biểu riêng cho từng luật bán kính cố định đã biết. Ví dụ với bán kính cố định $\sqrt d$ có thể giải phương trình tuyến tính theo $\Sigma^{-1}$ từ đủ quan sát chính xác. Xem [phản biện](AI_REVIEW.md).

## Bằng chứng

| Câu hỏi | Kết luận cần nhớ | Nguồn |
|---|---|---|
| Phổ không chặn, Gaussian | T2 cho minimax chính xác với partition cố định, vô hạn khi $n\le d$ với $d\ge2$. Tại $n=d+1$, full block hiệu chỉnh tiến tới $e$, plug-in tăng như $d^2/(2e)$ | [Chứng minh gốc](../../docs/QuantizeMath_Research.md), [chứng minh thứ hai](../../docs/rotation_proof_audit.md) |
| Phổ có chặn | B1–B3 cho tốc độ và hằng số bậc nhất. B4 giải thích thiên lệch của damping cố định trong full block | [B1–B6](../../docs/BOUNDED_THEORY.md) |
| Cỡ mẫu không đi kèm thông tin bán kính đáng tin | Với bán kính dương, A1 quy về quan sát hướng. Chi phí hằng số tăng $(d+2)/d$. Cho phép khối lượng bất kỳ tại 0 thì B1 cho phản ví dụ | [A1–A6](../../docs/ANGULAR_THEORY.md) |
| Ngân sách theo cặp | Cận đồng đều theo số cặp, có phụ thuộc phổ tường minh | [V7](../../docs/ROTATION_BITS.md) |
| Ngân sách khối tùy ý | P2 dùng prior spike ngẫu nhiên. P3 mã hóa đường cung. P4 chuyển từ proxy sang target | [Định lý P](../../docs/PIVOT_THEOREM.md) |
| Lưới hữu hạn | Bước bảo đảm không clipping có thể quá thô. Cận theo cột hạ chi phí, còn kém absmax về trung vị | [Mệnh đề F](../../docs/FINITE_GUARD.md) |

**Kết quả làm thay đổi quyết định.** Ở V7.2 với 32 bit và biết covariance, mã đường cung chỉ thắng Givens tinh chỉnh 13/128. V8 thay lựa chọn trục bằng một mặt phẳng tọa độ, tăng lên 126/128. Khi $n=256$, V8 chỉ thắng 66/128. Điều này phù hợp với rào cản do ước lượng. Không suy ra lợi thế trên mô hình thực. [Bảng V7](../../experiments/results/angular/summary.md) · [Bảng V8](../../experiments/results/angular/plane.md).

**Chuyển mô hình V8.3.** Trên Qwen cùng bảy ID, giảm MSE trung vị 0,254%, thắng 8/12. Cả Smol và Qwen dưới ngưỡng 0,5%. Đổi cách chọn ID có thể đảo thứ hạng. Xem [kết quả và phản ví dụ](frame-diversity/README.md).

## Thực thi

| Thư mục tiếp tục | Lấy khi cần |
|---|---|
| [index-budget](index-budget/README.md) | Giá của chỉ mục hữu hạn và cận dưới |
| [finite-guard](finite-guard/README.md) | Điều kiện tránh tràn và kiểm trace |
| [plane-code](plane-code/README.md) | Chứng minh V8, mã trục mới, phản ví dụ vượt K |
| [finite-search](finite-search/README.md) | Gói weight + rotation, đối chứng cùng số lần thử |
| [joint-search](joint-search/README.md) | Khắc phục trùng lặp và tối ưu lỗi xuyên nhóm |
| [frame-diversity](frame-diversity/README.md) | Kiểm chuyển mô hình và chọn hình học trên Qwen |
| [V9 · Phép quay theo hàng và nhóm](schur-bank/README.md) | Giảm PPL sau giải mã G32, chấm lỗi trên Schur |
| [V9.1 · Minimax regret trên hàng](row-regret/README.md) | So sánh các payload hữu hạn khi metric đích chưa biết |
| [V9.2 · Chỉ mục dùng chung](shared-control/README.md) | Cùng basis, clip và số lần đánh giá, chuyển sang WikiText |
| [V9.3 · Nén chặt và lớp dịch](compact-coset/README.md) | So hai cách dùng cùng hai bit trên từng hàng |
| [V10 · Giới hạn chia sẻ](sharing-limit/README.md) | So sánh chính xác số mũ trên lưới hữu hạn |
| [V10.1 · Hai hàng](pair-circle/README.md) | Giá minimax chính xác trong hai chiều |
| [V11 · Ngân sách theo tile](tile-budget/README.md) | Hàng đợi, chưa chạy. Tối ưu cách chia sẻ ID theo số byte |
| [V12 · Chuyển mô hình](scale-transfer/README.md) | Qwen2.5-1.5B ở sáu lớp |
| [V15 Đối chứng tài liệu](paired-docs/README.md) | 32 văn bản, Schur trên Qwen 1.5B |
| [V15 RTN](transfer-rtn/README.md) | Đối chứng không hiệu chuẩn trên 0.5B |
| [V15 CUDA Graph](decode-graph/README.md) | Tốc độ sinh có KV trên T4 |
| [V15 GEMV](real-gemv/README.md) | Projection lớp 14 từ checkpoint công khai |
| [V15 Nhiều hàng](many-rows/README.md) | Từ trường hợp xấu nhất sang tích phân trên cầu |
| [V15 Bảng cố định](fixed-bank/README.md) | Luật hai tham số K và q |
| [V15 Ít cơ sở](few-rotations/README.md) | Kiểm tra lựa chọn riêng từng hàng |
| [V15 Tinh chỉnh](finite-bank/README.md) | Cayley sau phép quay chung |
| [V14 PPL dài](long-ppl/README.md) | Qwen2.5-1.5B, 1024 token mỗi chuỗi |
| [V14 Nén ID chung](shared-pack/README.md) | Đổi hai bit scale lấy ID riêng |
| [V14 Cửa sổ scale](scale-window/README.md) | Đối chứng nén offset cho cả hai phía |
| [V14 Bit plane GPU](gpu-plane/README.md) | Ba mặt phẳng bit trên Tesla T4 |
| [V14 Tile GPU](gpu-tile/README.md) | Tích lũy theo tile không padding |
| [V14 GPU ghép projection](gpu-fused/README.md) | ID trong hai bit thấp của scale |
| [V14 Minimax nhiều chiều](dimension-box/README.md) | Tốc độ tối ưu khi r ≥ d cố định |
| [V13 Qwen 1.5B](full-scale/README.md) | PPL toàn mô hình và tốc độ sinh |
| [V13 GPU](gpu-gemv/README.md) | GEMV nén trên T4 |
| [V13 Cặp có trọng số](weighted-pair/README.md) | Pha tối ưu và tra cứu tiền lệ |
| [V13 Toàn hộp](full-box/README.md) | Tốc độ minimax khi mở rộng tập tia |
| [V13 Danh sách pha](phase-list/README.md) | Dựng tất định và chứng chỉ |
| [V12 CPU · GEMV](packed-gemv/README.md) | Đo trực tiếp trên mã 117 bit |
| [GPTQ Calibration](../02-gptq-calibration/README.md) | Tách riêng lợi ích từ chuẩn hóa hướng và regularization |

```text
freeze law, partition, budget, seed, target split and baselines
estimate Q from calibration only, with stated condition bound
choose a public rotation index by equalizing conditional variances
recover R from index alone, then compute continuous offline C
measure normalized trace in the theoretical experiment
pack and decode separately for finite rounding, measure MSE and then PPL
store all cells, compare paired differences and audit the files
```

Tra [hợp đồng tái lập](../../docs/ANGULAR_REPRO.md). Từ root chỉ chạy kiểm toán khi kết quả đã có.

```bash
python experiments/angular_audit.py
python experiments/plane_audit.py
python experiments/frame_audit.py
```

## Điều kiện quyết định

- **PASS về toán** khi chứng minh chỉ phụ thuộc giả thiết đã nêu, phục hồi phép quay không dùng covariance và kiểm số khớp biên. Chứng minh cần kiểm ưu tiên học thuật riêng. Các test không thay phản biện.
- **PASS ứng dụng** đòi giữ byte, công sức tìm kiếm có đối chứng, kiểm trên checkpoint và miền mới. Không dùng win rate về trace để thay PPL. **PARTIAL** nếu chỉ thắng khi biết target hay trước baseline yếu. **NOT YET** nếu chưa đo throughput hay có khác biệt giữa seed.
- **FAIL** chỉ sau khi xác định phản ví dụ đúng miền hoặc có bằng chứng thực nghiệm rất âm, đã rà lại code, thay setup và giữ tất cả số cũ. Nếu chỉ sai một giả thiết thì sửa phát biểu, không xóa nhánh.
- **Ưu tiên cũ sau V8.** Đánh giá từ mã gọn V8 trong triển khai đầy đủ với cùng byte và cùng số ứng viên khác nhau, so với baseline Givens tối ưu trên cùng loss. Cần một tập mù mới. Kiểm ưu tiên học thuật về GMD và finite-rate feedback trước tuyên bố tính mới. Các khẳng định về tốc độ kernel và mô hình nhiều tỷ tham số còn mở.

## Bàn giao

> Đọc lhaochen118-ship-it/QuantizeMath tại research/minimax-rotation-feedback, bắt đầu với ideas/01-minimax-rotation/README.md, AI_REVIEW.md và nhánh con phù hợp. Đọc RULES và sổ tay ideas. Phân biệt trace dither, số bit chỉ mục, byte thật, MSE và PPL. Không chạy lại cell đã có. Ưu tiên phản biện định lý P và V10, mở rộng đối chứng V9 và đọc tile-budget, giữ hằng số và miền giả thiết tường minh. Mỗi ý tưởng mới cần thư mục riêng, dự đoán trước khi chạy, kiểm toán và push GitHub. Không tự kết luận đạt 90% NeurIPS.
