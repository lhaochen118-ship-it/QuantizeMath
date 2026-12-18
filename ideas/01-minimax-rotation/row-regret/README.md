# V9.1 · Minimax regret giữa các hàng đã lượng tử hóa

[Chốt trước](FREEZE.md) · [Mã](../../../qcalib/schur_bank.py) · [Kiểm số](../../../experiments/schur_checks.py) · [Thăm dò bán kính](SENSITIVITY.md) · [Kết quả](../../../experiments/results/angular/schur)

## Trực giác

Cho cùng một hàng, ba encoder tạo ra ba sai số khác nhau. Nếu Gram trên miền đích không đúng bằng Gram hiệu chuẩn, chọn sai số nhỏ nhất theo hiệu chuẩn có thể làm mất lợi thế so với ứng viên tốt nhất trên miền đích. Bài toán quyết định hữu hạn này có nghiệm chính xác mà không phải giải tối ưu ma trận kích thước hàng nghìn.

## Công thức

Xem sai số $e_i$ dưới dạng cột. Với $H\succ0$ và $0\le\rho<1$, xét $(1-\rho)H\preceq T\preceq(1+\rho)H$. Đặt $G_{ij}=e_i^\top H e_j$. Mục tiêu của một hàng là
$$
\min_i\sup_T\left(e_i^\top T e_i-\min_j e_j^\top T e_j\right).
$$
Cho $a=G_{ii}, b=G_{jj}, c=G_{ij}$. Giá trị đối kháng của i là
$$
r_i=\max_j\left[a-b+\rho\sqrt{(a-b)^2+4(ab-c^2)}\right].
$$

**Chứng minh.** Đổi thứ tự sup và max hữu hạn. Viết $T=H^{1/2}(I+\rho U)H^{1/2}$ với U đối xứng và chuẩn toán tử không quá 1. Với $x=H^{1/2}e_i,y=H^{1/2}e_j$, hạng có U bằng $\rho\operatorname{tr}(U D)$ với $D=xx^\top-yy^\top$. Trong cơ sở riêng của D, từng phần tử chéo của U có trị tuyệt đối không quá 1. Chọn U là dấu phổ của D để đạt tổng trị tuyệt đối các trị riêng nhân $\rho$. Hai trị riêng có thể khác 0 của D có tổng $a-b$ và tích $c^2-ab\le0$, kể cả khi một trị riêng bằng 0. Suy ra biểu thức trên. Trường hợp $j=i$ cho giá trị đúng bằng 0. Tính cả tích chéo trong G, chỉ chọn theo norm có thể bỏ thông tin góc.

**Giới hạn định lý.** Với hai lựa chọn có $a\le b$, hạng căn đối xứng nên ứng viên a luôn có regret nhỏ hơn hoặc bằng b. Muốn đảo thứ tự thật sự cần ít nhất ba ứng viên. Quy tắc theo hàng cho nghiệm minimax của tổng khi mỗi hàng có thể gặp T riêng. Nếu mọi hàng cùng một T, tổng các sup là cận trên, chưa chắc đạt đồng thời. Miền phổ đặt trước là một mô hình độ bất định. Chưa có chứng minh Gram test thực thuộc miền đó.

## Bằng chứng

M chọn trên C, S, R từ [V9](../schur-bank/README.md) với $\rho=0.25$. U chỉ chọn giữa C và S theo H, không có R. M thắng U 4/4 cặp sách, trung vị giảm PPL 9,5415%. Phần tăng này lẫn hiệu quả đưa R vào tập ứng viên. M chỉ hơn R ở 3/4, trung vị 0,0694%, còn 2/4 khi đòi giữ dấu sau mọi phép bỏ một chuỗi. Kiểm số so 2.304 cặp với ma trận đối kháng đạt cực trị.

**Ablation quyết định.** So với chọn nhỏ nhất theo H trong cùng tập ba ứng viên, M đổi **0/155.520** hàng trên Smol và **2/304.128** hàng trên Qwen. Tăng bán kính trên mẫu cố định mỗi 16 hàng, không chấm lại PPL. Tại 0,50 và 0,75 không đổi hàng nào trong mẫu. Tại 0,99 chỉ đổi 2/9.720 và 1/19.008. Xem [mã](../../../experiments/schur_sensitivity.py), [Smol](../../../experiments/results/angular/schur/smol_radii.json), [Qwen](../../../experiments/results/angular/schur/qwen_radii.json). Không có cơ sở coi đây là nguồn lợi chính.

## Thực thi

Giải mã mỗi ứng viên bằng cùng định dạng. Tính G trên từng hàng, kẹp riêng sai số âm do làm tròn trong $ab-c^2$, đặt đường chéo regret bằng 0. Lấy argmin và chép nguyên hàng, kể cả scale và metadata. Kiểm lại vector đã giải mã. Không truyền thêm ID cho cả hàng.

## Điều kiện quyết định

PASS phép tính và so sánh M với U. PARTIAL về lợi ích riêng của minimax regret. Giữ R làm phương pháp chính. Nếu đổi tập ứng viên, phải đối chứng lại với argmin trên cùng tập. Không dùng việc trùng quyết định làm bằng chứng về tính đúng của miền bất định.

## Bàn giao

> Đọc lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback tại ideas/01-minimax-rotation/row-regret. Kiểm cận khi dùng chung T toàn lớp. Đọc cả kết quả âm trong SENSITIVITY.md và dữ liệu radii. Không chọn radius qua test.
