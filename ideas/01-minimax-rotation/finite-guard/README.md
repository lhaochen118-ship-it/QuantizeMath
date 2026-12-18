# V7.3–V7.4 · Khi nào công thức dither còn đúng trên lưới hữu hạn?

## Trực giác

Một bước đủ lớn tránh tràn nhưng cũng làm sai số làm tròn lớn hơn. Nếu luôn lấy chặn xấu nhất của mọi trục thì ta có thể mất phần lớn lợi thế do phép quay. Mục tiêu là tính đúng khoảng dự phòng theo từng cột.

## Công thức

Đặt $a=wR^\top$, $C$ tam giác dưới đường chéo 1, xử lý từ phải sang trái. Với mã nguyên từ $-k$ đến $k$, $k=2^{b-1}-1$, bước $\Delta$ và dither đều độc lập, [mệnh đề F](../../../docs/FINITE_GUARD.md) cho điều kiện cần và đủ để gần như chắc chắn không tràn

$$|a_j|/\Delta+\tfrac12\sum_{i>j}|C_{ij}|\le k \quad\forall j.$$

Thật vậy, mỗi sai số trước nằm trong khoảng nửa bước và có thể đồng thời gần đầu mút bất lợi với xác suất dương. Khi mọi $m_j=k-\tfrac12\sum_{i>j}|C_{ij}|>0$, chọn $\Delta\ge \max_j |a_j|/m_j$. Nếu bằng 0 cần $a_j=0$, nếu âm vô nghiệm. Lỗi kỳ vọng một hàng là $\Delta^2\operatorname{tr}(CRG R^\top C^\top)/12$ với $G$ là Gram đích. Bỏ hệ số bước khi nó đổi theo phép quay có thể đảo thứ hạng.

## Bằng chứng

[24/24 cấu hình mỗi phương pháp](../../../experiments/results/angular/summary.md) khớp dung sai trace. Chặn theo cột giảm trung vị 71,455% MSE so với chặn chung, vẫn tốn 1,3271 lần MSE của absmax thông thường. Dữ liệu về MSE tuyến tính trên sáu lớp Smol, không đánh giá PPL.

## Thực thi

Từ [pivot_grid.py](../../../experiments/pivot_grid.py), tính margin, làm tròn scale FP16 **lên**, sinh dither từ seed trong header và đóng gói. Kiểm clipping, decoder độc lập, byte và sai lệch so với kỳ vọng. Seed hữu hạn mô phỏng luật liên tục. [Kế hoạch](../../../docs/PIVOT_TIGHT_FREEZE.md) và [lệnh](../../../docs/ANGULAR_REPRO.md).

## Điều kiện quyết định

PASS kiểm đại số và trace, PARTIAL về chất lượng thực tế. Khi hồi tiếp vượt biên nhóm phải cộng cả phần ngoài nhóm. Không dùng riêng chặn này làm mặc định cho GPTQ trước khi so lại cùng byte, cùng dữ liệu và cách kiểm soát clipping.

## Bàn giao

> Đọc lhaochen118-ship-it/QuantizeMath tại research/minimax-rotation-feedback, thư mục ideas/01-minimax-rotation/finite-guard và mệnh đề F. Xác định bước nào cần dither độc lập. Không chạy lại V7.3–7.4. Ghi rõ mọi thay đổi về scale hay quy tắc clipping.
