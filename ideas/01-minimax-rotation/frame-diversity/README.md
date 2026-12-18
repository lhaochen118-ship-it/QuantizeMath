# 01D · Bảy chỉ mục có thực sự cho bảy cơ sở khác nhau?

[Chốt trước](FREEZE.md) · [Mã thử](../../../experiments/frame_transfer.py) · [Audit](../../../experiments/frame_audit.py) · [Dữ liệu](../../../experiments/results/angular/transfer.json) · [Bảng](../../../experiments/results/angular/transfer.md).

## Trực giác

Hai phép quay khác ID có thể chỉ khác dấu của vài trục hoặc thứ tự trục. Với lượng tử từng phần tử đối xứng, cùng một scale absmax và không có hồi tiếp, chúng thường cho cùng trọng số sau giải mã. Nếu muốn bảy lần thử mang bảy thông tin khác nhau, có thể chọn các hệ trục khác xa nhau trước khi tốn công lượng tử hóa. Cần kiểm trên kiến trúc khác vì lợi ích V8.2 trên Smol khá nhỏ.

## Công thức

Đặt các hàng của $R,T\in O(m)$ là $r_i,t_i$. Đo khoảng cách bình phương

$$D^2(R,T)=m-\sum_{i,j}(r_i^\top t_j)^4.$$

**Bổ đề.** $D$ là khoảng cách trên các cơ sở trực chuẩn khi đồng nhất đổi dấu và hoán vị trục. Đặt $P_R$ là phép chiếu trực giao trong không gian các ma trận đối xứng theo tích vô hướng Frobenius lên span của $r_i r_i^\top$ (coi $r_i$ là vector cột khi lấy tích ngoài). Các tích ngoài này trực chuẩn. Vậy $\operatorname{tr}(P_RP_T)=\sum_{ij}(r_i^\top t_j)^4$ và $D=\|P_R-P_T\|_F/\sqrt2$. Bất đẳng thức tam giác suy ra từ chuẩn. Mỗi hàng của $RT^\top$ có tổng bình phương 1, nên tổng lũy thừa bốn bằng 1 chỉ khi có đúng một phần tử độ lớn 1. Suy ra $D=0$ đúng khi hai cơ sở khác nhau bởi hoán vị có dấu. Cauchy cho $D^2\le m-1$. Đây là cách dùng khoảng cách giữa các không gian con để chọn ứng viên. Tính mới chưa được xác nhận.

**Tại sao dùng chọn xa nhất?** Trong tập hữu hạn, bắt đầu từ một điểm rồi chọn điểm có khoảng cách tới tập đã chọn lớn nhất. Sau 7 lượt, bán kính phủ không quá hai lần tối ưu cho 7 tâm. Thêm điểm xa nhất thứ 8 vào lập luận. Tám điểm cách nhau ít nhất bán kính hiện tại. Hai điểm phải chung một trong 7 quả cầu tối ưu, suy ra cận nhờ bất đẳng thức tam giác. Nếu mục tiêu hữu hạn trên tập là $L$-Lipschitz theo $D$, chênh lệch giữa cực tiểu trên tập chọn và trên cả pool không quá $L$ lần bán kính phủ.

**Giới hạn.** Hồi tiếp tam giác phụ thuộc thứ tự trục. Chiếu trực giao trên ma trận đường chéo xóa thứ tự này. Ngay cả khi thứ tự cố định, làm tròn gần biên có thể đổi đột ngột. Vì vậy cận phủ có hiệu lực hình học nhưng điều kiện Lipschitz của MSE chưa được bảo đảm. Không được đánh đồng farthest-first với tối ưu lượng tử. ID 0 là đồng nhất cho Plane, gần đồng nhất cho Givens do chọn tâm khoảng.

**Phản ví dụ hữu hạn với cùng metric.** Chọn $m=4$, $w=(0.4,0.35,3,0)$, $Q=I+0.5(e_1e_2^\top+e_2e_1^\top)$, điều kiện 3. So đồng nhất và hoán vị hai trục đầu. $D=0$, W3 absmax đều có bước 1. Hồi tiếp tối ưu có $C_{21}=-0.5$ ở cả hai thứ tự. Xử lý ngược với đồng nhất làm tròn 0.35 thành 0, đẩy 0.4 lên 0.575 nên giải mã về $(1,0,3,0)$. Đổi thứ tự đẩy 0.35 lên 0.55, giải mã về $(0,1,3,0)$. Tính $eQe^\top$ cho 0.2725 và 0.3225. Vì vậy không tồn tại hằng số Lipschitz hữu hạn dùng chung cho mọi phép quay với khoảng cách này. Đây là giới hạn cụ thể của lập luận độ phủ, chưa phải chứng minh nguyên nhân thống kê của chênh lệch quan sát.

## Bằng chứng

| So sánh trên Qwen | W3 | W4 | Chung | Trung vị giảm MSE |
|---|---:|---:|---:|---:|
| Plane gốc so Givens gốc | 3/6 | 5/6 | 8/12 | +0,254% |
| Plane trải đều so Plane gốc | 3/6 | 2/6 | 5/12 | −0,200% |
| Givens trải đều so Givens gốc | 4/6 | 3/6 | 7/12 | +0,324% |
| Plane trải đều so Givens trải đều | 2/6 | 3/6 | 5/12 | −0,230% |

**PARTIAL cả hai endpoint.** Trung bình khoảng cách bình phương nhỏ nhất tăng từ 0,3068 lên 1,2679 cho Plane, từ 0,0686 lên 0,2201 cho Givens. Cả hai phương pháp dùng 3.814.295 byte ở W3 và 4.359.063 byte ở W4 trên mỗi ma trận. Chọn theo hình học làm thay đổi baseline đủ để đảo dấu lợi thế nhỏ. Không dùng lựa chọn trải đều làm mặc định cho Plane.

[Smoke test](../../../experiments/frame_checks.py) kiểm 1.296 cặp cơ sở với công thức chiếu, 64 trường hợp sinh danh sách và phản ví dụ đổi thứ tự. Không có dò tham số trên test.

## Thực thi

Qwen2.5-0.5B, sáu lớp up, 4864 hàng × 896 cột, 224 nhóm. Mỗi nhóm dùng chỉ mục công khai 32 bit chung giữa các hàng. Mỗi hàng có scale FP16 riêng cho mỗi nhóm. Tính cả header 23 byte. Hai thuật toán có cùng số lần lượng tử hóa trong mỗi phép so sánh. Mỗi nhánh spread cần sinh thêm ứng viên hình học, chi phí sinh không được coi là tương đương.

```text
load 512 cached calibration rows and create separate WikiText teacher inputs
for each layer and public codec:
    construct original seven distinct IDs for every group
    enumerate 24 proposals, merge zero and original IDs, deduplicate
    start at zero and maximize minimum squared distance until seven chosen
    for each bit width and each of the two sets:
        score seven decoded weight candidates on block calibration Gram
        repack group minima, assert identical costs and exact byte count
        use test activations only to score this final payload
```

Dùng [lệnh tái lập](../../../docs/ANGULAR_REPRO.md). Smoke test khoảng cách dùng đồng nhất, hoán vị, đổi dấu, Hadamard và kiểm công thức chiếu độc lập. Lệnh đọc số lưu là `python experiments/frame_audit.py`.

## Điều kiện quyết định

Giữ riêng hai ngưỡng đã đăng ký. Đánh giá chuyển mô hình trên danh sách gốc. Đánh giá chọn theo hình học bằng spread so với start trong cùng Plane. Mỗi endpoint cần ≥8/12 và trung vị ≥0,5%. Tập hợp các lớp dùng chung checkpoint và cửa sổ test. Không diễn giải như 12 phép lặp độc lập. Mọi so sánh đều ở mức output tuyến tính. Tỷ lệ thắng ở đây không dự báo xác suất nhận bài.

## Bàn giao

> Đọc lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback tại ideas/01-minimax-rotation/frame-diversity. Kiểm bảng V8.3 và tách riêng giả thuyết chuyển mô hình với giả thuyết độ phủ. Đừng chọn thêm tham số trên Wiki đã mở. Không kết luận PPL từ MSE. Muốn đổi giả thuyết hãy tạo thư mục mới.
