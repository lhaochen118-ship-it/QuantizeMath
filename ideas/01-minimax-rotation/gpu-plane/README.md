# V14 · Ba mặt phẳng bit W3

[Chốt trước](FREEZE.md) · [Kiểm toán](../../../experiments/audit14.py)

## Trực giác

Mỗi nhóm 32 trọng số cần đúng ba từ 32 bit. Đặt bit cùng độ quan trọng vào cùng từ để các lane trong warp có thể đọc cùng địa chỉ. Dùng lại bảng bốn cơ sở V13.

## Công thức

Với $P_b=\sum_{j=0}^{31}2^j((q_j\gg b)\mathbin{\&}1)$, ta có $q_j=\sum_{b=0}^2 2^b ((P_b\gg j)\mathbin{\&}1)$. Ba từ, scale FP16 và 5 bit zero/ID chiếm 117 bit mỗi nhóm. Không có truy cập mã W3 vắt qua biên byte.

## Bằng chứng

[Kaggle T4](../../../experiments/results/angular/schur/plane.json) so [Graph V13](../../../experiments/results/angular/schur/graph.json). Tỷ số tốc độ theo thứ tự shape trong JSON là 1,024, 1,043, 1,141, 1,161, 1,116 và 1,198. Thắng 6/6 so Graph, nhưng chỉ 2/6 so dense FP16. Sai số tương đối FP32 dưới 0,000001.

## Thực thi

[Triton](../../../experiments/kaggle/qm14_plane.py) dùng một chương trình cho mỗi hàng, bốn warp. Seed 1337, input tổng hợp, cùng phiên bản Torch và Triton như V13. Dùng p50 thời gian CUDA Graph có quay, mỗi mẫu trung bình 50 replay, 31 mẫu. Cột thứ hai là core để chẩn đoán. Lần khởi chạy đầu thiếu cấp phát tensor đầu ra, đã sửa trước khi thu số.

## Điều kiện quyết định

PASS theo tiêu chí so Graph. Đối chứng khác phiên nên không đủ kết luận chênh nhỏ là bền vững. Xem phép đo đồng phiên ở [GPU ghép projection](../gpu-fused/README.md).

## Bàn giao

> Trong QuantizeMath nhánh research/minimax-rotation-feedback, đọc gpu-plane và gpu-fused. Giữ tách riêng thời gian GEMV và tốc độ sinh token.
