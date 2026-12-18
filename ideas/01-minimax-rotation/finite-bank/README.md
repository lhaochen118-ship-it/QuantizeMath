# V15 · Tinh chỉnh Cayley sau danh sách chung

[Chốt](FREEZE.md) · [Kiểm toán](../../../experiments/audit15.py)

## Trực giác

Khi r cố định, V14 cho danh sách quay chung phủ đến bán kính nhỏ hơn lưới biên. Dùng số bit phụ trên từng hàng để tinh chỉnh quanh tia đã chọn.

## Công thức

Đặt $\rho=q^{-d/(d-1)}$. V14 chọn một trong $O_{d,r}(1+\log q)$ phép quay chung cho sai số chuẩn từng hàng $O_{d,r}(\rho)$. Trong hệ đã quay, ký hiệu đích y và mã v. Lấy j có $|y_j|$ lớn nhất. Khi sai số nhỏ, $|v_j+y_j|\ge 1/\sqrt d$. Đặt $w_j=0$, $w_{-j}=(v-y)_{-j}/(v_j+y_j)$ và $T=e_jw^\top-we_j^\top$. Như [V10](../sharing-limit/README.md), Cayley $(I-T)^{-1}(I+T)$ đưa v đến y, 2-Lipschitz theo w. Phủ hộp cỡ $\rho$ trong từng chart bằng lưới m điểm mỗi chiều, thêm identity, cần $K=1+dm^{d-1}$ địa chỉ và cho lỗi bình phương $O_{d,r}(\rho^2K^{-2/(d-1)})$. Với q nhỏ hữu hạn chọn tia trục cùng dấu j và tăng hằng số. Cận này dành cho hai tầng chọn ID, không tính K như tổng số phép quay bao gồm tầng chung.

## Bằng chứng

12/12 cấu hình đạt chốt. Trung vị tỷ lệ giảm theo điểm trong từng cấu hình nằm từ 75,34% tới 91,09%. Dùng thêm rất nhiều địa chỉ, không phải thí nghiệm cùng byte.

## Thực thi

[Mã](../../../experiments/kaggle/qm15_bank.py), [số liệu](../../../experiments/results/angular/schur/bank15.json) khóa refine. Dùng tám phép Haar, chọn pha tốt cho từng điểm riêng, thử lưới 17 mức mỗi tọa độ trong đoạn đối xứng bán kính ρ và giữ nghiệm cũ. Kiểm trực giao và nghiệm liên tục. Đây là smoke test r=1 cho bước tinh chỉnh, không kiểm định lý đồng thời nhiều hàng.

## Điều kiện quyết định

PASS bước tinh chỉnh. Với nhiều hàng phải chọn cùng pha ban đầu và chặn miền w bằng hằng số phụ thuộc r, không chuyển số thực nghiệm r=1 sang r>1.

## Bàn giao

> QuantizeMath, nhánh research/minimax-rotation-feedback. Đọc B15 trước khi tăng số bit. Tách chi phí danh sách chung, ID, scale và số phép nhân.
