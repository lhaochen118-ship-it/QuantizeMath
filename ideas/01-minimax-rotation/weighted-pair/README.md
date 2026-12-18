# V13 · Hai hàng có trọng số khác nhau

[Chốt](FREEZE.md) · [Mã nguồn Kaggle CPU](../../../experiments/kaggle/qm13_cpu.py) · [Kết quả](../../../experiments/results/angular/schur/phase.json) · [Đối chiếu tài liệu](NOVELTY.md)

## Trực giác

V10.1 giả sử hai hàng quan trọng như nhau. Hai hàng có norm khác nhau nhưng được bảo toàn độ dài sau giải mã thì mất mát bình phương tự nhiên sẽ ưu tiên hàng lớn. Cần kiểm tra phép quay chung có giữ nguyên góc khó nhất hay không.

## Công thức

Giữ lưới biên [V10.1](../pair-circle/README.md) ở hai chiều với q nguyên dương. Cho trọng số $p,1-p$ không âm tổng một, góc thật lệch góc mã một lượng $\theta$ quy về $[0,\pi]$. Phép quay chung chọn pha tự do. Phần tích vô hướng của loss là phần thực của một pha nhân với $p+(1-p)e^{i\theta}$. Tối đa theo pha được độ lớn của số này. Vì thế chi phí tối ưu bằng
$$
F_p(\theta)=2-2\sqrt{1-4p(1-p)\sin^2(\theta/2)}.
$$
Nếu $0<p<1$ chi phí tăng theo độ lệch. Vì vậy khe cực đại của tập hiệu không đổi, $m=\arctan(1/(2q-1))$. Kết quả minimax là $F_p(m/2)$ và giới hạn nhân $q^2$ bằng $p(1-p)/16$. Tại hai đầu p bằng 0 hoặc 1, giá trị bằng 0 vì chỉ còn một hàng cần khớp. Với độ dài hàng $a,b$ cố định dương, mất mát tổng không chuẩn hóa thu được bằng nhân $a^2+b^2$ và đặt $p=a^2/(a^2+b^2)$. Không áp dụng nguyên công thức khi decoder được thay độ dài tùy ý.

## Bằng chứng

Kaggle CPU kiểm 21 cặp q và p. Từng cặp kiểm 257 vị trí góc tương đối và một điểm xấu dự đoán. Đối chứng **không xây tập hiệu** và không dùng công thức khe để giải tối ưu tại từng góc. Các điểm lưới không vượt cận và mọi điểm chứng đạt cận trong $10^{-11}$. Đó là kiểm tra độc lập về cách tính. Một lưới hữu hạn không chứng minh supremum trên miền liên tục.

## Thực thi

Xây các tia bằng điểm nguyên, sắp góc và lấy trung điểm các tia liên tiếp. Ghép hai phân hoạch Voronoi khi một hàng lệch góc β. Trong mỗi khoảng, tra tia gần nhất cho từng hàng bằng cây tìm kiếm tại trung điểm. Hai tia cố định trên khoảng nên cực trị của tích vô hướng có trọng số chỉ cần xét pha tối ưu tự do nằm trong khoảng hoặc hai đầu mút. Lấy cực trị trên mọi khoảng rồi đối chiếu. Kiểm góc nối vòng và trường hợp hai khoảng có điểm biên chung.

## Điều kiện quyết định

PASS kiểm số. Kết quả là hệ quả đơn giản sau V10.1. Chưa xác nhận tính mới bởi chuyên gia bên ngoài. Không đếm riêng công thức cộng hai pha như một đóng góp.

## Bàn giao

> Đọc lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback tại ideas/01-minimax-rotation/weighted-pair. Đọc bảng đối chiếu trước khi tuyên bố tính mới, giữ độc lập kiểm tra đại số và tra cứu tiền lệ.
