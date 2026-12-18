# V13 · GEMV trên Kaggle GPU

[Chốt](FREEZE.md) · [Graph](GRAPH.md) · [Word](WORD.md) · [Kết quả gốc](../../../experiments/results/angular/schur/graph.json)

## Trực giác

Đọc ít byte hơn có thể giúp batch 1 nếu chi phí lấy mã, chọn cơ sở và quay đầu vào đủ thấp. CUDA Graph giúp tách chi phí điều phối. Biến thể Word thử giảm số lần tính địa chỉ bằng cách lấy tám mã một lượt.

## Công thức

Với mỗi nhóm g và hàng i, đóng góp là $s_{ig}(q_{ig}-z_{ig})^\top R_{b_{ig}} x_g$. Tính trước bốn đầu vào trên mỗi nhóm, sau đó dùng chỉ số để tra. Graph và Word dùng $32\cdot3+16+3+2=117$ bit. Bản đầu dùng nguyên byte cho zero và ID nên tốn 120 bit. Tỷ số bằng p50 thời gian dense chia p50 thời gian packed gồm quay. Lớn hơn một là nhanh hơn.

## Bằng chứng

Kaggle Tesla T4, seed 1337, đầu vào và mã tổng hợp. FP16 dense được giải từ cùng payload. Sai số chuẩn tương đối packed so với FP32 dưới $3.5\cdot10^{-7}$ ở cả 18 lượt theo hình dạng. Tỷ số trung vị lần lượt 0,488, 0,838 và 0,662. Bản đầu thắng 0/6. Graph thắng 1/6. Word thắng Graph 1/6 và thắng dense cũ 0/6. So sánh Word dùng phiên T4 khác nên chỉ mang tính thăm dò.

| Đầu ra × đầu vào | Graph / tốc độ dense | Word / tốc độ dense |
|---|---:|---:|
|896 × 896|0,507|0,396|
|4864 × 896|0,835|0,655|
|896 × 4864|0,892|0,788|
|1536 × 1536|1,016|0,725|
|8960 × 1536|0,841|0,643|
|1536 × 8960|0,636|0,670|

## Thực thi

Trong [mã Kaggle](../../../experiments/kaggle), qm13_gpu.py đo xen kẽ 51 lần. qm13_graph.py đo packed, dense, kernel không quay. qm13_word.py đo packed và kernel không quay. Hai bản cuối lấy 31 mẫu, 50 replay mỗi mẫu, lưu mili giây trên một lần. Chỉ số kernel không quay dùng để chẩn đoán. Xem [kiểm toán](../../../experiments/full_audit.py).

## Điều kiện quyết định

PARTIAL. Chưa có lợi thế GPU đáng tin, ngay cả ca dương cũng chỉ nhỉnh hơn 1,6%. Không quy đổi thành token/s. Không suy ra từ seed tổng hợp sang phân bố ID trong checkpoint.

## Bàn giao

> Trong QuantizeMath nhánh research/minimax-rotation-feedback, kiểm chi phí tra input theo ID trên payload thật trước khi tối ưu thêm. Giữ cả ba kết quả, không lặp số đã có.
