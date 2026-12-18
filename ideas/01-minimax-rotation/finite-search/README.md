# 01B · Lựa chọn trực tiếp trên lưới sau giải mã

Paper 1, cầu nối từ mục tiêu trace sang mã hữu hạn. [Chốt V8.1](FREEZE.md) · [V8 ban đầu](../plane-code/README.md) · [Kết quả](../../../experiments/results/angular/plane.md).

## Trực giác

Một pivot cân bằng không bảo đảm mọi trọng số sau quay gần điểm lưới. Ở group4, scale do một trọng số lớn nhất quyết định. Một góc gần như tương đương về trace có thể thay đổi toàn bộ mã của các phần tử còn lại. Khi nhiều chỉ mục dùng cùng số byte, có thể đánh giá trực tiếp các chỉ mục trên lỗi thực sau giải mã rồi chỉ lưu chỉ mục thắng. Câu hỏi là điều gì tạo ra lợi ích, cấu trúc bộ mã hay quyền thử nhiều lần?

## Công thức

Với nhóm cột $J$ của ma trận $W$, $Q_J$ tạo từ Gram hiệu chuẩn đã chiếu lên nón cond ≤ 4. Mỗi ứng viên $i$ chỉ định $R_i$. Từ đó tính feedback liên tục trong nhóm theo P1, làm tròn và giải mã để có sai số $E_{Ji}$. Chọn

$$
i_J=\arg\min_i\operatorname{tr}(E_{Ji}S_{JJ}E_{Ji}^\top),\qquad S=X^\top X/n.
$$

Tiêu chí chọn dùng Gram gốc, dù feedback dùng proxy đã chiếu. Nghiệm tối ưu trên tích các tập rời rạc nếu coi $S$ chéo theo nhóm. Khi có tương quan, nghiệm chỉ là khởi tạo. Cột $J$ khác nhau có thể đổi scale, nhưng cùng chiều dài trường scale. Biết ID đủ để decoder dựng lại phép quay, không cần truyền danh sách ứng viên, $S$, $Q$ hay $C$.

## Bằng chứng

- V8 đo 6 lớp SmolLM2-135M. Với một chỉ mục theo mục tiêu pivot, W3 absmax chỉ thắng Givens 2/6, trung vị −1,131%. Thử 7 ứng viên rồi chọn, W3 đạt 6/6 và +2,140%, W4 6/6 và +3,346%. Đây là dấu hiệu có nhiễu do ngân sách tìm kiếm.
- V8.1 dùng sáu lớp khác và cửa sổ WikiText khác. Khi mỗi phương pháp được chấm 7 lần, Plane thắng Haar 12/12 với mức giảm trung vị 3,200%. Trước Givens còn 7/12 với 0,153%, dưới ngưỡng. Givens chỉ có trung bình 5,743 ID khác nhau do trùng lặp. Đã khắc phục tại [V8.2](../joint-search/README.md).
- Những cặp tương quan trên cùng checkpoint. Không kết luận xác suất tổng quát hóa hoặc PPL từ số đếm. Các phép thử này dùng scale dày hơn group32.

## Thực thi

Xem [finite_search.py](../../../experiments/finite_search.py), [plane_study.py](../../../experiments/plane_study.py) và [payload gốc](../../../experiments/pivot_grid.py). W3 dùng 774743 byte, W4 dùng 885335 byte trên mỗi ma trận up 1536 × 576. Gồm 23 byte header, 144 ID 32 bit, FP16 cho mỗi cặp hàng × nhóm, và mã trọng số. Mỗi phép đánh giá dựa vào giải mã lại. Candidate Haar được tái tạo bằng seed 32 bit. Chỉ mục zero của Givens là gần identity do dùng tâm khoảng, không phải identity chính xác.

```text
pin model, layers, offsets, grid, evaluation count
for each group enumerate public plane / Givens / Haar candidates
pack each trial and decode from bytes only
choose one index per group on calibration loss
repack winners, compare costs after decoding, then evaluate on test
```

Kiểm nhanh từ root bằng python experiments/plane_audit.py, xem [hướng dẫn tái lập](../../../docs/ANGULAR_REPRO.md) trước khi chạy mới.

## Điều kiện quyết định

PASS kỹ thuật khi byte, chiều, giá trị giải mã và mục tiêu tối ưu đều khớp. V8.1 đặt ≥8/12 và trung vị ≥0,5% trước **cả hai** đối chứng. Hiện PARTIAL. Nếu số ứng viên riêng biệt khác nhau, phải báo và làm đối chứng mới. Đừng chuyển từ số lượt đánh giá sang khẳng định cùng runtime.

## Bàn giao

> Đọc ideas/01-minimax-rotation/finite-search và joint-search trên lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback. Giữ V8.1 làm kết quả gốc. Thử trên checkpoint khác với cùng 7 ID, cùng định dạng và hạch toán thời gian tạo ứng viên. Phân tách lợi ích của số lượt tìm kiếm, cách quay và scale.
