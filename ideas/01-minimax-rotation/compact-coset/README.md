# V9.3 · Phép quay hay thêm lớp dịch lưới?

## Trực giác

Đối chứng dùng chung tốn ít bit nếu đóng gói chặt. Cần thêm một đối chứng tiêu đúng hai bit hữu ích tại mỗi hàng × nhóm và có cùng số ứng viên.

## Công thức

Với $i=0,1,2,3$ và tọa độ $j=0,\ldots,31$, đặt $a_{ij}=\tfrac12\operatorname{parity}(i\wedge j)$. Các hiệu giữa hai vector dịch khác nhau đúng 16 vị trí do tính cân bằng của hàm tuyến tính khác 0 trên các bit của j. Giải mã $s(z_j-z_0+a_{ij})$. Với lưới vô hạn đây là hợp bốn lớp dịch của lưới nguyên. Với clipping hữu hạn topology ở biên thay đổi.

## Bằng chứng

[Kế hoạch](FREEZE.md) · [Dữ liệu](../../../experiments/results/angular/schur) · [Kiểm độc lập](../../../experiments/compact_checks.py).

| Checkpoint | Văn bản | R | D |
|---|---|---:|---:|
| SmolLM2-135M | Alice | 17,9686 | 19,0063 |
| SmolLM2-135M | Frankenstein | 36,7748 | 41,1250 |
| SmolLM2-135M | WikiText | 43,3155 | 49,6282 |
| Qwen2.5-0.5B | Alice | 24,7243 | 25,3387 |
| Qwen2.5-0.5B | Frankenstein | 40,9130 | 42,6261 |
| Qwen2.5-0.5B | WikiText | 19,9453 | 21,6641 |

R thắng 6/6 cặp, trung vị giảm PPL 6,6970%, thắng 42/48 chuỗi, giữ dấu cả 6/6 sau khi bỏ lần lượt từng chuỗi. Không xem các phép bỏ chuỗi là lần chạy mới. Mỗi đối chứng sử dụng 48.524.040 byte trên Smol và 163.539.360 byte trên Qwen cho projection. Cùng embedding, head, norm và bias nằm ngoài hai tổng. Đây là 117 bit/32 trọng số trước header, tức 3,65625 bit/trọng số. Không suy ra cùng chi phí giải mã.

## Thực thi

Dùng lớp dịch trước làm tròn, hoàn nguyên dấu sau làm tròn, chấm trong cùng metric Schur. [Bộ mã](../../../qcalib/compact.py) nối header 15 byte, scale FP16, trường 5 bit gồm zero và ID, rồi mã W3. ID công khai của R được ánh xạ từ 0,4,5,6 về 0,1,2,3. Bộ giải mã R mới khớp từng phần tử với payload đã dùng để đo PPL ở V9 và V9.2, không chạy lại forward của R. D được chấm từ gói chặt trực tiếp. Kiểm 48 phép so khớp với phương án vét cạn cho D và J, kể cả truyền sai số trong nhóm, 24 chuyển đổi định dạng và 9 đồng nhất thức Schur. Gói bị cắt, header sai hoặc padding khác không đều bị từ chối.

Khi chạy song song nhiều job CPU, bước chấm D trên Qwen bị dừng với mã 137. Giữ nguyên điểm sách đã lưu, [khôi phục](../../../experiments/compact_resume.py) phần WikiText còn thiếu với một worker và chỉ tạo view kích thước cho projection FP gốc. Mọi phép nhân của projection dùng ma trận giải mã. Đã kiểm lại SHA hai lần chấm và kích thước.

## Điều kiện quyết định

PASS endpoint đã chốt. Bác bỏ so sánh nếu gói không khớp bit hoặc chênh ứng viên. Đánh giá từng miền riêng.

## Bàn giao

> Xem lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback, ideas/01-minimax-rotation/compact-coset. Tách chất lượng và chi phí thực thi, giữ đối chứng dịch lưới.
