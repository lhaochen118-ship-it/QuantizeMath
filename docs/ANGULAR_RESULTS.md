# Paper 1 · Báo cáo V6–V8.3

18/12/2026 · [Bản thảo](ROTATION_PAPER.md) · [Đặc tả chạy](ANGULAR_REPRO.md) · [Bảng V6–V7](../experiments/results/angular/summary.md) · [Bảng V8](../experiments/results/angular/plane.md) · [Bàn giao](../ideas/01-minimax-rotation/README.md).

**Quyết định.** Lấy định lý P về ngân sách phép quay làm kết quả chính. Bổ sung V8 để giảm chi phí địa chỉ, trình bày mô hình bán kính dương như mở rộng thống kê. Giữ Tyler2 là cách thử riêng giả thuyết chuẩn hóa đầu vào. Lợi thế của chỉ mục mới trên PPL toàn mô hình vẫn là câu hỏi mở.

## 1. Những gì đã chứng minh và kiểm tra

- [A1–A5](ANGULAR_THEORY.md) phân biệt bán kính dương tùy ý với luật cho phép hàng bằng 0. Kiểm hệ số tại ba partition trên cùng mẫu, tất cả đạt ngưỡng. Đây là hằng số tại một shape chứ không đo trực tiếp supremum. [Lượt đọc phản biện AI](../ideas/01-minimax-rotation/AI_REVIEW.md) xác định một phản ví dụ nếu áp cận dưới cho từng luật bán kính đã biết. Đã sửa phát biểu.
- [Định lý P](PIVOT_THEOREM.md) cho tốc độ thống kê cộng sai số do chỉ mục. Kiểm đủ decoder, 9/9 đường cong có độ dốc trong khoảng dự đoán ở miền đã chốt. [Trường hợp theo cặp](ROTATION_BITS.md) đạt ở ba phổ chính. K cực lớn 1e8 trong thăm dò có slope −2,3919 nằm ngoài dải dùng cho ba phổ chính, ghi riêng.
- [V8](../ideas/01-minimax-rotation/plane-code/README.md) giảm phần địa chỉ cố định từ 23 xuống 5 bit cho một khối bốn chiều, K ≤ 4. Ở 32 bit, thắng Givens đã tinh chỉnh 126/128 với target biết trước, chỉ 66/128 nếu có 256 mẫu. Các thử nghiệm dùng cùng đầu vào và đối chứng V7.2. Không ngoại suy sang khối rộng mà bỏ hằng số.

## 2. Lượng tử hóa toàn bộ projection trong transformer

Cùng một checkpoint và cùng một thí nghiệm, mọi phương pháp cạnh tranh ở số byte thực bằng nhau sau đóng gói, bao gồm header và scale. Thay cả 7 projection mỗi block, tổng 210 trên SmolLM2-135M và 168 trên Qwen2.5-0.5B. Giữ nguyên embedding, lm_head, bias và norm. Kết quả theo từng chuỗi ở [real](../experiments/results/angular/real.json), [smol](../experiments/results/angular/smol.json), [qwen](../experiments/results/angular/qwen.json), [smol extra](../experiments/results/angular/smol_extra.json), [qwen extra](../experiments/results/angular/qwen_extra.json). Không đổi file hoặc chọn lại điểm đầu sau khi xem kết quả.

**V6.** Trên Smol, lưới đối xứng G128, Tyler2 có PPL thấp hơn từng mức damping 0,01 / 0,1 / 1 ở 4/4 cặp Tiny Shakespeare và WikiText × W3 và W4. Tuy nhiên W3 vẫn có PPL rất cao, 415,8588 và 1001,8657. Phép stress nhân 32 một phần norm calibration không thay metric của hai phương pháp dùng hướng, kiểm bằng so sánh mảng FP64, Tyler2 thắng Gram bị perturb ở 2/2. Cấu hình này không đại diện cho phân phối tự nhiên.

**V6.1 và V6.2.** Đổi sang nhóm 32, mã bất đối xứng, tối ưu scale cho mọi phương pháp. Số byte W3 các projection trên Smol là 49.768.200 và Qwen là 167.732.640. Bảng báo PPL càng nhỏ càng tốt. Wiki là cửa sổ bổ sung có độ dài chuỗi khác.

| Model | Test | GPTQ 0,01 | GPTQ 0,1 | GPTQ 1 | Chuẩn hóa hướng | Tyler2 | Tyler2 giảm so với 0,1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Smol | Alice | 25,5188 | 23,5596 | 23,9285 | 22,2112 | 20,6282 | 12,44% |
| Smol | Frankenstein | 55,3952 | 50,1363 | 53,1415 | 45,1896 | 47,4238 | 5,41% |
| Qwen | Alice | 34,6752 | 29,6337 | 30,4490 | 31,3227 | 29,8090 | −0,59% |
| Qwen | Frankenstein | 52,7767 | 50,9218 | 48,8967 | 50,8913 | 48,7531 | 4,26% |
| Smol | Wiki | — | 66,3200 | — | 56,7285 | 56,3336 | 15,06% |
| Qwen | Wiki | — | 42,7334 | — | 43,8317 | 43,3086 | −1,35% |

Tyler2 thắng 3/4 cặp chính so với 0,1, 4/4 trước 1, 4/4 trước 0,01 và 3/4 trước chỉ chuẩn hóa hướng. Trung bình chênh NLL trước 0,1 âm trên từng model. So riêng Wiki, chỉ thắng 1/2 trước 0,1. W4 G32 trên Smol thắng 2/2 trước 0,1 và 1. Kết quả Qwen nhạy theo văn bản, không khẳng định phương pháp luôn trội. Xem bảng audit cho số chuỗi thắng và số lần còn thắng khi bỏ lần lượt từng chuỗi. Không cộng các cặp phụ thuộc để suy xác suất được nhận.

**Kiểm implementation.** So khớp GPTQ trực tiếp trong 24 ca đối xứng và 30 ca bất đối xứng. Kiểm prefix, GQA từng head, token tuần tự có KV cache trên block tổng hợp với cả hai bố cục. Đây là triển khai NumPy riêng, chưa đối chiếu toàn bộ logits với Transformers. Một worker Qwen trên cửa sổ bổ sung bị treo trước khi lưu kết quả. Đã đổi bước chấm Qwen bổ sung từ ba worker xuống một, giữ nguyên phép tính, chuyển cache hợp lệ và chỉ tính phần thiếu. So lại SHA toàn bộ payload trong cache của V6–6.2 khi chạy audit.

## 3. Từ trace sang lưới hữu hạn

[Mệnh đề F](FINITE_GUARD.md) cho điều kiện chính xác để không cắt mã dưới dither trừ. Hai bước bảo đảm đều khớp trace trong 24/24 thử nghiệm tương ứng. Bước theo cột hạ trung vị 71,455% MSE so với chặn chung, vẫn bằng 1,3271 lần absmax thông thường về trung vị. Mệnh đề dùng dither liên tục lý tưởng. Payload thực dùng seed hữu hạn.

**V8–8.2.** Ở sáu lớp Smol đầu tiên được chọn cho phép kiểm này, tìm trong bảy ứng viên thắng Givens tối ưu trace ở 12/12. Với sáu lớp khác và cùng bảy lượt đánh giá, mức thắng còn 7/12. Sau khi loại ID trùng, tác dụng còn 8/12 và +0,354% MSE trung vị, dưới ngưỡng +0,5%. Tối ưu tương quan xuyên nhóm thường làm xấu test dù mục tiêu calibration không tăng trên mọi ca. Xem [phân tích V8.1](../ideas/01-minimax-rotation/finite-search/README.md) và [V8.2](../ideas/01-minimax-rotation/joint-search/README.md). Các phép thử rotation này là MSE từng lớp. Chúng tách biệt với PPL GPTQ không quay của V6.

**V8.3, Qwen2.5-0.5B.** Trên cửa sổ WikiText mới, Plane gốc thắng Givens gốc 3/6 ở W3, 5/6 ở W4, chung 8/12 với trung vị giảm 0,254%. Cùng 7 chỉ mục và ngân sách mỗi ma trận là 3.814.295 byte W3, 4.359.063 byte W4. Khi chọn các cơ sở cách xa nhau cho cả hai solver, còn 5/12 và −0,230%. Riêng thay đổi cách chọn trong Plane cũng chỉ thắng 5/12, trung vị −0,200%. Cả hai endpoint chưa đạt ngưỡng. [Bảng](../experiments/results/angular/transfer.md) và [chứng minh giới hạn của tiêu chí hình học](../ideas/01-minimax-rotation/frame-diversity/README.md). Cần giữ đối chứng mạnh khi đo hiệu quả riêng của phép quay.

## 4. Đánh giá trước khi gửi

[Tiêu chí NeurIPS 2026](https://neurips.cc/Conferences/2026/ReviewerGuidelines) coi trọng phạm vi, tính mới, tính đúng và ý nghĩa. Mức 80% là mục tiêu của dự án. Không có mô hình dự báo đã hiệu chuẩn cho bản thảo này. Kết quả V8 cải thiện phần xây dựng của định lý, chưa thay được xác nhận ưu tiên học thuật. Các điểm chặn một đánh giá tin cậy cao là phản biện chuyên gia về finite-rate GMD, kiểm chứng cùng byte trên mô hình lớn hơn và thực nghiệm tách chỉ mục rotation khỏi lợi ích của cách tìm kiếm. Chưa có đo độ trễ kernel, đánh giá downstream đa nhiệm hay holdout quy mô lớn. Không báo tương đương SOTA.
