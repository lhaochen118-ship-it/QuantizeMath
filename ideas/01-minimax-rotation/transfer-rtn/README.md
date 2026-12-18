# V15 · Chuyển sang RTN không hiệu chuẩn

[Chốt](FREEZE.md) · [Kiểm toán](../../../experiments/audit15.py)

## Trực giác

Muốn biết lợi ích ID riêng có phụ thuộc vào Tyler hay phản hồi Schur hay không. Giữ bốn cơ sở và chạy encoder không cần dữ liệu hiệu chuẩn trên Qwen2.5-0.5B. Tách khỏi kiểm tra 1.5B để không nhầm ảnh hưởng kiến trúc và encoder.

## Công thức

Mỗi nhóm 32 phần tử sau quay có biên l,u bao gồm số 0. Với clipping c, lấy $s=c(u-l)/7$ có sàn trước clipping, $z=\operatorname{clip}_{0:7}(\operatorname{round}(3.5-(u+l)/(2s)))$. Lượng tử hóa gần nhất, tối ưu sai số bình phương nhóm. C chỉ dùng identity và tám clipping từ 0,75 tới 1,10. J và R14 dùng bốn cơ sở và hai clipping 0,9 và 1,0. J chia sẻ cơ sở theo từng nhóm cột trong từng projection. R14 làm tròn scale ngay trong tìm kiếm. Không dùng oracle chọn theo test.

## Bằng chứng

[Kết quả gốc](../../../experiments/results/angular/schur/transfer15.json). PPL của trọng số gốc 21,532, C 36,268, J 37,274, R14 31,003. R14 thắng J 31/32 chuỗi, giảm gộp 16,83%. So C thắng 32/32, giảm 14,52%. Kém trọng số gốc. C có ba bit zero, scale FP16 và mã W3, 115 bit mỗi nhóm trước header. R14 dùng 115 bit với ID thay hai bit scale.

Trung vị eager trên T4, packed 34,62 token/s, FP16 45,11 và FP32 50,56. Sai số tương đối logits packed dưới 0,000003 trên các prompt. Đường FP16 có chuyển kiểu đầu vào và đầu ra từng phép chiếu, head FP32. Không suy ra thứ tự tốc độ cho thư viện serving khác.

## Thực thi

[Mã](../../../experiments/kaggle/qm15_transfer.py) tải checkpoint công khai, kiểm SHA, dùng 32 đoạn liên tiếp WikiText-2 test ở offset 98304. Tính 255 đích mỗi đoạn, batch 4. Tắt TF32, tính logits và attention FP32. Đo ba prompt tám token, 32 bước greedy tiếp theo dùng KV tăng dần và head đầy đủ. Giữ trọng số giải mã giống nhau để so đường tính. Kết quả áp dụng cho 8160 đích, không phải PPL toàn WikiText-2.

## Điều kiện quyết định

PASS PPL. PARTIAL tốc độ eager vì tỷ lệ khoảng 76,75% mốc half. Thử [CUDA Graph](../decode-graph/README.md). Không gộp số cửa sổ với số tài liệu độc lập.

## Bàn giao

> QuantizeMath, nhánh research/minimax-rotation-feedback. Giữ tách biệt RTN và Schur, bổ sung kiểm chéo encoder trong cùng checkpoint để phân tích tương tác.
