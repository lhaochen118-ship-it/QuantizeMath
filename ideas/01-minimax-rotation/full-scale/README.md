# V13 · Qwen2.5-1.5B toàn mô hình

[Chốt](FREEZE.md) · [Mã đánh giá](../../../experiments/full_scale.py) · [NLL](../../../experiments/results/angular/schur/full.json) · [Sinh token](../../../experiments/generate_qwen.py) · [Số đo](../../../experiments/results/angular/schur/generation.json)

## Trực giác

Kết quả cục bộ V12 chưa cho biết sai số tích lũy qua mạng. So cùng một checkpoint và cùng số byte để xem việc chọn cơ sở riêng theo hàng còn giúp dự đoán từ tiếp theo sau 28 lớp hay không.

## Công thức

Ở mỗi nhóm 32 cột, ký hiệu $L_{ib}$ là lỗi có trọng số Schur của hàng i khi dùng cơ sở b tốt nhất trong hai mức clipping 0,9 và 1,0. R chọn riêng nên $\sum_i\min_b L_{ib}\le\min_b\sum_iL_{ib}$ với vế phải là J trong từng ma trận chiếu. Bất đẳng thức này chỉ đúng với cùng trạng thái đầu nhóm. Phản hồi làm hai trạng thái khác nhau về sau. Không có định lý đơn điệu về PPL.

Với từng chuỗi 128 token, lấy trung bình 127 giá trị $-\log p(x_t|x_{<t})$. PPL là hàm mũ của NLL trung bình. Các chuỗi dài bằng nhau. Lợi ích tương đối là $1-\mathrm{PPL}_R/\mathrm{PPL}_J$.

## Bằng chứng

| Tập | FP | R | J | Giảm so J | Chuỗi thắng |
|---|---:|---:|---:|---:|---:|
| Alice |14,678|16,527|17,650|6,36%|4/4|
| Frankenstein |21,290|22,849|24,328|6,08%|4/4|
| WikiText-2 |12,569|14,882|16,255|8,45%|4/4|
| Gộp |15,778|17,779|19,111|6,97%|12/12|

Tổng 1.524 token đích. Tất cả 196 phép chiếu W3 G32. SB09 chiếm 614.155.920 byte mỗi phương án, chưa tính embedding kiêm head, norm và bias giữ nguyên. J vẫn lưu ID lặp theo hàng. Nếu tận dụng việc chia sẻ để nén ID, J có thể tiết kiệm hơn. Cần phân biệt cùng kích thước triển khai và cùng ngân sách khi đã tối ưu riêng cách lưu.

Xeon Platinum 8573C một luồng, 598.802.064 byte RC93 mỗi phương án cho phần chiếu. Trung vị R 3,568 token/s và J 3,609 token/s. R chậm hơn ở cả ba prompt. Lỗi logits tương đối tại điểm kiểm dưới 0,000002 cho cả hai. Đo R trước rồi J trên cùng máy, mỗi prompt một lần nên chênh lệch nhỏ có thể do nhiễu. Không coi đây là tốc độ GPU hay kết luận J nhanh hơn trong triển khai khác.

## Thực thi

Checkpoint [đã khóa ở V12](../scale-transfer/FREEZE.md). Lấy 128 token Pride and Prejudice để hiệu chuẩn, Tyler hai bước, damping 0,1. Tính Schur, thử identity và ba Hadamard có dấu, phản hồi sang các nhóm sau. Giải mã SB09 rồi tính logits FP64. Mốc FP dùng trọng số BF16 gốc chuyển sang FP64. Không ghép chuỗi qua ranh giới cửa sổ.

Sinh greedy batch 1 trực tiếp trên RC93, tích lũy FP32 bằng VBMI. Nạp trọng số và chuyển gói trước đồng hồ. Mỗi prompt 8 token, dùng KV tăng dần. Token dự đoán đầu tiên thuộc prefill, sau đó đo 12 bước có head và argmax. Kiểm logits cuối prompt thứ nhất của mỗi phương án với đường giải mã ma trận đầy đủ và so argmax trước khi đo.

## Điều kiện quyết định

PASS theo chốt vì thắng cả ba miền, trung vị giảm 6,36%. Vẫn kém FP ở cả ba miền. Mỗi tập chỉ lấy một đoạn chia bốn cửa sổ liền nhau. Không coi đây là 12 lần lấy mẫu độc lập, PPL chuẩn toàn bộ WikiText-2 hay bằng chứng thắng các hệ GPTQ tối ưu khác.

## Bàn giao

> Trong QuantizeMath nhánh research/minimax-rotation-feedback, mở full-scale và gpu-gemv. Ưu tiên kiểm tra trên tài liệu tách biệt dài hơn và đối chứng tối ưu lưu ID. Không chạy lặp các cửa sổ V13.
