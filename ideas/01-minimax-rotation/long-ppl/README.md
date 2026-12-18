# V14 · PPL toàn mô hình trên cửa sổ dài

[Chốt](FREEZE.md) · [Mã](../../../experiments/long14.py) · [Kiểm toán](../../../experiments/audit14.py) · [Dữ liệu](../../../experiments/results/angular/schur/long14_R14.json)

## Trực giác

Kéo dài ngữ cảnh gấp tám so với V13 và chuyển vị trí trên cả ba tập. Giữ nguyên checkpoint, 128 token hiệu chuẩn, cả 196 phép chiếu và dữ liệu đã nén, tách ảnh hưởng của cách lưu ID bằng [đối chứng ngang ngân sách](../shared-pack/README.md).

## Công thức

Với 1023 đích mỗi miền, $L=-\sum_{t=2}^{1024}\log p(x_t|x_{<t})/1023$. PPL gộp là hàm mũ của trung bình ba L. Giảm tương đối so J bằng $1-\exp(L_\text{method}-L_J)$. FP dùng trọng số gốc, R giữ scale, R14 làm tròn hai bit thấp để chi trả cho ID từng hàng.

## Bằng chứng

| Nguồn | FP | J | R | R14 | R14 giảm so J |
|---|---:|---:|---:|---:|---:|
| Alice |9,387|11,709|11,089|11,089|5,30%|
| Frankenstein |15,052|17,463|16,666|16,667|4,56%|
| WikiText-2 |18,544|21,148|20,599|20,601|2,58%|
| Gộp |13,786|16,292|15,615|15,615|4,15%|

R và R14 thắng 3/3 miền, kém FP cả ba. R14 thắng 5/6 nửa chuỗi. Trên 512 đích cuối WikiText-2, PPL tăng 1,06% so J. R không làm tròn cũng tăng khoảng 1,05%, nên việc làm tròn không giải thích toàn bộ đảo dấu. [Hậu kiểm](SEGMENT.md) giữ nguyên ngữ cảnh cho 24 đoạn ngắn. R14 thắng 21, thua 3. Bỏ từng đoạn riêng lẻ thì tổng chênh NLL ở từng miền vẫn dương. Đây là kiểm độ nhạy, các đoạn phụ thuộc nhau.

## Thực thi

CPU FP64, attention nhân quả, nạp lại bộ đệm V13 và đối chiếu hash. Tokenizer Qwen2.5-1.5B, offset 8192 trên Alice và Frankenstein, 32768 trên WikiText-2. Tách tính logits theo khối 128 để giới hạn RAM, không đặt lại attention. Lưu từng NLL và hash đầu vào ở long14_*.json.

## Điều kiện quyết định

PASS cả R và R14 theo ngưỡng đã chốt. Ba đoạn văn bản chưa đủ để kết luận về benchmark toàn tập hoặc độ bền ở ngữ cảnh dài hơn. J là đối chứng chọn cơ sở chung của dự án.

## Bàn giao

> Trong QuantizeMath nhánh research/minimax-rotation-feedback, xem long-ppl và scale-window. Kiểm tra bằng tài liệu độc lập thay vì nhân số cửa sổ trên đoạn cũ. Theo dõi riêng đuôi WikiText-2.
