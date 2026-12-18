# V15 · Tải công khai và đo projection lớp 14

[Chốt](FREEZE.md) · [Kiểm toán](../../../experiments/audit15.py)

## Trực giác

Độ phân tán ID của trọng số thật có thể khác phân bố lấy mẫu từ histogram. Đo các tensor công khai để chọn số warp phù hợp độ dài hàng.

## Công thức

Với 32 trọng số, ba từ uint32 chứa ba mặt phẳng bit. Hợp ID và scale thành một từ ngắn, giữ zero 3 bit riêng. Tổng 115 bit. Tính bốn phép quay cho input rồi dùng ID để chọn đoạn tương ứng. Giảm số warp giảm tài nguyên mỗi chương trình nhưng có thể tăng áp lực thanh ghi khi hàng dài.

## Bằng chứng

[Kaggle T4](../../../experiments/results/angular/schur/real15.json), p50 µs gồm quay.

| Phép chiếu | 4 warp | Dense FP16 | 2 warp |
|---|---:|---:|---:|
|QKV|54,354|41,738|52,260|
|Output|22,996|22,950|22,364|
|Gate/up|307,857|251,984|290,659|
|Down|159,194|114,021|326,124|

Hai warp thắng bốn warp 3/4 và thắng dense 1/4. Down chậm rõ rệt. Không lấy giá trị nhanh nhất từng dòng để báo một kernel chiến thắng.

## Thực thi

[Kaggle](../../../experiments/kaggle/qm15_real.py) tự tải lớp 14 Qwen2.5-1.5B từ revision công khai và lượng tử hóa RTN tại chỗ. Không tải cache cục bộ lên Kaggle. Xem [thay đổi đầu vào](PUBLIC.md). Input Gaussian. Kiểm sai số với FP32, 31 mẫu 50 replay theo thứ tự xoay vòng. Encoder này khác Schur ở phép đánh giá nhiều tài liệu.

## Điều kiện quyết định

PASS theo tiêu chí warp. PARTIAL so dense. Mốc này không cho phép suy tốc độ toàn mô hình.

## Bàn giao

> QuantizeMath, nhánh research/minimax-rotation-feedback. Đọc transfer-rtn và decode-graph để phân biệt chi phí kernel và chi phí vòng sinh.
