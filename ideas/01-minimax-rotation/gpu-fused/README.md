# V14 · Ghép projection và đặt ID vào scale

[Chốt](FREEZE.md) · [Triton](../../../experiments/kaggle/qm14_fused.py) · [Kaggle T4](../../../experiments/results/angular/schur/fused.json)

## Trực giác

Đo hai phép chiếu ghép thực tế về kích thước Qwen2.5-1.5B. Đặt ID vào hai bit đã bỏ ở scale, giảm từ 117 xuống 115 bit mỗi nhóm. Giữ scale làm tròn giống nhau giữa hai kernel để chỉ thay cách lưu.

## Công thức

Với h là bit pattern FP16 dương đã làm tròn bội bốn, ghi $w=h\lor ID$. Đọc $ID=w\mathbin{\&}3$ và bitcast $w\mathbin{\&}32764$ thành FP16. Zero dùng ba bit riêng. Mỗi nhóm có 96 bit mã, 16 bit ghép và 3 bit zero. Đây là layout trong kernel, khác layout offset dùng lưu trữ.

## Bằng chứng

| Phép chiếu | R14 µs | Plane µs | Dense FP16 µs |
|---|---:|---:|---:|
| QKV |54,399|53,633|41,772|
| Gate/up |294,862|296,161|244,244|

R14 thắng Plane 1/2 và thua dense 2/2. Chênh giữa hai bản nén dưới 2%, chưa xác nhận lợi thế tốc độ. Không phải token/s.

## Thực thi

Mã, input và scale tổng hợp. ID lấy mẫu độc lập theo histogram của R V13 trên 28 lớp, ghi trong JSON. Seed 1401. CUDA Graph đồng phiên, 31 mẫu mỗi mẫu 50 replay, đảo vòng thứ tự, tính cả quay. Thứ tự lưu là R14, dense, Plane. Trước đo kiểm lỗi tương đối FP32. Lần đầu hằng mask vượt int16 có dấu, đã đổi thành 32764 vì scale dương.

## Điều kiện quyết định

PARTIAL. Chưa đạt tiêu chí so dense. Giữ kết quả âm. Chưa suy rộng sang payload thực, vốn có tương quan giữa các ID.

## Bàn giao

> Trong QuantizeMath nhánh research/minimax-rotation-feedback, đối chiếu gpu-fused với gpu-plane. Kiểm băng thông và chi phí truy cập ID bằng profiler trên payload thật trước khi thử tối ưu khác.
