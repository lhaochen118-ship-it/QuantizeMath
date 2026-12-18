# V12 CPU · Chi phí nhân trực tiếp từ 117 bit

[Chốt đầu](FREEZE.md) · [Biến thể sau khi thấy AVX2](VBMI.md) · [Dữ liệu đầu](../../../experiments/results/angular/schur/gemv.json) · [Dữ liệu VBMI](../../../experiments/results/angular/schur/vbmi.json)

## Trực giác

Giải mã ma trận đầy đủ trước GEMV làm mất lợi ích đọc ít byte. Có thể đổi cơ sở của input bốn lần cho mỗi nhóm và dùng lại ở mọi hàng. Mỗi hàng chỉ đọc ID, lấy đúng vector đã quay rồi nhân trực tiếp với số nguyên sau trừ zero.

## Công thức

Với nhóm g của hàng r có chỉ mục i, mã nguyên q, zero z và scale s, đóng góp vào đầu ra là $s(q-z\mathbf1)^\top R_i x_g$. Xử lý 32 mã W3 từ 12 byte. Biến thể VBMI tách bốn chuỗi 24 bit, lấy các trường cách nhau ba bit bằng multishift, chuyển hai nửa thành FP32, tích lũy qua nhóm trước khi cộng ngang. Mọi phép biến đổi input, đọc scale và ID, cấp vùng tạm đều nằm trong đo. Không đưa thời gian chuyển gói offline hoặc kiểm dữ liệu vào vòng nóng.

## Bằng chứng

CPU Xeon Platinum 8573C một luồng, batch 1, cùng activation và gói R của V9. Ba lớp trên mỗi checkpoint. Đo 31 lần sau ba lượt làm nóng. Tốc độ tương đối lấy trung vị các tỷ số p50 theo lớp.

- AVX2 thắng dense 1/6, tốc độ tương đối 0,712×. Nhanh hơn scalar 6/6, trung vị 2,979×.
- VBMI nhanh hơn AVX2 đã lưu 6/6, trung vị 1,629×. So dense FP32 đã lưu nhanh hơn 6/6, trung vị 1,102×. Với J, trung vị tương ứng 1,682× và 1,250×.
- p50 VBMI của R từ 0,232 đến 0,248 ms trên Smol và 1,147 đến 1,595 ms trên Qwen 0.5B. Dao động p90 lớn. VBMI và dense khác lượt đo. Dense là vòng lặp C++ do compiler vector hóa. Chưa so với BLAS tối ưu, GPU hoặc kernel W3 khác. Không suy tốc độ sinh token.

## Thực thi

[AVX2](../../../qcalib/packed_gemv.cpp) và [VBMI](../../../qcalib/vbmi.cpp) là kernel nội bộ cho gói RC93 hợp lệ, kích thước đã kiểm. Không đưa buffer tùy ý trực tiếp vào C++. Yêu cầu ISA tương ứng. So đầu ra với tích FP64 trên ma trận giải mã. Dùng cùng layout cho R và J nên J chưa khai thác ID lặp. [Audit](../../../experiments/scale_audit.py) so SHA giữa các lượt và p50, p90.

## Điều kiện quyết định

PASS chức năng với lỗi tương đối dưới 1e−5 trên mọi ca. Tín hiệu tốc độ đáng tiếp tục, chưa xác nhận ưu thế ổn định trên nhiều máy. Giữ nguyên cả kết quả chậm.

## Bàn giao

> Đọc lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback tại ideas/01-minimax-rotation/packed-gemv. Kiểm kernel J tối ưu chia sẻ và runtime toàn mô hình trên thiết lập mới. Không dùng tốc độ GEMV làm tốc độ suy luận toàn mạng.
