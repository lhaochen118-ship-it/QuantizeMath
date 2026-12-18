# V14 · Tích lũy không padding

[Chốt trước](FREEZE.md) · [Kiểm toán](../../../experiments/audit14.py)

## Trực giác

Plane làm tròn số cột lên lũy thừa hai tiếp theo. Với số cột lớn, nhiều lane bị che. Tách các tile vừa hết hàng để loại bỏ chúng.

## Công thức

Chọn B=256 nếu d chia hết cho 256, ngược lại B=128 trên sáu shape đã chốt. Trong mỗi lane j tích lũy đóng góp ở cột tB+j qua các tile t rồi mới cộng lane. Phải kiểm d chia hết B trước khi mở rộng khỏi tập thử.

## Bằng chứng

[Số liệu T4](../../../experiments/results/angular/schur/tile.json) chậm hơn Plane 6/6, chậm hơn dense 6/6. Ngay ở d=8960, tốc độ chỉ bằng khoảng 0,874 lần Plane. Giả thuyết giảm padding chưa thắng được chi phí vòng lặp ở thiết lập này.

## Thực thi

[Mã](../../../experiments/kaggle/qm14_tile.py) kiểm FP32 và p50 như Plane. Lần tạo mã đầu sinh hai biểu thức sai cú pháp, đã sửa trước khi có kết quả. Đối chứng dùng lại phiên T4 trước.

## Điều kiện quyết định

PARTIAL. Giữ Plane cho đối chứng đồng phiên tiếp theo. Chưa có profiler để quy nguyên nhân chắc chắn.

## Bàn giao

> Trong QuantizeMath nhánh research/minimax-rotation-feedback, đọc gpu-tile và gpu-plane. Chỉ mở tiếp thiết lập khác khi có dữ liệu về số thanh ghi và băng thông.
