# V6–V6.2 · Hiệu chuẩn GPTQ bằng hướng

## Trực giác

Một token có norm gấp 10 đóng góp gấp 100 vào Gram thô. Nếu norm đó chỉ là nhiễu, lấy hướng có thể ổn định ước lượng. Nếu norm mang thông tin thực về đầu ra cần giữ, phép chuẩn hóa sẽ xóa tín hiệu. Vì thế so trực tiếp trên nhiều văn bản và giữ cả ca thua.

## Công thức

Đặt $u_i=x_i/\|x_i\|$ cho hàng khác 0 và $N(A)=dA/\operatorname{tr}(A)$. Dùng $P_0=N(\sum u_i u_i^\top)$, sau đó hai bước

$$P_{j+1}=N\left(\sum_i\frac{u_i u_i^\top}{u_i^\top(P_j+0.1I)^{-1}u_i}\right).$$

Lượng tử bằng metric $P_2+0.1I$. Nhân từng hàng với số dương giữ nguyên $u_i$, nên trong số học chính xác mọi quyết định tất định tiếp theo giữ nguyên. [A1–A5](../../../docs/ANGULAR_THEORY.md) xét mô hình ellipse và minimax với bán kính chưa biết. A6 là tính bất biến của heuristic Tyler2. Không đồng nhất hai vòng lặp này với ước lượng hiệu quả tiệm cận ở A3.

## Bằng chứng

[W3 G32](../../../docs/ANGULAR_RESULTS.md) thắng 3/4 trước raw ridge 0,1 và 4/4 trước 1 trên hai mô hình × hai sách. Wiki thắng 1/2. Qwen trên Wiki kém 1,35% PPL so với ridge 0,1. Với hai văn bản cùng checkpoint không được xem các cặp độc lập.

## Thực thi

Đọc [angular_shape.py](../../../qcalib/angular_shape.py), [angular_grid.py](../../../qcalib/angular_grid.py) và [đặc tả](../../../docs/ANGULAR_REPRO.md). Dùng teacher một lần, tính proxy trên calibration, thêm ridge, giải hồi tiếp đầy đủ, đóng gói rồi tính PPL sau giải mã. Kiểm xử lý hàng 0, nhân norm lũy thừa hai, GPTQ trực tiếp, độ dài nhóm cuối, hash và byte. Dùng lệnh audit mặc định để đọc kết quả.

## Điều kiện quyết định

PASS bất biến theo miền A6. PARTIAL chất lượng ngoài miền. Dừng claim nếu chọn ridge bằng chính tập test, bỏ checkpoint kém hoặc so tokenizer khác nhau theo PPL tuyệt đối. Mọi biến thể phải giữ đối chứng Gram có damping mạnh.

## Bàn giao

> Đọc lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback tại ideas/02-gptq-calibration/angular, xem A1–A6 và bảng V6.1–6.2. Ưu tiên điều kiện dự đoán norm mang tín hiệu hay nhiễu trước khi xem test mới. Không chạy lại cell đã báo cáo.
