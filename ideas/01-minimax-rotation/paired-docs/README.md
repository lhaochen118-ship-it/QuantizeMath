# V15 · So sánh theo tài liệu ở 1,5B

[Chốt](FREEZE.md) · [Kiểm toán](../../../experiments/audit15.py)

## Trực giác

V14 có ba cửa sổ dài, một nửa cuối đổi dấu trên WikiText-2. Cần lấy đơn vị là tài liệu khác nhau, tránh đếm token hoặc các lát cắt lân cận như nhiều quan sát độc lập.

## Công thức

Trên tài liệu i lấy $\Delta_i=\operatorname{NLL}_{J,i}-\operatorname{NLL}_{R14,i}$. Gộp theo $1-\exp(-\bar\Delta)$ vì mỗi tài liệu có 255 đích. Lấy mẫu lại 16 tài liệu có hoàn lại trong mỗi nguồn, độc lập hai nguồn, ghép và tính trung bình. Dùng hai phân vị 0,025 và 0,975 qua 20000 lần seed 1515. Kiểm dấu hai phía dùng phân phối nhị thức p=1/2, bỏ hòa. Các phép suy luận có điều kiện trên cách lấy mẫu và giả định tài liệu độc lập trong mỗi nguồn.

## Bằng chứng

| Nguồn | J | R14 | Giảm gộp | Thắng / thua |
|---|---:|---:|---:|---:|
| Project Gutenberg |20,302|19,761|2,67%|12 / 4|
| WikiText-2 |15,261|14,377|5,79%|14 / 2|
| Gộp |17,602|16,855|4,24%|26 / 6|

Chênh NLL trung bình 0,04336 nat. Khoảng bootstrap 95% cho mức giảm PPL là 2,79–5,69%. Kiểm dấu p xấp xỉ 0,000535. Bỏ một tài liệu bất kỳ vẫn giảm ít nhất 3,85%. Mức tăng lớn nhất 3,39% trên The Count of Monte Cristo. [Hậu kiểm](TAIL.md) cho mức giảm 3,51% ở nửa đầu và 4,96% ở nửa cuối. Không chọn lại cửa sổ sau khi xem kết quả.

## Thực thi

[Mã](../../../experiments/docs15.py), [J](../../../experiments/results/angular/schur/docs15_J.json), [R14](../../../experiments/results/angular/schur/docs15_R14.json). Dùng token từ 16 sách và 16 bài, bỏ các bài giao cửa sổ WikiText-2 của V13/V14. SHA sách tính sau đọc và chuẩn hóa xuống dòng bằng Python, nguồn https://www.gutenberg.org/cache/epub/ID/pgID.txt với ID lưu ở cột đầu. Lưu hash chuỗi token, đầu vào, payload, NLL từng token. Đối chiếu SB09 và JS14/RS14 với V14 trước khi chấp nhận. FP64, 8160 đích, giữ cùng calibration và checkpoint. So sánh byte ở [V14](../shared-pack/README.md).

## Điều kiện quyết định

PASS tiêu chí đã chốt. Danh sách sách có chủ đích, chỉ lấy một cửa sổ mỗi tài liệu. Khoảng tin cậy mô tả biến thiên khi lấy mẫu lại bộ này, không bao quát khác biệt mô hình hay calibration. J là đối chứng nội bộ.

## Bàn giao

> QuantizeMath, nhánh research/minimax-rotation-feedback. Giữ nguyên 6 ca thua. Để kiểm độ nhạy hiệu chuẩn, thay nguồn calibration trước khi mở tập văn bản mới. Không dùng bộ V15 để chọn hyperparameter rồi báo là xác nhận độc lập.
