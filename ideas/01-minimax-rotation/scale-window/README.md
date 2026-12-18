# V14 · Nén tiếp cả hai phía theo khoảng scale

[Chốt trước](FREEZE.md) · [Kiểm toán](../../../experiments/audit14.py)

## Trực giác

Quan sát sau khi kiểm exponent trong R của V13 cho thấy ít giá trị exponent. Có thể lấy chênh lệch bit pattern với giá trị nhỏ nhất để bỏ bit không cần thiết mà vẫn truy cập trực tiếp được. Đây là thí nghiệm thăm dò. Việc nén tham số scale đã có tiền lệ như [QLoRA](https://arxiv.org/abs/2305.14314).

## Công thức

Với h là số nguyên biểu diễn FP16 dương, lấy $u=h$ cho bản gốc hoặc $u=h/4$ cho bản đã làm tròn. Mỗi gói ghi thêm hai byte $l=\min u$ và một byte $w=\lceil\log_2(1+\max u-l)\rceil$. Lưu từng $u-l$ bằng w bit. Đây là chiều rộng cố định tối thiểu cho cả khoảng số nguyên liên tục, không phải cận cho mã entropy. Tính riêng w cho từng phương án.

## Bằng chứng

[Kết quả](../../../experiments/results/angular/schur/window14.json) theo byte phần projection, tính đủ header.

| Chọn ID | Scale ban đầu | Scale làm tròn |
|---|---:|---:|
| J | 572.410.216 | 562.174.312 |
| R | 582.642.144 | 572.406.240 |

R14 nhỏ hơn J gốc 3.976 byte. Với cùng precision scale, J luôn rẻ hơn trong thử nghiệm này. J14 chỉ đo kích thước, không có kết luận chất lượng. Mọi gói sau giải nén khớp đúng SB09 tương ứng nên dùng lại PPL.

## Thực thi

[Mã](../../../experiments/window14.py) giữ layout zero và ID như JS14 hoặc RS14, thay vùng scale bằng dãy offset. So sánh byte trên từng gói. SHA nguồn và SHA giải mã được lưu theo thứ tự lớp, attn/out/mlp/down. Độc lập kiểm kích thước từ số hàng, số cột và w.

## Điều kiện quyết định

PASS tiêu chí dưới 101% kích thước J. Không coi mức chênh vài KB là lợi ích nén quan trọng. Điểm cần đánh giá là chất lượng ở ngân sách sát nhau. Layout trên đĩa chưa đo trực tiếp trên GPU.

## Bàn giao

> Trong QuantizeMath nhánh research/minimax-rotation-feedback, đọc scale-window. Nếu kiểm tiếp đường cong bộ nhớ, dùng J14 đã khóa cho mốc thấp hơn và tách riêng chi phí giải mã.
