# V14 · Đổi hai bit scale lấy lựa chọn cơ sở riêng

[Chốt trước](FREEZE.md) · [Kiểm toán](../../../experiments/audit14.py)

## Trực giác

Ở V13, J dùng chung cơ sở theo nhóm và projection nhưng lặp chỉ mục trên từng hàng. Đối chứng đúng phải xóa phần lặp này. R muốn giữ lựa chọn riêng có thể thu hồi hai bit từ scale. Không thay mã W3 hay hiệu chuẩn lại.

## Công thức

Gọi N là tổng số nhóm hàng 32 cột và C là tổng số nhóm cột theo từng projection. Bỏ qua header giống nhau, J dùng $115N+2C$ bit gồm 96 bit mã, 16 scale, 3 zero và ID dùng chung. R14 dùng $115N$ bit vì giữ 14 bit scale và 2 bit ID trên từng hàng. Với mã nguyên h của scale FP16 dương, lấy $t=\mathrm{clip}(\mathrm{roundEven}(h/4),1,7935)$, giải mã bằng bit pattern $4t$. Với scale chuẩn trong miền không bị chặn, sai số tương đối không quá $2/1024$ do chênh tối đa hai bước trong binade. Không áp cận này cho số dưới chuẩn. Nếu một nhóm tái tạo là $s v$ thì độ lệch bổ sung bằng $|\Delta s|\|v\|_2$. Không suy trực tiếp sang PPL.

## Bằng chứng

Qwen2.5-1.5B, N=40.943.616 và C=15.904. Mỗi phương án có 112 header dài 15 byte. JS14 chiếm 588.570.136 byte. RS14 chiếm 588.566.160 byte. Tất cả gói J khôi phục chính xác. R14 giữ đúng mã, zero và cơ sở, mã hóa lại sau giải nén trả đúng gói. [PPL dài](../long-ppl/README.md) dùng dữ liệu giải mã thật. [Cửa sổ scale](../scale-window/README.md) siết tiếp đối chứng trên cả hai phía.

## Thực thi

[Codec](../../../qcalib/shared_pack.py) đọc SB09 và dùng ID 0,4,5,6 ánh xạ về 0,1,2,3. Với J tách Q/K/V theo 1536/256/256 và gate/up theo 8960/8960 hàng. Xác thực tính đồng nhất trước khi lấy đại diện. Header quy định hình dạng Qwen cụ thể. Không dùng cho checkpoint khác mà chưa kiểm ranh giới projection.

## Điều kiện quyết định

PASS ngân sách khi R14 không lớn hơn J và thắng ≥2/3 miền, trung vị giảm ít nhất 1%. Không so các byte của SB09 với JS14 như hai gói ngang ngân sách.

## Bàn giao

> Trong QuantizeMath nhánh research/minimax-rotation-feedback, đọc shared-pack, long-ppl và scale-window. Kiểm riêng ảnh hưởng làm tròn trong phép phản hồi trước khi thay encoder.
