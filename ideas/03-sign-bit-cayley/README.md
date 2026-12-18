# 03 · V4.1 · Dùng bit dấu để lưu phép quay Cayley

**Hướng chính của bài 2, đang ở mức thăm dò.** Có thể giữ nguyên từng mã trọng số và độ lớn của năm scale FP16 mỗi hàng, rồi giảm sai số bằng một phép quay nằm gọn trong các bit dấu. Thử nghiệm đầu tiên đạt tiêu chí đã đặt. Câu hỏi còn mở là phép quay có hơn cách dùng cùng số bit để sửa trực tiếp sai số hay không.

## Trực giác

Mỗi scale của trọng số là số không âm. Nếu biểu diễn cả số 0 bằng dấu dương, bit cao nhất của từng từ FP16 luôn trống. Với ma trận MLP up có 1 024 hàng và 5 scale mỗi hàng, cả lớp có 5 120 vị trí. Các hàng dùng chung một phép quay trên 256 chiều đầu vào nên chỉ cần lưu thông tin về phép quay một lần.

Ta chia chiều đầu vào thành 16 khối rộng 16. Ma trận trực giao nguyên khối có 256 phần tử nhưng trong tọa độ Cayley chỉ cần 120 hệ số độc lập. Mỗi hệ số nhận ba giá trị. Sau khi giải mã, ta khôi phục tính trực giao bằng đại số thay vì làm tròn trực tiếp từng phần tử của ma trận trực giao. Chi phí giải mã và nhân vẫn cần đo.

## Công thức

Cho $W\in\mathbb R^{1024\times256}$, $X\in\mathbb R^{n\times256}$ là activation hiệu chuẩn. Đặt $S=X^\top X/n$, $A=S+\operatorname{tr}(S)I/256$ và $J_A(E)=\operatorname{tr}(EAE^\top)$. Giải mã bản `g5` của [V4](../04-equal-memory/README.md) thành $M_{ij}=s_{i,g(j)}Z_{ij}$ với nhóm cột liên tiếp. Các $s$ đã làm tròn FP16. Từ $R_0=I$, tối ưu $J_A(MR-W)$ bằng sáu bước chiếu trực giao theo khối, giữ nguyên $M$. Trong suy luận với vector hàng $x$, đầu ra là $(xR^\top)M^\top$ trước bias. Dùng nhầm $xR$ sẽ đảo chiều quay.

**Biến đổi Cayley.** Cho một khối trực giao $U$ không có trị riêng $-1$. Đặt

$$
H=(I+U)^{-1}(I-U),\qquad
U=(I+H)^{-1}(I-H).
$$

Nhân $H+H^\top$ bên trái bởi $I+U^\top$ và bên phải bởi $I+U$ cho $2(I-U^\top U)=0$. Vì thế chỉ cần lưu phần tam giác trên của $H$. Dựng lại $\widehat H=T-T^\top$ bảo đảm phản đối xứng, nên $I+\widehat H$ khả nghịch và $\widehat U$ trực giao. Tính bằng `solve`, không lập nghịch đảo tường minh. Khi $I+U$ gần suy biến, sai số có thể lớn. Phương pháp hiện tại nhắm tới nghiệm gần $I$.

**Lượng tử ba mức.** Tách 120 hệ số theo thứ tự `np.triu_indices(16,1)` thành bốn vector $h$ dài 30. Tìm $a\ge0$, $z_i\in\{-1,0,1\}$ để giảm $\|h-az\|_2^2$. Với $k$ vị trí khác 0, chọn $k$ trị tuyệt đối lớn nhất, giữ dấu. Gọi tổng đó là $p_k$. Khi ấy sai số là $\|h\|^2-2ap_k+ka^2$ nên

$$
k_*=\arg\max_{1\le k\le30}p_k^2/k,\qquad a_*=p_{k_*}/k_*.
$$

Nếu cả nhóm bằng 0, lấy mã và scale 0. Sắp xếp ổn định, lấy chỉ số đầu tiên khi hòa. Tính tối ưu này chỉ áp dụng trước khi làm tròn $a_*$ sang FP16 và chỉ cho khoảng cách giữa các hệ số Cayley.

**Dung lượng.** Với $m$ hàng, $g$ scale mỗi hàng và $d$ chia hết cho 16, cách đóng gói này cần $(d/16)(120\cdot2+4\cdot16)\le mg$ bit. Tại $d=256$ cần 4 864 bit, còn trống 256 bit. Một khối chiếm 38 byte, gồm 8 byte scale và 30 byte mã. Mã $z+1$ dùng 2 bit, giá trị 3 bị cấm. Tất cả trường nhiều byte và thứ tự bit trong byte đều theo little-endian.

## Bằng chứng

[Đặc tả V4.1](../../docs/BUDGET_SIGN_FREEZE.md) được chốt **sau khi đã thấy MSE Alice của V4**. Dùng Pythia-31M, chỉ sáu ma trận MLP up, 3 và 4 bit. Hiệu chuẩn bằng 512 token Pride and Prejudice tại từng offset 8192, 32768, 65536. Mỗi sách kiểm tra có 8 chuỗi 128 token từ offset 8192. MSE là $J_{S_{\rm test}}(Q-W)/J_{S_{\rm test}}(W)$ trên đầu vào từ mô hình gốc trước GELU. Mỗi sách có $6\times3\times2=36$ cặp phụ thuộc nhau. Trung vị tính trên từng tỷ số $100(1-L_{\rm sign}/L_{\rm g5})$.

| Sách | MSE thấp hơn | Trung vị giảm | Nhỏ nhất | Lớn nhất |
| --- | ---: | ---: | ---: | ---: |
| Alice | 36/36 | 0,9343% | 0,5442% | 1,6323% |
| Frankenstein | 36/36 | 1,0405% | 0,4893% | 2,4825% |

PPL dùng offset hiệu chuẩn 8192 duy nhất, thay cả sáu ma trận cùng lúc và lấy $\exp$ của NLL trung bình trên 1 016 target mỗi sách.

| Sách | Bit | PPL g5 | PPL sign | Chuỗi NLL thấp hơn |
| --- | ---: | ---: | ---: | ---: |
| Alice | 3 | 62,2878 | 62,2256 | 4/8 |
| Alice | 4 | 53,7876 | 53,7440 | 6/8 |
| Frankenstein | 3 | 84,2372 | 84,2612 | 5/8 |
| Frankenstein | 4 | 71,5361 | 71,4804 | 6/8 |

PPL giảm 3/4 cặp. Trên Frankenstein 3 bit, đa số chuỗi tốt hơn nhưng NLL trung bình xấu hơn. Sáu ma trận chiếm 651 288 byte ở 3 bit và 847 896 byte ở 4 bit cho cả hai cách. Cả 36 bản g5 được khôi phục chính xác từng byte. [V5.1](../../docs/BOUNDED_RESULTS.md) đã thử đổi mã nguyên sau khi giữ phép quay. Phép thử đó thay đổi thêm một yếu tố và không đo riêng giá trị của bit dấu.

## Thực thi

Đọc [bộ mã hóa](../../qcalib/sign_rotation.py), [định dạng nền](../../qcalib/byte_budget.py), [tối ưu R](../../qcalib/finite_rotation.py) và [chương trình đánh giá](../../experiments/budget_sign.py). Mã giả cho từng khóa `(offset, layer, bits)` như sau.

```text
raw = read_cached_g5_and_verify_sha()
M, Z = decode(raw)
R, path = refine_rotation(W, M, A, width=16, steps=6)
meta = empty_bitstream()
for U in diagonal_blocks(R, 16):
    H = solve(I + U, I - U)
    scales, codes = ternary_by_prefix(upper_triangle(H).reshape(4, 30))
    append(meta, little_endian_fp16(scales), little_endian_2bit(codes + 1))
assert count(meta) == 4864 and all_sign_bits_zero(raw)
buf = set_mode_and_write_sign_bits(raw, mode=3, bits=meta)
Q, original, Rhat = unpack(buf, return_rotation=True)
assert original == raw and len(buf) == len(raw)
assert close(Rhat.T @ Rhat, I)
evaluate_decoded(Q)
```

Byte thứ tư của header đổi từ 0 thành 3. Chỉ ghi bit 15 của 4 864 từ đầu trong 5 120 từ FP16 cuối payload. Khi đọc, tách metadata trước, xóa dấu bằng mặt nạ `0x7fff`, khôi phục mode 0 rồi mới giải mã g5. Truyền thẳng tensor scale đã nhúng metadata vào kernel cũ sẽ làm sai dấu trọng số.

Từ thư mục gốc, lệnh sau kiểm [g5](../../experiments/results/budget/result.json) và [sign](../../experiments/results/budget/sign.json) với [bảng đã lưu](../../experiments/results/budget/summary.txt) mà không chạy mô hình.

```bash
PYTHONPATH=. python experiments/budget_audit.py | diff -u experiments/results/budget/summary.txt -
```

Nếu có cache gốc, thêm đường dẫn thư mục cha của thư mục fingerprint vào sau `budget_audit.py` để kiểm SHA và phục hồi byte. Git chỉ có hash và số liệu. [Môi trường, lệnh gốc](../../docs/BUDGET_RESULTS.md) và [hash đầu vào](../../experiments/results/budget/inputs.sha256) dùng khi cần dựng đầu vào cho phép thử mới.

## Điều kiện quyết định

**Đã chốt.** Tối thiểu 24/36 cặp thắng, trung vị giảm ít nhất 0,5% trên từng sách, PPL thắng ít nhất 3/4 và phục hồi chính xác g5. V4.1 đạt mức thăm dò. Khả năng chuyển kiến trúc và tốc độ là NOT YET.

**Giả thuyết mới, chưa chạy.** Nếu sai số có hướng chung giữa các hàng, cùng một phép quay sẽ có ích hơn sửa từng hàng độc lập. Kiểm trên một họ kiến trúc khác, hai tập văn bản chưa dùng và các ma trận thỏa bất đẳng thức dung lượng. Khóa trước ba nhánh dùng cùng g5 cùng bộ giải mã scale.

1. Giữ g5 làm mốc. Đối chứng thêm thao tác nhúng toàn 0 phải cho đúng $M$.
2. Dùng bit dấu để sửa residual. Chọn bảy cột có tổng $A_{jj}(M_{ij}-W_{ij})^2$ lớn nhất theo hàng $i$. Lưu một chỉ số cột và một biên độ FP16 cho mỗi cột. Với từng hàng, 3 bit chọn một cột hoặc không sửa, 1 bit chọn dấu. Tối ưu lựa chọn theo $J_A$ sau làm tròn biên độ. Chốt cách tìm biên độ chỉ trên calibration. Ở kích thước gốc cần $7(8+16)+4\cdot1024=4264$ bit. Đệm 0 phần còn lại, tính lại số bit địa chỉ trên kích thước mới.
3. Dùng Cayley như trên. So chiều dài payload, lỗi giải mã, MSE, NLL theo chuỗi, bộ nhớ đỉnh, thời gian khôi phục một lần và thời gian mỗi token khi đã nạp. Đo riêng prefill và decode với cùng batch và phần cứng.

Đề xuất giữ ngưỡng cũ trước g5 và đòi hỏi thêm trung vị giảm MSE dương trước residual trên từng tập, PPL tốt hơn residual ít nhất 3/4 cặp. Nếu chỉ vượt g5, kết luận giới hạn ở giá trị của bit chưa sử dụng. Nếu vượt residual nhưng chi phí suy luận cao, báo riêng đánh đổi này. Chưa khẳng định tính mới trước khi rà tài liệu về tái sử dụng bit dấu, lượng tử ternary và phép quay nén.

## Bàn giao

Chép đoạn này vào cuộc trò chuyện mới.

> Mở [lhaochen118-ship-it/QuantizeMath](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/research/minimax-rotation-feedback) trên nhánh `research/minimax-rotation-feedback`. Đọc `ideas/03-sign-bit-cayley/README.md`, `docs/RULES.md`, `docs/HANDOFF.md` và `docs/BUDGET_RESULTS.md`. Kiểm số V4.1 từ JSON. Không chấm lại cấu hình hợp lệ. Rà kết quả mới hơn rồi khóa cách so g5, sửa residual và Cayley cùng byte trên kiến trúc khác. Ghi dự đoán, phép kiểm khôi phục, tiêu chí và chi phí trước khi chấm. Tách bằng chứng cũ khỏi kết quả mới, giữ cả ca âm và báo bằng tiếng Việt.
