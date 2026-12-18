# 04 · V4 · So phép quay và tăng số scale ở cùng dung lượng

**Nền thực nghiệm của bài 2.** Khi chỉ có một scale mỗi hàng, phép quay khối 16 giúp giảm MSE. Nhưng nếu chi cùng số byte cho năm scale mỗi hàng, cả ba cách lưu phép quay được kiểm ở V4 đều thua đối chứng tương ứng về MSE trên cả hai sách. Đây là lý do [V4.1](../03-sign-bit-cayley/README.md) chuyển sang tận dụng bit dấu.

## Trực giác

Mỗi nhóm cột dùng chung một bước lượng tử cho từng hàng. Nếu một trọng số rất lớn ấn định bước cho cả hàng thì những trọng số nhỏ chịu sai số làm tròn lớn. Tăng số nhóm giúp giảm ảnh hưởng này ngay khi chọn lưới. Phép quay sau lượng tử hóa có vai trò khác. Nó điều chỉnh hướng của sai số theo các activation quan trọng nhưng không khôi phục toàn bộ thông tin đã mất khi làm tròn.

Câu hỏi thứ nhất là giữ nguyên số scale rồi thêm phép quay có ích không. Câu hỏi thứ hai là cùng một tệp nặng từng ấy byte, cách phân bổ nào tốt hơn. Cần đối chứng riêng cho từng câu hỏi.

## Công thức

Với $W\in\mathbb R^{m\times d}$, $m=1024,d=256$, đặt $S=X^\top X/n$, $A=S+\operatorname{tr}(S)I/d$. Tối ưu $J_A(E)=\operatorname{tr}(EAE^\top)$ cho sai số $E=M-W$. Mỗi hàng có $g$ scale, các cột chia bằng `np.array_split` thành $g$ nhóm liên tiếp. Đặt $K=2^{b-1}-1$, $Z_{ij}\in[-K,K]\cap\mathbb Z$, $M_{ij}=s_{i,g(j)}Z_{ij}$.

**Cập nhật hàng.** Với residual hàng $e$ và vector $z$ bằng mã một nhóm, đệm 0 bên ngoài, đổi scale thêm $t$ cho $e'=e+tz$. Khai triển cho độ tăng $2teAz^\top+t^2zAz^\top$. Vì vậy

$$
s'=\max(0,s-eAz^\top/(zAz^\top)),\qquad
Z_j'=\operatorname{clip}_{[-K,K]}\operatorname{round}\left(Z_j-\frac{(eA)_j}{s_{g(j)}A_{jj}}\right).
$$

Hai công thức áp dụng lần lượt. Giữ giá trị cũ nếu mẫu tương ứng bằng 0. Phải cập nhật residual ngay sau mỗi thay đổi và dùng cả hàng trong tử số, vì các nhóm vẫn tương quan qua $A$.

**Dung lượng chính xác.** Header 4 byte chứa phiên bản, độ rộng mã, số nhóm và mode. Sau header là $Z+K$ đóng gói theo bit, scale FP16 và phần quay. Mỗi ma trận tốn

$$
B=4+\lceil mdb/8\rceil+2mg+B_R.
$$

| Kiểu | Dữ liệu quay | $B_R$ mỗi ma trận |
| --- | --- | ---: |
| `g` | Không quay | 0 byte |
| `dense` | 16 khối $16\times16$ FP16 | 8 192 byte |
| `compact` | Mỗi khối có 120 số INT8 và 4 scale FP16 | 2 048 byte |

Mỗi scale thêm cho toàn bộ hàng tốn $2m=2048$ byte. Do đó `dense1` ngang `g5`, `compact1` ngang `g2`, `compact4` ngang `g5`. Số cuối tên là số scale trọng số mỗi hàng. Bản compact lưu $H=(I+R)^{-1}(I-R)$ từng khối. Chia tam giác trên thành 4 nhóm 30, mỗi nhóm có scale $\max(\max |h|/127,2^{-24})$ làm tròn FP16. Dựng lại phần phản đối xứng rồi áp dụng Cayley lần nữa. Điều kiện là $I+R$ khả nghịch. Bản dense làm tròn trực tiếp nên không bảo đảm trực giao chính xác sau lưu.

## Bằng chứng

[Giao thức V4](../../docs/BUDGET_FREEZE.md) dùng Pythia-31M, 6 MLP up, 3 và 4 bit. Mỗi lượt hiệu chuẩn dùng 512 token Pride and Prejudice tại một trong các offset 8192, 32768, 65536. Mỗi tập đánh giá gồm 8 chuỗi 128 token từ offset 8192. Đo MSE trước GELU trên activation gốc bằng $J_{S_{\rm test}}(Q-W)/J_{S_{\rm test}}(W)$, với $Q$ giải mã từ tệp. PPL thay sáu ma trận đồng thời, chỉ dùng offset hiệu chuẩn 8192, lấy exp của NLL trung bình trên 1 016 target mỗi sách.

| Sáu ma trận | 3 bit | 4 bit |
| --- | ---: | ---: |
| g1 | 602 136 byte | 798 744 byte |
| g2, compact1 | 614 424 byte | 811 032 byte |
| g5, dense1, compact4 | 651 288 byte | 847 896 byte |

Bảng ghi số thắng và trung vị $100(1-L_{\rm mới}/L_{\rm mốc})$. Mỗi sách có $6\times3\times2=36$ cặp dùng chung mô hình và mẫu test.

| Mới / mốc | Alice | Frankenstein | PPL thấp hơn |
| --- | ---: | ---: | ---: |
| dense1 / g1, tốn thêm byte | 36/36 · +1,428% | 36/36 · +1,610% | 3/4 |
| dense1 / g5 | 0/36 · −44,252% | 0/36 · −43,924% | 1/4 |
| compact1 / g2 | 0/36 · −13,915% | 0/36 · −13,658% | 1/4 |
| compact4 / g5 | 0/36 · −4,924% | 0/36 · −5,140% | 2/4 |

Đáng chú ý, trên Alice 4 bit, compact4 đạt PPL 53,027 so với g5 53,788 dù thua về MSE. Báo riêng từng chỉ số. Đây là dung lượng tệp của sáu ma trận, chưa đo VRAM, tốc độ, chi phí nạp hoặc toàn mô hình.

## Thực thi

Đối chiếu [mã phân nhóm và đóng gói](../../qcalib/byte_budget.py), [feedback](../../qcalib/core.py), [bước quay](../../qcalib/finite_rotation.py) và [vòng đánh giá](../../experiments/budget.py). Bước quay tối ưu $J_A(MR-W)$ từ $I$ trên từng khối bằng sáu bước chiếu polar có kiểm giảm như [V3](../05-v3/README.md). V4 học $R$ trước khi làm tròn scale sang FP16. V4.1 học trên g5 đã giải mã.

```text
A = gram(X) + mean(diag(gram(X))) * I
C = reverse_both_axes(feedback_matrix(reverse_both_axes(A)))
for g in [1, 2, 4, 5]:
    scales = group_absmax(W, g) / K
    replace_zero_initial_scales_by_one()
    Z = GPTQ_descending_with_feedback_across_groups(W, scales, C)
    refit_all_group_scales_in_order()
    repeat 4 times:
        sweep_integer_codes_from_last_column_to_first()
        refit_all_group_scales_in_order()
        check_loss_did_not_increase()
    if g in [1, 4]:
        R = refine_rotation(W, Z * expand(scales), A, 16)
    for mode in {1:[0,1,2], 2:[0], 4:[2], 5:[0]}[g]:
        raw = encode(Z, scales, bits, mode, R_if_used)
        Q, recovered = decode(raw)
        assert recovered == Z and all_finite(Q)
        record(key, byte_length(raw), sha256(raw), teacher_loss(Q))
```

Từ gốc repo, kiểm [JSON gốc](../../experiments/results/budget/result.json) theo [bảng kiểm toán](../../experiments/results/budget/summary.txt) bằng lệnh sau.

```bash
PYTHONPATH=. python experiments/budget_audit.py | diff -u experiments/results/budget/summary.txt -
```

[Script kiểm](../../experiments/budget_audit.py) xác nhận đủ 216 bản ghi V4. Có cache thì truyền thêm đường dẫn thư mục cha của fingerprint để kiểm SHA và giải mã từng tệp. [Báo cáo](../../docs/BUDGET_RESULTS.md) ghi phiên bản, nguồn, lệnh đầy đủ và [manifest](../../experiments/results/budget/inputs.sha256). Giữ hash đầu vào và kiểm nhân quả theo prefix. Không chấm lại bảng này khi số liệu hợp lệ.

## Điều kiện quyết định

**Gốc.** Mỗi sách cần ít nhất 24/36 thắng và giảm trung vị ít nhất 1%, PPL cần thắng ít nhất 3/4. Tín hiệu chuyển từ Pythia-14M sang 31M đạt khi so dense1 với g1. Các đối chứng cùng byte chưa đạt. Xếp PARTIAL và ưu tiên g5 trong ngân sách cao của V4. Kết quả không bao quát mọi phân bổ byte.

**Giả thuyết mới, chưa chạy.** Lợi thế của g5 có thể phụ thuộc tỷ lệ $m/d$. Giữ khối 16, chi phí dense tương đương $16d/m$ scale bổ sung mỗi hàng, compact tương đương $4d/m$. Khi $m/d$ lớn, lưu một phép quay dùng chung tương đối rẻ hơn. Trước khi đo, phân tầng ma trận theo tỷ lệ này, tách từng loại projection và khóa hai corpus mới. Ghép các cặp có cùng $m,d,b$ và cùng số byte thật. Nếu số scale tương đương không nguyên, chỉ dùng các kích thước cho phép ghép chính xác trong phân tích chính. Báo các trường hợp bị loại.

Đề xuất kiểm thêm phân vị của tỷ số absmax toàn hàng so với từng nhóm trên calibration. Dự đoán g5 lợi hơn khi tỷ số cao. Chốt cách chia tầng trước khi xem test. Giữ tiêu chí ít nhất 2/3 số cặp thắng, trung vị giảm 1% mỗi corpus và 3/4 cặp PPL. Nếu thắng riêng trong một tầng, chỉ kết luận trong tầng đã chốt. Khi không thắng, kiểm lại byte, scale FP16, chiều nhân và một kích thước khác trước khi đánh giá hướng khoa học.

## Bàn giao

> Dùng [lhaochen118-ship-it/QuantizeMath](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/research/minimax-rotation-feedback) nhánh `research/minimax-rotation-feedback`. Đọc `ideas/04-equal-memory/README.md`, `docs/RULES.md`, `docs/HANDOFF.md` và `docs/BUDGET_RESULTS.md`. Kiểm lại bảng từ dữ liệu lưu, không chạy lại V4. Lập bảng chi phí theo kích thước ma trận mới, khóa các cặp cùng byte, kiểm round-trip và chỉ đánh giá cấu hình chưa có. Phân biệt lợi ích khi giữ số scale với lợi ích khi giữ dung lượng. Giữ V4.1 ở phân tích riêng và báo cả MSE, PPL, chi phí bằng tiếng Việt.
