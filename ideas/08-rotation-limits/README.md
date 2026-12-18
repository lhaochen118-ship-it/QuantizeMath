# 08 · Rotation Limits — phép quay có thể giảm absmax đến đâu?

**Vai trò.** Bổ trợ paper 1 ở phần giới hạn của mục tiêu, đủ căn cứ phát triển riêng nếu thu được kết quả ngoài phân phối Gaussian. Đừng ghép cận dưới ở đây vào định lý P một cách cơ học. Hai bài toán đo hai đại lượng khác nhau.

**Nguồn cố định.** Repo [QuantizeMath](https://github.com/lhaochen118-ship-it/QuantizeMath) có nhánh lịch sử `claude/sweet-curie-uy9l4o`, commit [fc66512](https://github.com/lhaochen118-ship-it/QuantizeMath/commit/fc66512d7fb7fc39d0607ddb223c06443faedd68). Đọc [chứng minh, Part IV và VI](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/fc66512d7fb7fc39d0607ddb223c06443faedd68/docs/RESEARCH.md), [code](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/fc66512d7fb7fc39d0607ddb223c06443faedd68/experiments/rotation_limits.py) và [output C0–C9](https://github.com/lhaochen118-ship-it/QuantizeMath/blob/fc66512d7fb7fc39d0607ddb223c06443faedd68/experiments/rotation_limits_output.txt). Tệp cùng tên RESEARCH.md ở nhánh hiện tại nói về hướng khác.

## Trực giác

Một bộ lượng tử dùng một scale cho nhiều tọa độ phải chọn bước đủ lớn để chứa phần tử cực đại. Nếu một hướng mang phần lớn năng lượng, dàn đều nó lên nhiều trục sẽ hạ cực đại. Nếu năng lượng nằm đều trong mọi hướng của Gaussian thì phép quay không làm thay đổi phân phối. Điều cần ước lượng trước khi train rotation là khoảng cách giữa phép quay ngẫu nhiên và trường hợp tốt nhất mà phổ còn cho phép.

Hãy phân biệt ba lớp đối tượng. Thứ nhất là một phép quay cố định trước khi thấy token đánh giá. Thứ hai là phép quay Haar độc lập với token. Thứ ba là phép quay biết chính token và có thể dàn vector này thành các tọa độ bằng nhau. Cận dưới bên dưới dùng lớp thứ nhất. Không được dùng lớp thứ ba làm thuật toán nếu không tính chi phí truyền cơ sở cho decoder.

## Công thức

Đặt $\Sigma=\mathbb E[xx^\top]$, $\lambda_1\ge\cdots\ge\lambda_d$, $M(U)=\mathbb E_x\|Ux\|_\infty^2$ và $\gamma_k=\mathbb E\max_{i\le k}g_i^2$, $g_i$ chuẩn độc lập. Điều kiện trên $x$, hướng sau Haar đều trên mặt cầu. Viết Gaussian bằng tích độ dài với hướng độc lập, thu được

$$
\mathbb E_{U\sim Haar}M(U)=\frac{\operatorname{tr}\Sigma}{d}\gamma_d.
$$

Chỉ cần moment hai hữu hạn. Với Gaussian tâm 0, định lý 2 của tài liệu gốc cho

$$
\min_U M(U)\ge L=\frac1d\max_{1\le k\le d}k\lambda_k\gamma_k.
$$

Cách suy luận là lấy $k$ hướng đầu, hạ các trị riêng ở đó về $\lambda_k$ rồi bỏ phần dư Gaussian độc lập bằng Jensen. Các hàng của khung trực chuẩn thu được có tổng tích ngoài bằng $I_k$. Áp dụng Brascamp–Lieb cho biến cố mọi tọa độ nằm trong một khoảng, sau đó dùng tính lõm theo trọng số hàng. Tích phân theo đuôi cho công thức trên. Đọc đầy đủ Bổ đề 5 và Định lý 2 trước khi đổi giả thiết.

Tỷ số lợi ích tối đa so với **trung bình** Haar bị chặn bởi $\operatorname{tr}(\Sigma)\gamma_d/\max_k k\lambda_k\gamma_k$. Với phổ phẳng hạng $r$ và $r\mid d$, đặt $d/r$ bản sao trên các tọa độ riêng biệt cho từng vector riêng, nhân $\sqrt{r/d}$. Các cột rời nhau có norm 1, hoàn thiện thành ma trận trực giao. EBH đạt chính xác $M=(r\lambda/d)\gamma_r$. Nếu $r$ không chia hết $d$, không được khẳng định đẳng thức đó. Với mô hình nhiễu tỷ lệ bình phương bước, quy đổi tỷ số $G$ thành $\frac12\log_2 G$ bit tương đương chỉ là diễn giải của mô hình.

## Bằng chứng

- C4 và C5 kiểm phổ phẳng. Ở $d=4096,r=64$, dòng C5 báo gain thực nghiệm 2,10 lần so với đối chứng RHT, tương đương khoảng 0,53 bit. Haar lý thuyết và RHT thực nghiệm không đồng nhất. Dữ liệu hữu hạn có thể cho trung bình EBH hơi dưới cận kỳ vọng.
- C7 cho phản ví dụ Rademacher. Nếu các tọa độ độc lập nhận dấu đều, $\Sigma=I$ nhưng $M(I)=1$ trong khi Haar cho $\gamma_d$. Nhận dạng cấu trúc phi Gaussian từ phổ đơn thuần là bất khả thi.
- Một mở rộng có thể suy thẳng. Nếu $x=R L v$ với $v$ đều trên cầu, $R$ độc lập, $\mathbb ER^2=d$, thì $M(U)=d\mathbb E_v\|ULv\|_\infty^2$ đúng bằng Gaussian cùng hình dạng. Điều này do tính thuần nhất bậc hai, không cần moment bốn. Vì vậy phát biểu “cần Gaussian” nên đọc là “không thể tùy ý bỏ giả thiết phân phối”. Đuôi nặng do bán kính độc lập **không đủ** để phá cận. Liên hệ [A1](../../docs/ANGULAR_THEORY.md).
- [Mệnh đề F](../../docs/FINITE_GUARD.md) dùng tổng trị tuyệt đối của hệ số feedback để chặn bước an toàn. Khi có hồi tiếp thì $M(U)$ không còn tự quyết định MSE.

## Thực thi

Không cần checkout nhánh cũ để đọc. Từ root dùng các lệnh chỉ đọc.

```bash
git show fc66512d7fb7fc39d0607ddb223c06443faedd68:docs/RESEARCH.md
git show fc66512d7fb7fc39d0607ddb223c06443faedd68:experiments/rotation_limits_output.txt
```

**Thí nghiệm mới đề xuất.** Tách sai khác theo góc khỏi sai khác do bán kính. Chọn activation được phép dùng, freeze layer, token và ngân sách bit trước. Mỗi layer dùng cùng lưới, chia dữ liệu theo tài liệu, fit $U$ và phổ trên calibration rồi cố định cả hai.

```text
fit L on calibration and store its condition and regularization
for each held-out group compute whitened direction v and radius r
compare actual x, radius-shuffled x and uniform-direction surrogate
for U in {identity, independent Haar, EBH, optimized on calibration}:
    record peak squared, storage and post-decode reconstruction
compare the fixed-direction paired differences by document
```

Đừng dùng eigenvalue mẫu trên test như cận population chắc chắn. Đánh giá cận ban đầu trên synthetic có phổ biết trước. Với dữ liệu thật, ghi rõ phổ ước lượng và sai số do split. Nếu có lợi ích phi Gaussian, kiểm vai trò của phụ thuộc giữa $R$ và $v$ bằng phép hoán vị có giữ norm và đối chiếu cả zero row.

## Điều kiện quyết định

- **PASS toán** nếu công thức Haar và trường hợp phổ phẳng khớp kỳ vọng trong dung sai đã khóa, đổi luật bán kính độc lập không làm đổi kỳ vọng sau chuẩn hóa. Kiểm d=1, r=1, r=d và trường hợp không chia hết.
- **PASS thực nghiệm** chỉ khi thay đổi hướng cải thiện cả lỗi sau decode ở cùng ngân sách và phép đo trên dữ liệu mới theo ngưỡng chốt trước. **PARTIAL** nếu chỉ giảm peak hoặc chỉ một miền.
- **NOT YET** khi phổ calibration không ổn định hoặc trial dùng chung token thiếu kiểm soát. **FAIL** chỉ sau khi sửa sai quy ước covariance, thứ tự phép nhân và thử setup khác vẫn cho kết quả rõ ràng bất lợi.

## Bàn giao

> Đọc repo lhaochen118-ship-it/QuantizeMath, nhánh research/minimax-rotation-feedback, bắt đầu ở ideas/08-rotation-limits/README.md. Đọc đúng công trình nguồn tại fc66512. Phát triển giới hạn absmax dưới luật elliptical và phụ thuộc bán kính–hướng. Không chạy lại C0–C9. Đừng thay loss absmax cho trace oracle P. Nếu mở hướng mới, tạo thư mục con trước khi chạy. Lưu kế hoạch, code, output, kiểm toán và kết quả âm trên GitHub.
