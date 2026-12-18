# 01C · Tối ưu qua tương quan giữa các nhóm

[Chốt V8.2](FREEZE.md) · [Triển khai](../../../experiments/joint_search.py) · [Số liệu từng lớp](../../../experiments/results/angular/joint.json) · [Tổng hợp](../../../experiments/results/angular/plane.md).

## Trực giác

Hai lỗi có thể triệt tiêu nhau trên calibration và cộng nhau khi chuyển sách. Lựa chọn theo từng nhóm bỏ qua khả năng triệt tiêu. Lựa chọn theo toàn ma trận có thể khớp nhầm tương quan nhiễu. Thử nghiệm đặt câu hỏi liệu tối ưu mục tiêu chính xác hơn có thực sự tốt hơn trên test.

## Công thức

Tại lớp có $d$ cột, lấy $S=X^\top X/n$, $H=S+0.1\operatorname{tr}(S)I/d$, sai số hiện hành $E$. Đổi nhóm $J$ bằng hiệu $D=E_{J,\mathrm{new}}-E_{J,\mathrm{old}}$. Khai triển hai lần tích chéo trong $L=\operatorname{tr}(EHE^\top)$ cho

$$
\Delta L=2\langle D,(EH)_{:,J}\rangle_F+\operatorname{tr}(D H_{JJ}D^\top).
$$

Lưu $Y=EH$ và cập nhật $Y\leftarrow Y+D H_{J,:}$. Không cần nhân lại toàn ma trận ở từng lựa chọn. Giữ ứng viên cũ khi hòa giúp thuật toán không đổi giữa các nghiệm cùng loss. Tập phương án hữu hạn và mỗi bước chấp nhận có cải thiện nghiêm nên nếu chạy đến dừng sẽ không có chu trình. Hai sweep không bảo đảm nghiệm tối ưu toàn cục.

**Giới hạn của việc chuyển loss.** Giả sử lớp target chứa chính $G_0=\operatorname{blockdiag}(S_{JJ})$ và các tổ hợp dấu theo nhóm của một Gram có các khối chéo đó. Nghiệm ban đầu là tối ưu tại $G_0$. Nếu đổi sang nghiệm làm tăng lỗi chéo theo nhóm thì không thể trội đồng loạt trên lớp, vì trung bình Gram khi đổi dấu độc lập cũng bằng $G_0$. Điều này giải thích rủi ro khi kỳ vọng triệt tiêu ở miền khác.

## Bằng chứng

So sánh 6 lớp × 2 độ rộng bit, đủ 7 **ID khác nhau** cho mỗi solver, số byte không đổi. Bổ sung hoán vị và bước lân cận cho Givens ở nhóm bị trùng. Plane ban đầu dùng lại số đo thông qua hash.

| So sánh trên test | Số thắng | Trung vị giảm MSE |
|---|---:|---:|
| Plane từng nhóm / Givens từng nhóm | 8/12 | +0,354% |
| Plane toàn Gram / Plane từng nhóm | 4/12 | −0,693% |
| Givens toàn Gram / Givens từng nhóm | 5/12 | −0,206% |
| Plane toàn Gram / Givens toàn Gram | 4/12 | −0,387% |

Hàm mục tiêu calibration không tăng ở 24/24 cấu hình, thay 2253/3456 lựa chọn nhóm. Vì tập V8.1 đã mở, V8.2 là thăm dò. Cùng số ID không đồng nghĩa bảy phép quay khác nhau về hình học.

## Thực thi

```text
build seven distinct codes per group and decode the actual weight payloads
start at separate group minima under S
set Y = E H
for j in ascending then descending group order:
    compute all delta costs including current assignment
    accept only a strict improvement, update E and Y
    keep the previous ID on ties
verify direct objective, repack, independently decode and compare
```

Để rà nhanh, kiểm từng phần tử history trong JSON, so sha_before với search.json, phát hiện thay đổi khi chỉ mục không đổi và đối chiếu byte gốc. Dùng [audit](../../../experiments/plane_audit.py). Xem [đặc tả](../../../docs/ANGULAR_REPRO.md) về đầu vào.

## Điều kiện quyết định

PASS kỹ thuật với tính đơn điệu và kiểm decode. PARTIAL nghiên cứu, không dùng tối ưu xuyên nhóm làm mặc định. Thay vì dò thêm hyperparameter trên test cũ, lần sau hãy khóa trước một miền calibration tách biệt để chọn cường độ tương quan, chọn quy tắc trước khi nhìn checkpoint mới. Nếu mở thí nghiệm này, tạo thư mục mới theo quy tắc repo.

## Bàn giao

> Repo lhaochen118-ship-it/QuantizeMath, nhánh research/minimax-rotation-feedback, đọc ideas/01-minimax-rotation/joint-search và kết quả V8.2. Giữ kết quả âm, không chạy lại cell cũ. Ưu tiên giải thích khi nào tương quan chéo chuyển miền và khi nào gây overfit. Khóa đối chứng, byte, số ID và nơi chọn tham số trước chạy.
