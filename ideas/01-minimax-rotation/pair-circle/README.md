# V10.1 · Giá chính xác của phép quay chung trong hai chiều

[Kế hoạch](FREEZE.md) · [Kiểm độc lập trên Kaggle CPU](../../../experiments/circle_pair.py) · [Số gốc](../../../experiments/results/angular/schur/circle.json) · [Bài toán V10](../sharing-limit/README.md)

## Trực giác

Một phép quay chung thay đổi góc tuyệt đối nhưng giữ nguyên chênh lệch góc giữa hai hàng. Ta chỉ cần tìm chỗ trống lớn nhất trong tập hiệu góc. Kiểm Kaggle gợi ý khe lớn nhất của tập hiệu chính bằng khe nhỏ nhất của các hướng gốc. Công thức cụ thể dưới đây được suy ra **sau** khi mở bảng, không phải giả thuyết đã đăng ký.

## Công thức

Ở $d=2,r=2$, mỗi hàng vào và ra chuẩn 1, lưới là các điểm nguyên trên biên hộp $\|z\|_\infty=q$, chia cho chuẩn Euclid. Encoder biết cả hai hàng và tự chọn một phép quay chung tùy ý. Với mất mát trung bình bình phương khoảng cách dây cung, ta có chính xác

$$D_{\rm chung}(q)=4\sin^2\!\left(\tfrac18\arctan\tfrac1{2q-1}\right),\qquad \lim_{q\to\infty}q^2 D_{\rm chung}(q)=1/64.$$

**Bước 1.** Gọi A là tập góc của các hướng mã và $\beta$ là góc tương đối của hai hàng thật. Nếu hai hướng mã có góc tương đối $\alpha$, ký hiệu $\theta\in[0,\pi]$ là độ lệch góc nhỏ nhất giữa $\alpha,\beta$ modulo $2\pi$. Tối ưu pha chung cho tổng hai cosine bằng $2\cos(\theta/2)$ do cộng hai vector đơn vị. Lỗi trung bình là $2-2\cos(\theta/2)$. Cho chọn mã tốt nhất tương đương tìm phần tử gần $\beta$ nhất của $A-A$. Góc khó nhất là trung điểm một khe lớn nhất g của tập hiệu. Vậy giá trị là $4\sin^2(g/8)$.

**Bước 2.** Trong một phần tám đường tròn, các góc liên tiếp là $\arctan(i/q)$ với $0\le i\le q$. Hiệu liên tiếp bằng $\arctan(q/(q^2+i(i+1)))$, giảm từ $a=\arctan(1/q)$ đến $m=\arctan(1/(2q-1))$. Do đối xứng, mọi khe nằm trong $[m,a]$. Không có hiệu dương nhỏ hơn m, nên $g\ge m$.

**Bước 3.** Chọn hai góc liên tiếp $b,b+m$ trong A. Tập hiệu chứa $A-b$ và bản dịch của nó đi $-m$. Trong mỗi khe độ dài L của tập thứ nhất, đặt điểm cách đầu phải m về phía trái từ tập thứ hai. Vì $m\le L\le a\le2m$ (tính lõm của arctan trên nửa trục dương), hai khe mới đều dài tối đa m. Suy ra $g=m$. Giới hạn theo q theo khai triển sin và arctan tại 0.

**Tổng quát hóa ngắn.** Chứng minh khe dùng được cho mọi tập hữu hạn trên đường tròn có khe lớn nhất không quá hai lần khe nhỏ nhất. Không suy rộng chính xác sang nhiều hơn hai hàng, số bit phép quay hữu hạn hoặc cho phép scale thay đổi.

## Bằng chứng

Job riêng tư trên Kaggle CPU chạy đủ q từ 1 đến 64. Mỗi q đối chiếu tối ưu pha trực tiếp trên mọi cặp hướng tại một trung điểm xấu nhất và 16 góc khác. Tất cả 1.088 phép so khớp trong dung sai. Sai số lớn nhất của công thức đóng cho g dưới $5.1\cdot10^{-16}$. Không dùng số đo để thay bước chứng minh.

Đã tra cứu các nhóm từ khóa về phủ cầu, chênh lệch góc điểm lưới, Procrustes đồng thời và phép quay chung trong PTQ. [Lượng tử trên mặt cầu](https://www.mdpi.com/2227-7390/14/1/63) và [QuIP#](https://arxiv.org/abs/2402.04396) liên quan ở mức bài toán. Cộng pha và khe góc là công cụ chuẩn. Trong phạm vi tra cứu chưa xác nhận một định lý trùng cả lưới biên, hai hàng và mất mát này. Chưa đủ để tuyên bố ưu tiên.

## Thực thi

Liệt kê điểm biên, sắp xếp hiệu modulo, thêm khe nối vòng. Đối chứng tối ưu trực tiếp dùng chuẩn của tổng hai vector sau khi dịch một góc. Giữ nguyên seed và JSON của job. Đối chiếu hậu nghiệm bằng audit của V12.

## Điều kiện quyết định

PASS kiểm số đã chốt. Công thức đóng cần phản biện bên ngoài. Nếu nới lưới sang mọi điểm hộp, phải tính lại tập hiệu.

## Bàn giao

> Đọc lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback, ideas/01-minimax-rotation/pair-circle. Kiểm lượng từ về scale và góc chung. Ưu tiên tìm tiền lệ công thức đóng trước khi nhận tính mới.
