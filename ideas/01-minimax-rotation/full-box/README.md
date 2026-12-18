# V13.1 · Lưới nguyên toàn hộp thay đổi số mũ

[Kế hoạch](FREEZE.md) · [Tính độc lập trên Kaggle CPU](../../../experiments/kaggle/qm13_box.py) · [Số liệu](../../../experiments/results/angular/schur/box.json)

## Trực giác

Ở [V10.1](../pair-circle/README.md) mỗi mã bắt buộc chạm biên hộp. Khi cho phép cả điểm bên trong, các tia có mẫu số nhỏ có thể lấp các khe ở giữa. Khe thưa vẫn tồn tại gần các trục. Một phép quay chung có thể giúp mọi hàng tránh đồng thời các vùng thưa nếu số hàng cố định.

## Công thức

**Mệnh đề.** Với r hàng đơn vị trong mặt phẳng, $r\ge2$ cố định, cho phép giải mã bằng các hướng
$$A_q=\{z/\|z\|_2:0\ne z\in\mathbb Z^2,\ \|z\|_\infty\le q\}$$
rồi tác động một phép quay chung. Chi phí là trung bình khoảng cách dây cung bình phương. Tối ưu sau khi biết các hàng, lấy trường hợp xấu nhất. Khi đó
$$D(q,r)=\Theta_r(q^{-4}).$$
Cận trên vẫn đạt với một danh sách công khai $O_r(1+\log q)$ phép quay độc lập dữ liệu, tức $O_r(1+\log\log(q+1))$ bit chỉ mục dùng chung. Kết quả danh sách là tồn tại, xem [V13.2](../phase-list/README.md) cho bộ tạo tất định với hằng số khác.

**Cận dưới.** Hai hướng khác nhau không đối nhau có định thức nguyên trước chuẩn hóa với trị tuyệt đối ít nhất một. Vì mỗi chuẩn không quá $\sqrt2 q$, khoảng cách dây cung ít nhất $\delta=1/(2q^2)$. Hai hướng đối nhau cách 2. Chọn cặp hàng thật cách nhau $\delta/2$. Mã trùng hoặc cách nhau ít nhất $\delta$. Quay chung giữ nguyên khoảng cách. Tổng hai chuẩn lỗi ít nhất $\delta/2$, nên trung bình bình phương ít nhất $1/(64q^4)$. Lặp cặp này cho $\lfloor r/2\rfloor$ cặp, thêm hàng bất kỳ nếu r lẻ.

**Cận trên.** Sau quay đều ngẫu nhiên, gấp từng hướng vào góc phần tám đầu bằng đối xứng lưới. Mỗi góc có phân phối đều trên $[0,\pi/4]$. Không cần các góc độc lập. Hệ số góc $x\in[0,1]$ có mật độ $4/(\pi(1+x^2))$. Chia phần lẻ của $0,x,\ldots,qx$ vào q khoảng bằng nhau. Có hai điểm cùng khoảng, do đó tồn tại $1\le b\le q,0\le a\le b$ với $|bx-a|\le1/q$. Mọi x có nghiệm mẫu số $b<\eta q$ thuộc hợp các khoảng độ dài $2/(qb)$ quanh $a/b$. Tổng độ dài bị chặn bởi
$$\sum_{1\le b<\eta q}(b+1)2/(qb)\le4\eta.$$
Xác suất ít nhất một trong r hàng rơi vào hợp này không quá $16r\eta/\pi$. Chọn $\eta=1/(16r)$ cho xác suất nhỏ hơn $1/2$. Khi tránh được, mọi hàng có $|x-a/b|\le16r/q^2$. Hàm arctan là 1-Lipschitz, dây cung không vượt góc, và có thể hoàn nguyên đối xứng cho từng điểm nguyên. Một phép quay chung cho lỗi mỗi hàng không quá $(16r/q^2)^2$.

**Từ pha liên tục sang chỉ mục.** Đặt lưới góc bán kính $q^{-2}$ cho mỗi hàng, kích thước không quá $Cq^2$. Với một bộ r hướng lưới, xác suất k pha độc lập đều thất bại nhỏ hơn $2^{-k}$. Lấy $k>r\log_2(Cq^2)$ thì theo chặn hợp có danh sách thành công cho mọi bộ. Với đầu vào bất kỳ, xấp xỉ từng hàng bằng điểm lưới gần nhất và dùng danh sách đó. Tam giác tăng cận chuẩn mỗi hàng lên $(16r+1)/q^2$. Mẫu số của từng hàng được phép khác nhau. Không mã hóa cả r pha riêng.

**Giới hạn.** Hằng số phụ thuộc r. Nếu số hàng tăng theo q thì chưa kết luận cùng tốc độ. Cần chuẩn hóa trên từng tia hoặc scale riêng đủ chính xác. Không chuyển trực tiếp sang GPTQ có FP16 scale, zero point và nhóm 32 chiều. Số hướng cũng tăng khi chuyển từ biên sang toàn hộp. Đây là so sánh theo q, không phải hai gói có cùng ngân sách bit tối ưu. Tham khảo [hướng chiếu Farey](https://www.sciencedirect.com/science/article/pii/S1571065304004822) cho liên hệ với xấp xỉ hữu tỉ. Bước chia khoảng dùng nguyên lý Dirichlet cổ điển, không nhận nó là mới. Chưa xác nhận ưu tiên cho tổ hợp cận trên và dưới.

## Bằng chứng

Với r=2, dùng đối xứng góc phần tư và liệt kê toàn bộ tia nguyên nguyên thủy. Tính khe lớn nhất của tập hiệu, áp công thức pha chung. 47 giá trị q từ 2 tới 48 thỏa cả hai cận đã chốt, độ dốc log–log từ 12 tới 48 bằng −4,1442. Với q=48 rủi ro bằng khoảng $4.19\cdot10^{-9}$. Kiểm số này chỉ cho phép pha liên tục. Corollary về danh sách công khai là suy luận bổ sung sau chốt.

## Thực thi

Liệt kê tia, thu gọn modulo góc phần tư, sắp các hiệu và đo khe kể cả nối vòng. Kiểm tọa độ đối xứng và điểm trên trục. Sau đó thống kê slope trên miền đã khai báo.

## Điều kiện quyết định

PASS kiểm cặp. Kiểm danh sách công khai được tách sang V13.2. Chưa có phản biện chuyên gia. Không thay cận biên V10.1 bằng cận này nếu tập mã bắt buộc chạm biên.

## Bàn giao

> Repo lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback. Đọc ideas/01-minimax-rotation/full-box, kiểm lại lượng từ danh sách cố định và cận tăng theo số hàng. Tìm danh sách tường minh hoặc chứng minh cần bao nhiêu địa chỉ.
