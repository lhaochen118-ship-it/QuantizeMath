# V13.2 · Dựng danh sách quay chung bằng trọng số nhân

[Chốt](FREEZE.md) · [Mã](../../../experiments/phase_list.py) · [Chứng chỉ số](../../../experiments/results/angular/schur/list.json)

## Trực giác

Dùng [phương pháp trọng số nhân của Arora, Hazan và Kale](https://theoryofcomputing.org/articles/v008a006/v008a006.pdf) như một công cụ đã biết. Tính mới của ứng dụng cho tập hướng nguyên chưa được xác nhận. Ở [toàn hộp](../full-box/README.md) ta mới biết tồn tại một danh sách ngắn. Ta chỉ cần mỗi hàng gặp ít hơn một phần r các pha xấu trong cùng danh sách. Khi đó hợp của r tập xấu không phủ hết danh sách. Điều này tránh liệt kê lưới tích có $q^{2r}$ phần tử.

## Công thức

Đặt $N=q^2$, $h=\pi/(2N)$, góc modulo $\pi/2$. Khoảng cách góc tới tia gần nhất $d(t)$ là 1-Lipschitz. Lấy ngưỡng nhỏ nhất $\tau$ để $B=\{i:d(ih)>\tau\}$ có nhiều nhất $N/(4r)$ phần tử. Theo chứng minh toàn hộp với $\eta=1/(24r)$, tỷ lệ liên tục có $d>24r/q^2$ không quá $16/(24\pi r)<1/(4r)$. Mỗi điểm lưới có $d>24r/q^2+h/2$ kéo theo cả ô quanh nó xấu ở ngưỡng liên tục. Suy ra $\tau\le24r/q^2+h/2$.

Ban đầu $w_i=1$. Chọn dịch s tối thiểu hóa $\sum_i w_i 1_B(i+s)$ theo modulo N. Trung bình theo s không quá $\sum_i w_i/(4r)$. Nhân đôi trọng số tại các i vừa xấu. Sau k bước, nếu $c_i$ là số lần i xấu thì
$$2^{\max c_i}\le\sum_i w_i\le N(1+1/(4r))^k.$$
Vì $\log_2(1+1/(4r))\le 1/(4r\ln2)$, với $k>4r\log_2 N$ có $r\max c_i<k$. Dừng ngay khi bất đẳng thức này đúng. Làm tròn từng góc tới lưới, chọn chung một dịch tốt và quay ngược khi giải mã. Sai số góc mỗi hàng không quá $\tau+h/2\le(24r+\pi/2)/q^2$. Do đó mất mát trung bình bình phương vẫn $O_r(q^{-4})$. Danh sách được phép lặp. Xóa bản trùng sau khi dựng vẫn bảo toàn tồn tại pha tốt.

## Bằng chứng

15/15 cặp đạt tiêu chí mạnh hơn đã chốt $(16r+2)/q^2$. Độ dài 3–25. Tại q=128, r=8 có 25 pha, dùng 5 bit chung, cận góc 8,670 chia cho $128^2$ radian (làm tròn). Đây là cận trên, chưa phải số bit cần thiết. Hằng số 16 chỉ được kiểm thực nghiệm, định lý dùng 24.

## Thực thi

Sắp các tia rồi tìm hai láng giềng mỗi điểm. Dùng tương quan vòng FFT để đề xuất s, kiểm trực tiếp bất đẳng thức trọng số trước cập nhật. Chi phí số học $O(N\log N)$ mỗi bước. Thuật toán toán học có thể duyệt chính xác mọi dịch và so sánh số nguyên. Mã thực nghiệm dùng float64, kiểm lại toàn bộ lưới bằng tra cứu riêng khi kết thúc. Chứng chỉ số chưa dùng số học khoảng cho điểm sát ngưỡng.

## Điều kiện quyết định

PASS dựng danh sách trên lưới. Không suy ra tốc độ hay PPL trên mô hình. Nếu kiểm trọng số trượt, tính lại dịch bằng tổng nguyên trước khi đánh giá.

## Bàn giao

> Trong QuantizeMath nhánh research/minimax-rotation-feedback, đọc full-box và phase-list. Kiểm cận hệ số 24, tìm cận dưới độ dài danh sách khi q tăng, tách riêng chi phí chỉ mục chung và chi phí lưu tia.
