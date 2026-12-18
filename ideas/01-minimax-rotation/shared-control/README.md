# V9.2 · Đối chứng phép quay dùng chung

[Chốt](FREEZE.md) · [Mở rộng đã chốt riêng](HOLDOUT.md) · [Bộ giải](../../../experiments/schur_shared.py) · [Kiểm mở rộng](../../../experiments/schur_holdout.py) · [Dữ liệu](../../../experiments/results/angular/schur)

## Trực giác

R có thể thắng GPTQ chỉ vì có Hadamard hoặc thử nhiều clipping. Đối chứng J nhìn đúng cùng bốn cơ sở và cùng hai mức clipping, dùng cùng metric, số lần lượng tử hóa, truyền sai số và định dạng. Chỉ thay ràng buộc chọn cơ sở. Mỗi projection và mỗi nhóm 32 cột tự chọn một cơ sở chung cho tất cả hàng, từng hàng vẫn tự chọn clipping riêng.

## Công thức

Với v là trạng thái trước nhóm hiện tại và $c_{ri}(v)$ là chi phí Schur của hàng r với cơ sở i sau khi tối ưu clipping,
$$
\underbrace{\min_i\sum_r c_{ri}(v)}_{\text{J}}
\ge \underbrace{\sum_r\min_i c_{ri}(v)}_{\text{R}}.
$$
Đẳng thức đúng khi có ít nhất một chỉ mục tối ưu đồng thời cho tất cả các hàng. Chứng minh bằng cách trừ từng cực tiểu. Mọi hạng còn lại không âm. Sau khi truyền sai số, hai trạng thái thường khác nhau, nên không áp dụng bất đẳng thức cho tổng hai quỹ đạo. JSON lưu cả giá trị nới lỏng ngay tại trạng thái J để kiểm.

Với $H=\lambda I+Z^\top Z$, $M=(\lambda I+Z_F Z_F^\top)^{-1}$ cho các cột tương lai F, dùng Woodbury cho $S=\lambda(I+Z_B^\top M Z_B)$ và $L=-Z_B^\top M Z_F$. Cập nhật M từ phải sang trái, lượng tử từ trái sang phải. Kiểm với phép khử trực tiếp. Hai encoder tương đương đại số ở phần tính Schur, sai khác số học có thể ảnh hưởng các trường hợp sát ngưỡng làm tròn.

## Bằng chứng

PPL thấp hơn là tốt hơn. Hai sách đầu là endpoint ban đầu. WikiText là kiểm ngoài miền. Hai sách cuối được khóa sau khi mở ba tập đầu, không điều chỉnh thuật toán, kiểm bằng SHA. Mỗi hàng trong bảng được ghép từ các chuỗi cùng tokenizer.

| Tập | Smol R | Smol J | Qwen R | Qwen J |
|---|---:|---:|---:|---:|
| Alice | 17,9686 | 18,3954 | 24,7243 | 24,6871 |
| Frankenstein | 36,7748 | 37,7758 | 40,9130 | 41,5433 |
| WikiText-2 | 43,3155 | 47,0851 | 19,9453 | 20,7007 |
| Moby Dick | 30,5535 | 33,6411 | 38,2275 | 39,3092 |
| The Time Machine | 31,8456 | 33,1385 | 33,1029 | 33,3849 |

- Sách gốc 3/4, trung vị giảm 1,9184%, dưới mục tiêu 2%. Thua ở Alice trên Qwen khoảng 0,15%. Không gọi đây là PASS toàn phần.
- WikiText 2/2, trung vị giảm 5,8276%. R cũng thắng C ở cả hai checkpoint.
- Hai sách mới 4/4, trung vị giảm 3,3267%, thắng 26/32 chuỗi. Cộng mô tả ba đợt là 9/10, không phải mười thí nghiệm độc lập hay 90% khả năng được nhận.

**Chi phí.** SB09 ghi cùng số byte ở hai bên. Tuy nhiên dùng chung cho phép bỏ ID lặp. Nếu đóng chặt lý tưởng với ba bit zero, hai bit ID mỗi nhóm theo hàng cho R hoặc hai bit mỗi nhóm cột của projection cho J, giữ nguyên header thì Smol tốn 48.524.040 byte với R và 47.695.770 byte với J. Qwen tốn 163.539.360 và 160.745.760 byte tương ứng. Giá trị J là dự toán, không phải gói đã đo. [V9.3](../compact-coset/README.md) đối chứng theo bit hữu ích.

## Thực thi

Dựng teacher một lần. Giữ đúng ranh giới q/k/v và gate/up khi chấm điểm. Mỗi nhóm giải bốn lần lựa chọn clip, cộng loss theo từng projection, giữ ID có tổng nhỏ nhất, rồi cập nhật phần chưa lượng tử. Chấm sau giải mã buffer. Giữ cửa sổ và checksum trong metadata. Không quét lại cách chọn sau khi xem kết quả. Kiểm mã bằng [đối chiếu trực tiếp](../../../experiments/compact_checks.py).

## Điều kiện quyết định

PARTIAL cho mục tiêu sách ban đầu. PASS cho WikiText và kiểm hai sách sau. Chưa đo chi phí kernel dùng ID theo hàng. Không ngoại suy kết quả cho đối chứng học bằng gradient, basis ngoài ngân hàng hoặc phân phối văn bản bất kỳ.

## Bàn giao

> Đọc lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback tại ideas/01-minimax-rotation/shared-control. Kiểm sự đánh đổi giữa bit ID, mức chia sẻ, tốc độ decoder và PPL trên model mới. Không thay endpoint ban đầu bằng holdout.
