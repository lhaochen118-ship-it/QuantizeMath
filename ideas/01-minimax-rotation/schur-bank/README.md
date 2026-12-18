# V9 · Chọn phép quay theo hàng và nhóm bằng sai số Schur

[Chốt](FREEZE.md) · [Mã](../../../qcalib/schur_bank.py) · [Kernel encoder](../../../qcalib/schur_bank.cpp) · [Dữ liệu](../../../experiments/results/angular/schur) · [Kiểm toán](../../../experiments/schur_audit.py) · [V9.1](../row-regret/README.md) · [V9.2](../shared-control/README.md) · [V9.3](../compact-coset/README.md)

## Trực giác

Hai hàng của cùng ma trận nhìn chung có cực trị ở các cột khác nhau. Đổi cơ sở làm thay đổi cả scale và vị trí tương đối trong ô làm tròn. Ở V8 ta chọn một cơ sở chung, lưới 4 chiều và chấm MSE từng lớp. Ở V9, chọn riêng cơ sở tại **mỗi hàng × nhóm 32 cột** từ một danh sách công khai. Để có thể đổi cơ sở theo hàng mà vẫn hồi tiếp xuyên mọi nhóm, luôn truyền sai số trở lại tọa độ ban đầu.

Giả sử vừa chốt một nhóm, phần chưa chốt còn được dịch chuyển. Khi đó sai số đang thấy trên nhóm chưa phải toàn bộ thiệt hại không thể sửa. Chỉ phần trực giao với không gian các cột tương lai chắc chắn còn lại sau hiệu chỉnh tuyến tính tối ưu. Đây là lý do dùng Schur thay Gram đường chéo.

## Công thức

Đặt $H=Z^\top Z+0.1I$ dùng cùng cách chuẩn hóa Tyler2 ở V6.1. Tại một bước của phép khử, B là nhóm 32 cột hiện tại, F là các cột sau. Xét ma trận con chính trên B và F. Dùng vector hàng. Đặt
$$
S=H_{BB}-H_{BF}H_{FF}^{-1}H_{FB},\qquad L=-H_{BF}H_{FF}^{-1}.
$$
Với sai số e trên B và f trên F, hoàn thành bình phương cho
$$
(e,f)H_{B\cup F,B\cup F}(e,f)^\top=eSe^\top+(f-eL)H_{FF}(f-eL)^\top .
$$
Theo đó tổng lỗi toàn hàng giải mã bằng tổng các $eSe^\top$ trên **các trạng thái liên tiếp đã hiệu chỉnh**. Thật vậy, sau bước B tăng mục tiêu của F thêm eL, nên sai số còn lại là $f-eL$. Lặp tới nhóm cuối. Identity đúng với mọi cách chọn mã, kể cả chọn theo hàng và clipping, không cần giả thiết sai số trắng.

Tại B gọi v là mục tiêu đã bù, R là cơ sở ứng viên, $\hat y$ là vector lượng tử trong cơ sở này. $e=\hat yR-v$. Dùng scalar GPTQ trên $RSR^\top$ để đề xuất mã. Chấm tổng bình phương innovation nhân pivot tương ứng, tương đương $eSe^\top$. Lưu ý greedy chỉ tối ưu chi phí đã chốt tại trạng thái đó. Hai lựa chọn dẫn đến hai mục tiêu khác nhau cho nhóm tiếp theo. Bất đẳng thức cho chi phí bước hiện tại không suy ra tính trội toàn hàng hay PPL.

**Ngân hàng.** C giữ I và thay tám mức clipping. S dùng I và ba mặt nạ dấu. R dùng I và ba Hadamard chuẩn hóa nhân các mặt nạ ấy. Mỗi cơ sở của S hoặc R thử 0,9 và 1 lần range. Dùng W3, scale FP16, zero 3 bit. Định dạng dùng chung SB09 có một byte lưu zero và ID. Định dạng gọn cho R ở V9.3 chỉ cần 2 bit ID. Không có metadata phụ thuộc token.

**Phạm vi tính mới.** Schur, GPTQ, BlockLDLQ, mã vector và tiền xử lý Hadamard đều có tiền lệ. Đối chiếu [GPTQ](https://arxiv.org/abs/2210.17323), [QuIP#](https://arxiv.org/abs/2402.04396), [GPTVQ](https://arxiv.org/abs/2402.15319), [QTIP](https://arxiv.org/abs/2406.11235), [HARP](https://arxiv.org/abs/2605.29843). Chưa xác lập quyền ưu tiên cho việc chọn cơ sở trên từng hàng bằng chi phí thực sau lượng tử. Điểm cần phản biện là cách phân bổ bit chỉ mục cùng giới hạn hình học [V10](../sharing-limit/README.md). Không coi các phép biến đổi cục bộ là phép quay duy nhất của mạng.

## Bằng chứng

W3 G32 trên toàn bộ 210 projection SmolLM2-135M và 168 projection Qwen2.5-0.5B, cùng cửa sổ V6.1. Mỗi cặp tính PPL bằng exp trung bình NLL của tám chuỗi cùng độ dài. Dùng lại điểm V6.1. R thắng C 4/4, trung vị giảm 11,1751%, 31/32 chuỗi. R thắng S 4/4, trung vị 11,1716%. So Tyler2 cũ thắng 4/4, trung vị 16,5695%. So raw100 (ridge 1) thắng 4/4, trung vị 21,8539%. So S/C giúp tách tác dụng của search chứ không loại mọi khác biệt về tính toán. Hai checkpoint và các cửa sổ ngắn chưa đủ để kết luận cho mô hình nhiều tỷ tham số.

[Kiểm thử](../../../experiments/schur_checks.py) so trực tiếp 24 trường hợp W3/W4 với một GPTQ toàn chiều cố định cơ sở. Bản prototype đầu đã đặt đường chéo sai phía trong chuẩn hóa Cholesky ngược và trượt so loss toàn hàng. Đã sửa thành $C=\operatorname{diag}(L)L^{-1}$ với $H=LL^\top$, L tam giác trên, trước mọi phép đo. Mỗi buffer hiện được giải mã và kiểm sai số toàn hàng khớp tổng chi phí dự đoán. Epsilon số học không phải bảo đảm sai số khoa học.

## Thực thi

1. Dùng một bộ activation của teacher cho các projection có chung đầu vào. Chỉ dùng calibration chọn mã.
2. Tính S, L và các hồi tiếp cho từng cơ sở. Lặp từng nhóm theo chiều tăng, xử lý các hàng song song.
3. Tại mỗi hàng tạo tám vector mã, chọn chi phí nhỏ nhất, giữ ứng viên đầu khi hòa. Cộng eL vào mục tiêu tương lai.
4. Đóng gói, giải mã và kiểm bằng $H$ toàn chiều. Tính PPL bằng forward với ma trận đã giải mã. [Tệp thực nghiệm](../../../experiments/schur_real.py) lưu hash nhóm và loss từng chuỗi.

## Điều kiện quyết định

PASS endpoint V9 như đã chốt. Tiêu chí này chỉ có giá trị cho so sánh đã định. Việc dùng ID trên từng hàng có thể tốn thời gian giải mã, băng thông và làm khó fusion. Chưa đo thông lượng hoặc kernel nén khi suy luận. Đọc kết quả cùng J và D trước khi suy lợi thế của ID theo hàng.

## Bàn giao

> Đọc lhaochen118-ship-it/QuantizeMath nhánh research/minimax-rotation-feedback tại ideas/01-minimax-rotation/schur-bank cùng shared-control, compact-coset và sharing-limit. Giữ nguyên các endpoint. Ưu tiên thử quy mô lớn hơn với baseline cùng bit hữu ích và đo runtime khi giải mã trực tiếp. Không cập nhật paper hay hướng dẫn tái lập giữa các vòng.
