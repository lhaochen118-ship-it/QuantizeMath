# V4 · Phép quay có đáng phần bộ nhớ tăng thêm?

17/12/2026 · [Protocol V4](BUDGET_FREEZE.md) · [Thăm dò V4.1](BUDGET_SIGN_FREEZE.md) · [Bảng số tái tạo](../experiments/results/budget/summary.txt)

**Kết luận.** Phép quay sau lượng tử hóa tiếp tục giảm MSE trên Pythia-31M khi giữ nguyên số scale. Tuy nhiên, nếu được lựa chọn giữa lưu phép quay FP16 và tăng số scale từ 1 lên 5 ở cùng dung lượng, hãy chọn 5 scale. Có thể giảm thêm khoảng 1% MSE ở cùng định dạng lưu bằng cách dùng bit dấu của scale FP16 không âm. Kết quả sau là thăm dò. Chưa có bằng chứng về tốc độ hoặc độ ổn định trên mô hình lớn.

## Phạm vi kiểm tra

Chuyển từ Pythia-14M sang [Pythia-31M](https://huggingface.co/EleutherAI/pythia-31m), vẫn cùng họ GPT-NeoX. Calibration 512 token từ Pride and Prejudice tại ba offset. Hai đoạn đánh giá chưa dùng ở V3 từ Alice’s Adventures in Wonderland và Frankenstein. Mỗi tập 8 chuỗi 128 token tại offset 8192. Cùng một checkpoint, các đoạn văn không đại diện cho mọi miền dữ liệu.

Mỗi sách có 6 lớp × 3 offset × 2 mức bit = 36 cặp. Chỉ đo 6 ma trận MLP up 1024 × 256. MSE tính trên activation của mô hình gốc trước GELU, chuẩn hóa theo năng lượng đầu ra tuyến tính. Khi đo perplexity (PPL), thay sáu ma trận cùng lúc, calibration offset 8192 duy nhất. Lấy exp của trung bình NLL cho 1016 target mỗi sách. Forward NumPy FP64, kiểm nhân quả theo prefix. Không phải PPL cả corpus hay kiểm tất cả layer tuyến tính. Các cặp chia sẻ model và mẫu test, không coi là quan sát độc lập.

Mã đối xứng 3 và 4 bit, rel=1, chiều giảm, dùng lại quy tắc V3. Với nhiều nhóm, chia các cột liên tiếp bằng array_split, GPTQ khởi tạo theo absmax từng nhóm với feedback xuyên nhóm. Refit scale tuần tự theo residual đầy đủ. Khi thay scale của một nhóm thêm t, sai số một hàng chuyển từ e sang e+t z với z là mã nhóm đệm 0 bên ngoài. Tối thiểu hóa bình phương theo metric A cho t = −eAzᵀ/(zAzᵀ), chặn để scale mới không âm. Mẫu số 0 thì giữ nguyên. Mỗi lần cập nhật chỉ đổi residual của nhóm đó. Bốn sweep integer + refit, kiểm objective không tăng. Các phép quay dùng sáu bước tối ưu V3.

## Kiểm theo byte

Mỗi payload gồm 4 byte phiên bản, bit, số nhóm và loại phép quay, sau đó là mã bit-packed, scale FP16 và dữ liệu phép quay nếu có. Từng file được giải mã để chấm. SHA-256 và số byte ghi trong JSON. Bảng dưới là tổng cho 6 ma trận, không bao gồm các phần khác giữ nguyên. Chỉ so lưu trữ tĩnh, không phải peak RAM/VRAM, kích thước sau giải nén, latency hay chi phí kernel.

| Phương án cùng kích thước | 3 bit | 4 bit |
|---|---:|---:|
| g1, một scale mỗi hàng | 602136 | 798744 |
| g2 hoặc compact1 | 614424 | 811032 |
| g5, dense1, compact4 hoặc sign | 651288 | 847896 |

Một scale bổ sung mỗi hàng tốn 2048 byte/ma trận. Dense1 lưu 16 khối 16 × 16 FP16 tốn 8192 byte. Compact lưu Cayley mỗi khối bằng 120 số INT8 và 4 scale FP16, tổng 2048 byte cho 16 khối. Số sau tên là số scale mỗi hàng trước phép quay.

| So sánh A với B | Alice · thắng và trung vị giảm MSE | Frankenstein · thắng và trung vị giảm MSE | PPL thắng |
|---|---:|---:|---:|
| dense1 / g1, khác byte | 36/36 · +1,43% | 36/36 · +1,61% | 3/4 |
| dense1 / g5 | 0/36 · −44,25% | 0/36 · −43,92% | 1/4 |
| compact1 / g2 | 0/36 · −13,92% | 0/36 · −13,66% | 1/4 |
| compact4 / g5 | 0/36 · −4,92% | 0/36 · −5,14% | 2/4 |
| sign / g5, thăm dò | 36/36 · +0,93% | 36/36 · +1,04% | 3/4 |

Trung vị của 100(1−MSE_A/MSE_B). MSE và PPL có thể cho thứ tự khác nhau. Compact4 giảm bất lợi của dense1 nhưng chưa đạt ngưỡng. Xếp PARTIAL cho hướng quay cùng ngân sách. Giữ riêng V4.1, không dùng để đổi quyết định V4.

## V4.1 · Tận dụng bit dấu

Sau khi thấy kết quả MSE Alice, giữ đúng 5 scale và integer của g5 đã lưu. Tính R theo từng khối trên trọng số đã giải mã. Đặt H=(I+R)⁻¹(I−R) khi I+R khả nghịch. Với R trực giao, H phản đối xứng vì nhân H+Hᵀ bên trái bởi I+Rᵀ và bên phải bởi I+R cho 2(I−RᵀR)=0. Với H phản đối xứng, I+H luôn khả nghịch và ánh xạ ngược là trực giao. Mã hiện tại dành cho nghiệm gần I, không đảm bảo xử lý rotation có eigenvalue −1.

Mỗi khối lấy tam giác trên không kể diagonal, chia 4 nhóm 30 phần tử. Với vector h và mã ternary, khi cố định scale dương và số vị trí khác 0 là k, tích vô hướng lớn nhất khi chọn k trị tuyệt đối lớn nhất và cùng dấu. Scale tối ưu liên tục là tổng k trị tuyệt đối ấy chia k. Duyệt k từ 1 đến 30, cực đại hóa bình phương tổng chia k rồi mới làm tròn scale sang FP16. Đây là nghiệm cho bước liên tục trước làm tròn. Không nhận tính tối ưu sau làm tròn hoặc cho PPL.

Cần 16 × (120 × 2 + 4 × 16) = 4864 bit, vừa 5120 bit dấu của 1024 × 5 scale FP16 không âm. Còn 256 bit dấu không dùng. Đổi mode trong header, ghi metadata vào bit dấu. Khi đọc phải che bit dấu trước khi dùng các scale. Kiểm phục hồi byte-for-byte cả header gốc và payload g5 trong 36/36 ca. Dùng bộ giải mã riêng, không dùng như tensor scale FP16 thông thường. Không tuyên bố ưu thế trước mọi cách khai thác các bit trống này.

| Văn bản | Bit | g5 PPL | sign PPL | Số chuỗi sign thắng |
|---|---:|---:|---:|---:|
| Alice | 3 | 62,2878 | 62,2256 | 4/8 |
| Alice | 4 | 53,7876 | 53,7440 | 6/8 |
| Frankenstein | 3 | 84,2372 | 84,2612 | 5/8 |
| Frankenstein | 4 | 71,5361 | 71,4804 | 6/8 |

PPL tham chiếu chưa lượng tử hóa lần lượt 51,475 và 67,945. Lợi ích PPL nhỏ và có một cặp âm. PASS ngưỡng thăm dò, NOT YET về tổng quát hóa sang họ kiến trúc khác. Tiếp theo cần tập chưa xem, thêm đối chứng dùng chính bit dấu cho residual hoặc hiệu chỉnh scale và đo kernel giải mã. Không chọn phương án từ PPL trên test.

## Tái lập

Từ root, dùng Python 3.12.16, numpy 2.3.5, scipy 1.17.0, tokenizers 0.21.4, pyarrow 19.0.1. Mặc định chỉ kiểm số có sẵn, không chạy lại benchmark.

```bash
PYTHONPATH=. python experiments/budget_audit.py
```

Chỉ khi cần tái lập độc lập trong bản sao riêng, tải config.json, model.safetensors và tokenizer.json từ https://huggingface.co/EleutherAI/pythia-31m/resolve/main/ và ba tệp Project Gutenberg từ https://www.gutenberg.org/cache/epub/1342/pg1342.txt, https://www.gutenberg.org/cache/epub/11/pg11.txt và https://www.gutenberg.org/cache/epub/84/pg84.txt. Đặt trong inputs với tên 1342.txt, 11.txt, 84.txt. Hash theo experiments/results/budget/inputs.sha256. Nếu Gutenberg cập nhật phải lấy phiên bản trùng hash. Không bỏ kiểm tra. Linux fork, CPU song song, không sampling.

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python experiments/budget.py inputs cache
python experiments/budget_sign.py inputs cache
python experiments/budget_audit.py cache
```

Bản audit không đối số đối chiếu kích thước tính từ layout và các giá trị MSE/NLL đã lưu. Có cache thì kiểm thêm SHA, giải mã 216 payload V4 và phục hồi g5 từ 36 payload V4.1. Git lưu số liệu từng cặp, NLL từng chuỗi và hash, không lưu checkpoint, văn bản hoặc bản sao trọng số. V4.1 dùng lại cache g5. Không dùng Kaggle hoặc GPU cho lượt nhỏ này.
