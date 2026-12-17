# Hướng 1 · Kết quả V5 và đặc tả thực thi

17/12/2026 · [Chứng minh B1–B6](BOUNDED_THEORY.md) · [Bảng kiểm toán](../experiments/results/bounded/summary.txt) · [Kế hoạch gốc](BOUNDED_FREEZE.md) · [V5.1](BOUNDED_GRID_FREEZE.md) · [V5.2](BOUNDED_TAIL_FREEZE.md)

**Quyết định.** Giữ B1–B3 làm luận điểm chính. Dùng B4 để giải thích giới hạn tiệm cận của damping ở full block. B5–B6 cho thấy cần kiểm trực tiếp lỗi hữu hạn. Chưa đủ bằng chứng dùng phép co hoặc yêu cầu chứng chỉ từng hàng làm thuật toán mặc định. Cách chọn mã theo lỗi calibration có kết quả tốt nhất về trung vị MSE so với V4.1 trên hai sách đã xem. Mọi số kết quả ở đây lấy từ [audit](../experiments/bounded_audit.py). Không có tuyên bố về tỷ lệ được nhận hội nghị.

## 1. Kiểm tra lý thuyết

| Phép kiểm | Kết quả | Phạm vi |
| --- | --- | --- |
| Cận, đỉnh hộp, GMD, đối thủ tệ nhất và rank 2 | 508/508 | Mọi partition có thứ tự tới d = 7, bốn K. Có đối chứng ngoài lớp |
| RTN cực trị, projection và bất đẳng thức log-det | 1016/1016 | d từ 2 đến 8, Gram thiếu hạng, bốn K |
| Prior và risk Bayes theo từng partition | 6/6 | d = 5, n = 2 và 13, 16000 mẫu, kiểm cả trace trực tiếp, moment và kỳ vọng lặp |
| Ridge theo trace | 5/6 gốc | h = 0, 1, 4 trên phổ phẳng và phổ trải từ 1 tới 8 |
| Ridge bổ sung | 1/1 | Giữ riêng cell h = 4, phổ trải, tăng n và đổi seed, kiểm bằng determinant và inverse |

Tại n = 65536, hệ số ridge h = 4 phổ trải đo được 11.99118 so với giới hạn 12.75748. Tại n = 1048576 đo được 12.57455. Đạt dung sai bổ sung, vẫn có sai lệch hữu hạn lớn so với sai số Monte Carlo. Không thay kết quả gốc. Đây là kiểm nhất quán của các bước chứng minh, không phải chứng minh bằng mô phỏng hay phản biện độc lập.

## 2. Phép co theo K · PARTIAL

Pythia-31M, sáu MLP up, calibration 512 token Pride and Prejudice tại offset 8192, hai sách test Alice và Frankenstein, mỗi sách 1024 token như [V4](BUDGET_RESULTS.md). V5 dùng block16, GMD, một lượt feedback theo thứ tự giảm, absmax mỗi hàng và mã đối xứng. So cùng plug-in trước và sau co, không so ngang số MSE tuyệt đối với baseline V4 đã refit. Cột bits = 0 trong [real.csv](../experiments/results/bounded/real.csv) là trace proxy, các cột before/after là tử số chưa chuẩn hóa. Cùng mẫu số triệt tiêu trong từng tỷ số.

- Proxy có chứng chỉ 24/24. Chuyển sang lỗi hữu hạn, 40/48 ma trận chênh có đối thủ trong lớp làm tăng loss. Các trường hợp không đổi được giữ trong mẫu.
- Endpoint K = 4, rel = 1 thắng 0/12 ở mỗi sách. Trung vị MSE tăng 2.295% và 2.862%. Chỉ nhận nếu calibration cải thiện thì cả 12 cặp đều giữ nguyên trên mỗi sách.
- Với cùng K, rel = 0.01 thắng 8/12 mỗi sách, trung vị giảm 1.313% và 0.749%. Chưa đạt ngưỡng trên cả hai sách. K = 16 và mọi kết quả kể cả hòa có trong bảng kiểm toán.
- Condition number thấp nhất của Gram test khoảng 64515. Ngay cả các tâm V5.1 có rel ít nhất 0.01 cũng có cond tối đa 1 + 256/0.01. Nhân thêm 1.02 vẫn thấp hơn mọi target. Bất đẳng thức này cũng đúng cho mọi tổ hợp nón vì lớp có cond bị chặn là nón lồi khi thêm gốc. Do đó **không có Gram test nào được bao phủ** bởi miền đã chứng minh. Không dùng sai số calibration để khẳng định coverage.

## 3. Sửa mã trực tiếp, cùng số byte · PARTIAL

V5.1 dùng lại payload sign V4.1 và MSE/NLL gốc đã lưu. Chỉ thay mã integer 3 hoặc 4 bit. Giữ nguyên header, rotation và năm scale FP16, kiểm chiều dài byte và giải mã lại. Mỗi dòng dưới so với sign, trên cùng sáu lớp và hai mức bit mỗi sách. Báo số thắng và trung vị của 100 × (1 − MSE mới / MSE gốc).

| Quy tắc | Alice | Frankenstein | PPL giảm | Có chứng chỉ toàn ma trận |
| --- | --- | --- | --- | --- |
| strong | 12/12 · 1.296% | 12/12 · 1.005% | 2/4 | 12/12 |
| nominal | 12/12 · 3.112% | 11/12 · 2.898% | 4/4 | 0/12 |
| endpoints | 12/12 · 1.412% | 12/12 · 1.374% | 2/4 | 12/12 |
| robust | 12/12 · 1.066% | 12/12 · 1.121% | 3/4 | 12/12 |

Robust đạt ngưỡng trước sign. Khi so với strong chỉ thắng 4/12 và 3/12, so với nominal chỉ thắng 3/12 và 2/12. Strong và endpoints cũng nhận được chứng chỉ toàn ma trận khi kiểm sau ghép. Điều kiện theo từng hàng có thể bỏ qua triệt tiêu. Không gán lợi ích của tìm kiếm mã cho chứng chỉ. PPL thay cả sáu lớp đồng thời trên các chuỗi test nhỏ của V4. MSE dùng activation teacher trước GELU. Không có đo tốc độ, không có mô hình lớn hay bộ test mới, các cặp phụ thuộc nhau. V5.1 được thiết kế sau khi xem V5 và tái sử dụng test V4.

## 4. Đặc tả để triển khai và phản biện

| Mã | Nơi triển khai | Điều kiện kiểm |
| --- | --- | --- |
| B1 | `rtn_excess` | Cực trị dựng bằng GMD khớp AM/GM. Đối thủ spike phụ thuộc n được phép trong sup |
| B2 | `project_gram`, `projected_action`, `excess_bounds` | Gram 0 trả I ở cấp action. Kiểm n < d, biến phân tại đối thủ khả thi và cận log-det. Hàm bounds trả cặp cận Gaussian, không trả minimax chính xác tại n > 0 |
| B3 | `iw_factors`, `bayes_ratio`, `sharp_constant` | Prior cơ sở và prior nhân oracle phải tách biệt. Không dùng Bayes chưa cắt làm cận lớp K. Sai lệch từng moment ≤ 5 SE hoặc sai số tuyệt đối ≤ 1e-10 |
| B4 | `ridge_constant` | Chỉ full block. Sai lệch ≤ 5 SE + 5% giới hạn. Giữ riêng mẫu bổ sung |
| B5 | `cap_action`, `realize` | Mọi determinant chéo trị tuyệt đối 1, khớp metric sau GMD, worst gap ≤ 1e-8 lần trace gốc |
| B6 | `row_gap`, `worst_gap`, `bounded_grid.py` | So rank 2 với eigensolver độc lập. Sau decode kiểm chứng chỉ robust cả hai đầu ≤ 1e-9 lần loss tâm gốc. Ghi cả kết quả không qua chứng chỉ của đối chứng |

Pseudocode V5.1, mọi quyết định chỉ dùng calibration.

```text
S = X.T @ X / n
A(t) = S + t * trace(S) / d * I
decode original sign bytes into Z, fixed scales s, rotation R
candidates = [Z]
for t in [0.1, 0.3, 1]:
    start again at Z, H = R @ A(t) @ R.T
    E = codes * s - W @ R.T
    repeat twice, j from d-1 down to 0:
        if s_j > 0, round and clip codes_j - (E @ H[:,j]) / (s_j * H[j,j])
        update residual immediately with the code change
    append codes
for each row:
    strong uses the last candidate
    nominal considers all candidates
    endpoints and robust compare each candidate with the original at both A(0.01) and A(1)
    require row_gap <= 0 for endpoints with K=1, robust with K=1.02
    among permitted rows minimize decoded loss at A(0.1), first index wins ties
repack integer field only, decode, verify, then evaluate
```

Không thay dấu thứ tự feedback, không áp dụng hiệu chỉnh T1 vào posterior mean, không giả định ridge Gram có luật Wishart. Dừng phát hành nếu lỗi shape, hash, bytes, determinant hoặc chứng chỉ. Với giả thuyết thực nghiệm dùng ngưỡng trong các tài liệu chốt. Chỉ đánh FAIL khoa học sau khi kiểm mã, đổi setup và có bằng chứng rất âm theo [RULES](RULES.md).

## 5. Tái lập và kiểm toán

Chạy tại root, Linux CPU, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, tokenizers 0.21.4, pyarrow 19.0.1, FP64, không dùng GPU. Seed 20261217 cho checks, 20261218 cho tail, V5 và V5.1 trên sách là tất định. [checks.json](../experiments/results/bounded/checks.json) và [tail.json](../experiments/results/bounded/tail.json) lưu thống kê mô phỏng và SE, không lưu từng draw. [grid.json](../experiments/results/bounded/grid.json) lưu số đo theo cặp, hash, bytes, gap và NLL theo chuỗi. Các file chốt được viết trước từng lượt chạy và đưa vào cùng commit với kết quả.

Kiểm dữ liệu có sẵn, không tải model.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
python experiments/tests/test_bounded.py
python experiments/bounded_audit.py | diff -u experiments/results/bounded/summary.txt -
```

Chỉ tái lập từ đầu trong bản sao riêng. Lấy input theo [hướng dẫn V4](BUDGET_RESULTS.md) và [manifest](../experiments/results/budget/inputs.sha256). Biến SIGN_DIR trỏ thẳng đến thư mục con có các file *.sign.bin do budget_sign.py sinh, kiểm hash theo [sign.json](../experiments/results/budget/sign.json). Nếu chưa có cache cần dựng payload theo V4 trước khi tái lập V5.1. Git không lưu checkpoint hoặc bản sao trọng số.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
python experiments/bounded_real.py inputs
python experiments/bounded_grid.py inputs "$SIGN_DIR"
python experiments/bounded_checks.py
python experiments/bounded_tail.py
python experiments/bounded_audit.py > experiments/results/bounded/summary.txt
```

**Việc tiếp theo.** Nhờ phản biện độc lập kiểm B3, nhất là phép cắt prior và thứ tự giới hạn. Đối chiếu DRQ ở cấp định lý. Nếu thử nghiệm tiếp, so ràng buộc toàn ma trận với nominal, strong và endpoints trên checkpoint khác, đo coverage thật trước. Không tuyên bố cải thiện do robustness khi chỉ vượt payload chưa tìm kiếm mã.
