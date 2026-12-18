# V15 · Tốc độ sinh với CUDA Graph

[Chốt](FREEZE.md) · [Kiểm toán](../../../experiments/audit15.py)

## Trực giác

Ở chế độ eager, đường nén phải điều phối thêm phép quay và kernel, đặc biệt bất lợi với batch 1. Ghi một bước sinh thành CUDA Graph để so ba đường tính trong cùng điều kiện. Dùng tensor vị trí trên GPU để không ghi cứng bước thời gian.

## Công thức

KV có chiều dài 40, mỗi lần ghi key và value tại vị trí p. Mask chỉ cho phép chú ý đến các vị trí ≤p. Argmax của logits được lưu làm token đầu vào sau đó tăng p ngay trên GPU. Tốc độ là 32 chia thời gian tường giữa hai lần đồng bộ. Chỉ tính từ sau 8 token prompt. Không tính nạp mô hình, nén, capture hay prefill.

## Bằng chứng

[T4, Qwen2.5-0.5B](../../../experiments/results/angular/schur/decode15.json), batch 1, cùng đường sinh greedy, cùng trọng số R14 giải mã. Trung vị trên 15 lượt mỗi đường tính.

| Đường tính | Token/s |
|---|---:|
| Packed R14 |114,46|
| Dense FP16 |105,22|
| Dense FP32 |86,78|

Tỷ số packed/half là 1,088. Thắng 3/3 trung vị theo prompt. Cả 15 chuỗi packed trùng chính xác với [eager](../transfer-rtn/README.md) tương ứng. Hai đường dense cũng khớp kết quả eager của chính mình. Không dùng chênh lệch eager và graph ở hai phiên như ước lượng riêng cho tác động của capture vì có cả thay đổi KV.

## Thực thi

[Mã GPU](../../../experiments/kaggle/qm15_decode.py) tái dựng đúng encoder RTN từ checkpoint công khai. Dùng cùng prompt và ID token như V15.4, không chấm lại PPL. Cả ba đường cùng capture một bước, năm lượt mỗi prompt, xoay thứ tự. Packed dùng Triton hai warp khi d≤1024, bốn warp khi lớn hơn. FP16 chỉ áp dụng cho projection, chuyển activation FP32 sang FP16 và đầu ra về FP32. Head, phần dư và KV dùng FP32. Mốc FP16 chưa phải engine serving tối ưu.

## Điều kiện quyết định

PASS ngưỡng 80% và tính tương đương chuỗi. Lợi thế chỉ được xác nhận với mã này, cache ngắn và T4. Chưa đo GPU cho toàn bộ 1.5B. Không suy rộng sang vLLM, engine INT4 hay batch lớn.

## Bàn giao

> QuantizeMath, nhánh research/minimax-rotation-feedback. Đối chiếu với một backend W3 hoặc W4 tối ưu và thử nhiều độ dài KV trên cùng GPU. Khi báo tốc độ phải tách prefill và nêu rõ layout, dtype và độ dài.
