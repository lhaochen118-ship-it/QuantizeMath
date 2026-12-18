# Số liệu CASS-Q đối chiếu từ Git

Nguồn cố định [`67ee02b`](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/67ee02b25884668a0eb2f361cabcbea710b64a88/research/cassq/runs/). Mỗi đường dẫn trong bảng tính từ thư mục này. Sinh lại bằng `python ideas/07-cass-q/verify_snapshot.py --print` từ gốc Git.

Tổng cộng **0 vi phạm / 593,540,432 phép kiểm** trong 37 tệp JSONL, gồm cả kết quả cũ đã được thay thế. Với T3, đếm số head từ trường `t3_disc.n`.

## Prefill

Trung vị tỷ số cận trên sai số quan sát khác 0. Tỷ lệ đạt yêu cầu cận trạng thái tương đối ≤ 1% tại mọi biên có chuẩn tham chiếu khác 0, tính theo bộ cửa sổ × lớp × head.

| Tệp | Cửa sổ | Lượng tử | Trạng thái | Readout | Đạt |
|---|---:|---|---:|---:|---:|
| `wave2/cert_130m_2048_main_v3.jsonl` | 4 | int8_rn | 3.48 | 45.92 | 0.00% |
| `wave2/cert_130m_2048_main_v3.jsonl` | 4 | int8_sr | 9.05 | 111.32 | 0.00% |
| `wave2/cert_130m_2048_main_v3.jsonl` | 4 | bf16 | 4.74 | 59.74 | 78.69% |
| `kaggle/setups/cert_130m_2048_main_outbound.jsonl` | 4 | int8_rn | 1.75 | 25.79 | 0.00% |
| `kaggle/setups/cert_130m_2048_main_outbound.jsonl` | 4 | int8_rn_g32 | 1.78 | 26.39 | 0.13% |
| `kaggle/setups/cert_130m_2048_main_outbound.jsonl` | 4 | bf16 | 2.42 | 34.78 | 85.42% |
| `kaggle/setups/cert_130m_2048_main_outreal.jsonl` | 4 | int8_rn | 1.00 | 14.88 | 4.60% |
| `kaggle/setups/cert_130m_2048_main_outreal.jsonl` | 4 | int8_sr | 9.14 | 112.67 | 0.00% |
| `kaggle/setups/cert_130m_2048_main_outreal.jsonl` | 4 | bf16 | 1.00 | 14.78 | 99.87% |
| `kaggle/setups/cert_130m_2048_main_outreal.jsonl` | 4 | int8_rn_g32 | 1.00 | 15.04 | 59.07% |
| `kaggle/setups/cert_130m_2048_main_outreal.jsonl` | 4 | int8_rn_col | 1.00 | 13.40 | 8.33% |
| `wave3/cert_370m_2048_main.jsonl` | 2 | int8_rn | 3.48 | 44.40 | 0.00% |
| `wave3/cert_370m_2048_main.jsonl` | 2 | int8_sr | 8.82 | 108.20 | 0.00% |
| `wave3/cert_370m_2048_main.jsonl` | 2 | bf16 | 4.72 | 58.73 | 84.60% |
| `kaggle/big/cert_780m_2048_main.jsonl` | 2 | int8_rn | 3.48 | 44.23 | 0.00% |
| `kaggle/big/cert_780m_2048_main.jsonl` | 2 | int8_rn_g32 | 3.52 | 44.93 | 0.00% |
| `kaggle/big/cert_780m_2048_main.jsonl` | 2 | int8_sr | 8.77 | 107.44 | 0.00% |
| `kaggle/big/cert_780m_2048_main.jsonl` | 2 | bf16 | 4.72 | 57.48 | 84.42% |
| `kaggle/big/cert_780m_2048_outreal.jsonl` | 2 | int8_rn | 1.00 | 13.77 | 5.30% |
| `kaggle/big/cert_780m_2048_outreal.jsonl` | 2 | int8_rn_g32 | 1.00 | 13.92 | 51.97% |
| `kaggle/big/cert_780m_2048_outreal.jsonl` | 2 | bf16 | 1.00 | 13.66 | 99.93% |
| `kaggle/big/cert_1.3b_2048_main.jsonl` | 2 | int8_rn | 3.48 | 42.89 | 0.00% |
| `kaggle/big/cert_1.3b_2048_main.jsonl` | 2 | int8_rn_g32 | 3.52 | 43.42 | 0.00% |
| `kaggle/big/cert_1.3b_2048_main.jsonl` | 2 | int8_sr | 8.56 | 103.91 | 0.00% |
| `kaggle/big/cert_1.3b_2048_main.jsonl` | 2 | bf16 | 4.71 | 52.94 | 86.30% |
| `kaggle/big/cert_1.3b_2048_outreal.jsonl` | 2 | int8_rn | 1.00 | 13.18 | 6.49% |
| `kaggle/big/cert_1.3b_2048_outreal.jsonl` | 2 | int8_rn_g32 | 1.00 | 13.24 | 66.49% |
| `kaggle/big/cert_1.3b_2048_outreal.jsonl` | 2 | bf16 | 1.00 | 12.44 | 99.89% |
| `kaggle/long/cert_130m_32768_32k_l4.jsonl` | 1 | int8_rn | 3.48 | 45.48 | 0.00% |
| `kaggle/long/cert_130m_32768_32k_l4.jsonl` | 1 | int8_rn_g32 | 3.54 | 44.76 | 0.00% |
| `kaggle/long/cert_130m_32768_32k_l4.jsonl` | 1 | int8_sr | 8.99 | 110.30 | 0.00% |
| `kaggle/long/cert_130m_32768_32k_l4.jsonl` | 1 | bf16 | 4.66 | 54.85 | 84.38% |
| `kaggle/long/cert_130m_32768_32k_l4_outreal.jsonl` | 1 | int8_rn | 1.00 | 13.62 | 0.00% |
| `kaggle/long/cert_130m_32768_32k_l4_outreal.jsonl` | 1 | int8_rn_g32 | 1.00 | 13.24 | 41.67% |
| `kaggle/long/cert_130m_32768_32k_l4_outreal.jsonl` | 1 | bf16 | 1.00 | 13.32 | 94.79% |

## Decode INT8 RN

Trung vị của các trung vị từng cặp cửa sổ × lớp. T3 so trạng thái cuối.

| Tệp | Số cặp | Trạng thái | T3 |
|---|---:|---:|---:|
| `kaggle/long/decode_130m_8192_8k.jsonl` | 24 | 6.13 | 9.38 |
| `kaggle/long/decode_130m_8192_8k_real.jsonl` | 24 | 2.70 | 4.86 |
| `kaggle/setups/decode_130m_2048_real.jsonl` | 48 | 3.01 | 4.92 |
| `wave2/decode_130m_2048.jsonl` | 48 | 5.95 | 8.13 |

## Phân bổ bit cho trạng thái cuối

Nguồn `wave2/alloc_130m_2048.jsonl`. Trung vị mức tiết kiệm so với số bit nguyên đồng đều trong từng head trên các ca khả thi.

| Mục tiêu | Khả thi | Tiết kiệm |
|---|---:|---:|
| 1.0% | 48/48 | 50.05% |
| 0.1% | 25/48 | 59.12% |

## Perplexity

Thay đổi tương đối so với exact_fp64 ở cùng mô hình và cửa sổ.

| Tệp gốc và tệp R2 | Cửa sổ | INT4 RN | INT4 RN r1 g32 |
|---|---:|---:|---:|
| `wave2/ppl_130m_2048.jsonl` + `kaggle/col_diag/ppl_130m_2048_r1.jsonl` | 16 | +3.23% | +0.58% |
| `kaggle/ppl/ppl_370m_2048.jsonl` + `kaggle/r1ppl/ppl_370m_2048_r1.jsonl` | 8 | +2.57% | +0.26% |
| `kaggle/r1ppl/ppl_780m_2048_r1.jsonl` | 4 | +1.92% | +0.29% |

## Chi phí trên T4

Nguồn `kaggle/gpu_cache_bench.jsonl`. Mỗi bước ở kích thước lớp 1.3B, PyTorch chưa hợp nhất kernel.

| Batch | INT8 / FP32 | Chi phí bổ sung của cận so với INT8 |
|---|---:|---:|
| 1 | 3.13× | +55.34% |
| 8 | 2.69× | +39.84% |
| 32 | 2.68× | +39.21% |
