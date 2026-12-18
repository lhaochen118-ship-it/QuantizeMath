# Sổ tay nghiên cứu QuantizeMath

Nhánh [research/minimax-rotation-feedback](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/research/minimax-rotation-feedback) · cập nhật 18/12/2026. Mở đúng thư mục rồi sao chép đoạn **Bàn giao** ở cuối vào cuộc trò chuyện mới. Mỗi hồ sơ có trực giác, ký hiệu, giả thiết, chứng cứ trái chiều, cách triển khai và tiêu chí quyết định. Các liên kết dẫn về mã và số liệu gốc để tránh hai bản cùng một kết quả. V3 và V3.2 được tách riêng.

## Chọn bài và câu hỏi

| Hồ sơ | Vị trí | Câu hỏi quyết định |
|---|---|---|
| [01 · Minimax Rotation](01-minimax-rotation/README.md) | Bài 1, ưu tiên đầu | Sau tối ưu hồi tiếp, cần bao nhiêu bit để mô tả phép quay học từ n mẫu? |
| [02 · GPTQ Calibration](02-gptq-calibration/README.md) | Bài 1, đi cùng 01 | Khi nào bỏ độ lớn của activation có ích hơn tăng damping? |
| [03 · V4.1 Sign-bit Cayley](03-sign-bit-cayley/README.md) | Bài 2, ưu tiên đầu | Một bit định hướng có đủ để cải thiện trọng số sau giải mã? |
| [04 · V4 Equal-Memory](04-equal-memory/README.md) | Bài 2, thực nghiệm | Nếu cấp cùng tổng số byte cho baseline thì lợi thế còn bao nhiêu? |
| [05 · V3](05-v3/README.md) | Bài 2, thuật toán | Phần nào của thay đổi cơ sở làm giảm lỗi hữu hạn? |
| [06 · V3.2](06-v3-2/README.md) | Bài 2, ablation | Thành phần nào cần giữ khi thay điều kiện chọn phép quay? |
| [07 · CASS-Q](07-cass-q/README.md) | Bài 3 độc lập | Sai số bộ nhớ trạng thái Mamba2 cho phép dự báo sai số đầu ra đến đâu? |
| [08 · Rotation Limits](08-rotation-limits/README.md) | Bổ trợ bài 1 hoặc bài riêng | Có giới hạn nào vẫn đúng sau khi cho phép quay? |
| [09 · Stein-GPTQ](09-stein-gptq/README.md) | Hệ quả hoặc phụ lục | Chặn rủi ro thống kê chuyển được đến bước nào của GPTQ? |
| [10 · CV Damping](10-cv-damping/README.md) | Đối chứng và kết quả âm | Khi nào chọn damping trên validation kém một mức cố định? |

## Các ý tưởng phát triển từ bài 1

| Thư mục | Quyết định dẫn đến bước tiếp theo |
|---|---|
| [Ước lượng theo hướng](02-gptq-calibration/angular/README.md) | Tách ảnh hưởng của bán kính và của ridge, đo theo từng checkpoint |
| [Ngân sách chỉ mục](01-minimax-rotation/index-budget/README.md) | Chứng minh số mũ, kiểm chi phí địa chỉ ở ngân sách hữu hạn |
| [Chống tràn lưới](01-minimax-rotation/finite-guard/README.md) | Kiểm bước lượng tử thực sự cần thiết khi dùng dither |
| [V8 · Mã mặt phẳng](01-minimax-rotation/plane-code/README.md) | Thay lưới cầu bằng các mặt phẳng tọa độ khi phổ cho phép |
| [V8.1 · Tìm kiếm hữu hạn](01-minimax-rotation/finite-search/README.md) | Cân bằng số lần lượng tử hóa |
| [V8.2 · Tương quan giữa nhóm](01-minimax-rotation/joint-search/README.md) | Cân bằng số ID, kiểm nguy cơ khớp quá sát calibration |
| [V8.3 · Độ đa dạng hình học](01-minimax-rotation/frame-diversity/README.md) | Chuyển sang Qwen, phân biệt số ID với độ khác nhau giữa cơ sở |
| [V9 · Phép quay theo hàng và nhóm](01-minimax-rotation/schur-bank/README.md) | Giảm PPL sau giải mã G32, chấm lỗi trên Schur |
| [V9.1 · Minimax regret trên hàng](01-minimax-rotation/row-regret/README.md) | So sánh các payload hữu hạn khi metric đích chưa biết |
| [V9.2 · Chỉ mục dùng chung](01-minimax-rotation/shared-control/README.md) | Cùng basis, clip và số lần đánh giá, chuyển sang WikiText |
| [V9.3 · Nén chặt và lớp dịch](01-minimax-rotation/compact-coset/README.md) | So hai cách dùng cùng hai bit trên từng hàng |
| [V10 · Giới hạn chia sẻ](01-minimax-rotation/sharing-limit/README.md) | So sánh chính xác số mũ trên lưới hữu hạn |
| [V10.1 · Hai hàng](01-minimax-rotation/pair-circle/README.md) | Giá minimax chính xác trong hai chiều |
| [V11 · Ngân sách theo tile](01-minimax-rotation/tile-budget/README.md) | Hàng đợi, chưa chạy. Tối ưu cách chia sẻ ID theo số byte |
| [V12 · Chuyển mô hình](01-minimax-rotation/scale-transfer/README.md) | Qwen2.5-1.5B ở sáu lớp |
| [V15 Đối chứng tài liệu](01-minimax-rotation/paired-docs/README.md) | 32 văn bản, Schur trên Qwen 1.5B |
| [V15 RTN](01-minimax-rotation/transfer-rtn/README.md) | Đối chứng không hiệu chuẩn trên 0.5B |
| [V15 CUDA Graph](01-minimax-rotation/decode-graph/README.md) | Tốc độ sinh có KV trên T4 |
| [V15 GEMV](01-minimax-rotation/real-gemv/README.md) | Projection lớp 14 từ checkpoint công khai |
| [V15 Nhiều hàng](01-minimax-rotation/many-rows/README.md) | Từ trường hợp xấu nhất sang tích phân trên cầu |
| [V15 Bảng cố định](01-minimax-rotation/fixed-bank/README.md) | Luật hai tham số K và q |
| [V15 Ít cơ sở](01-minimax-rotation/few-rotations/README.md) | Kiểm tra lựa chọn riêng từng hàng |
| [V15 Tinh chỉnh](01-minimax-rotation/finite-bank/README.md) | Cayley sau phép quay chung |
| [V14 PPL dài](01-minimax-rotation/long-ppl/README.md) | Qwen2.5-1.5B, 1024 token mỗi chuỗi |
| [V14 Nén ID chung](01-minimax-rotation/shared-pack/README.md) | Đổi hai bit scale lấy ID riêng |
| [V14 Cửa sổ scale](01-minimax-rotation/scale-window/README.md) | Đối chứng nén offset cho cả hai phía |
| [V14 Bit plane GPU](01-minimax-rotation/gpu-plane/README.md) | Ba mặt phẳng bit trên Tesla T4 |
| [V14 Tile GPU](01-minimax-rotation/gpu-tile/README.md) | Tích lũy theo tile không padding |
| [V14 GPU ghép projection](01-minimax-rotation/gpu-fused/README.md) | ID trong hai bit thấp của scale |
| [V14 Minimax nhiều chiều](01-minimax-rotation/dimension-box/README.md) | Tốc độ tối ưu khi r ≥ d cố định |
| [V13 Qwen 1.5B](01-minimax-rotation/full-scale/README.md) | PPL toàn mô hình và tốc độ sinh |
| [V13 GPU](01-minimax-rotation/gpu-gemv/README.md) | GEMV nén trên T4 |
| [V13 Cặp có trọng số](01-minimax-rotation/weighted-pair/README.md) | Pha tối ưu và tra cứu tiền lệ |
| [V13 Toàn hộp](01-minimax-rotation/full-box/README.md) | Tốc độ minimax khi mở rộng tập tia |
| [V13 Danh sách pha](01-minimax-rotation/phase-list/README.md) | Dựng tất định và chứng chỉ |
| [V12 CPU · GEMV](01-minimax-rotation/packed-gemv/README.md) | Đo trực tiếp trên mã 117 bit |

Đọc [bản thảo](../docs/ROTATION_PAPER.md), [phản biện AI](01-minimax-rotation/AI_REVIEW.md), [báo cáo](../docs/ANGULAR_RESULTS.md) và [đặc tả thực thi](../docs/ANGULAR_REPRO.md) nếu làm bài 1. Với hồ sơ dẫn sang nhánh khác, dùng commit đã ghim để đọc mã và số liệu. Không tự gộp các nhánh hoặc thay cơ sở so sánh.

## Lệnh mở đầu dùng chung cho chat mới

> Đọc repo https://github.com/lhaochen118-ship-it/QuantizeMath trên nhánh research/minimax-rotation-feedback. Đọc AGENTS.md, docs/RULES.md, ideas/README.md rồi hồ sơ tôi chọn và các liên kết nguồn. Bắt đầu từ câu hỏi mở trong mục Bàn giao. Kiểm toán số cũ, chỉ chạy cell mới sau khi chốt dự đoán, giữ kết quả yếu và đối chứng cùng ngân sách. Trước khi phát triển một ý tưởng mới, tạo thư mục riêng theo ideas/TEMPLATE.md và thêm vào mục lục. Viết bằng tiếng Việt, push lên GitHub, không nén file.

Kiểm cấu trúc và liên kết nội bộ bằng `python experiments/ideas_check.py` từ thư mục gốc. Xem [mẫu](TEMPLATE.md) và [quy tắc](../docs/RULES.md).
