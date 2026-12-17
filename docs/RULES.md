# Quy tắc làm việc (do người dùng đặt; phiên sau phải tuân theo)

Cập nhật lần cuối: 17/12/2026.

## Giao tiếp
1. **Hạn chế in nội dung ra màn hình.** Không in log dài, không dán bảng thô, không thuật lại từng bước.
2. Trong lúc chạy, **chỉ hiện thanh tiến độ %** (một dòng), ví dụ bằng
   `experiments/kaggle/tools/progress.sh START_EPOCH TONG_PHUT_UOC_LUONG tk/kernel ...`.
   Kaggle không cho xem log khi kernel đang chạy, nên % là ước lượng theo thời gian.
3. **Khi đã xong hầu hết**, báo cáo ngắn: kết quả tích cực hay tiêu cực, **trên bao nhiêu test case** (ví dụ: "phương pháp X thắng ở 9/12 cấu hình").
4. Trả lời bằng tiếng Việt, ngắn gọn.

## Tự chủ
5. **Không dừng lại hỏi ý kiến** về hướng đi. Những hướng mới nghĩ ra thì **ghi vào repo** (`docs/HANDOFF.md` mục 8 "Hàng đợi chạy đồng loạt"), để lần chạy sau chạy tất cả cùng lúc (nhánh CASS-Q: `research/cassq/NEXT_RUNS.md`).
6. Kết quả đã có trong repo hoặc trong báo cáo (`docs/RESEARCH.md`, `docs/HANDOFF.md`, `experiments/results/`) thì **không chạy lại**; chỉ chạy cái chưa có.
7. **Chỉ hỏi người dùng khi:** gặp vấn đề môi trường (không có GPU, kẹt hàng đợi kéo dài ở mọi tài khoản, cần chấp nhận luật cuộc thi, hết hạn mức GPU…) hoặc cần thêm tài khoản Kaggle để tăng tốc.
8. **Không phát cảnh báo** về token Kaggle / HuggingFace trong chat. (Vẫn giữ nguyên quy tắc kỹ thuật bên dưới: token và tên tài khoản không bao giờ được ghi vào repo; đây là việc làm thầm lặng trước mỗi commit, không cần báo.)

## Kỹ thuật (giữ từ trước)
9. Kernel ở hàng đợi quá 10 phút: xoá và đẩy lại, hoặc đổi tài khoản.
10. Trước mỗi commit: quét token (`grep -rIl -E "KGAT_|hf_[A-Za-z0-9]{20,}" . --exclude-dir=.git`; chỉ được khớp `docs/HANDOFF.md` và file này, vì chúng chứa mẫu grep) và quét tên tài khoản (phải rỗng).
11. Mọi kết quả, kể cả âm, đều được đưa lên repo kèm dữ liệu gốc; dự đoán viết **trước** khi có kết quả; số liệu trong tài liệu được đối chiếu tự động với file kết quả (`docs/HANDOFF.md` mục 13).
12. Branch: `claude/gptq-calibration-minimax-free-probability` (GPTQ) và `research/cassq-v1` (CASS-Q); không tạo PR khi chưa được yêu cầu.

## Đánh giá kết quả (thêm 16/12/2026 theo yêu cầu người dùng)
13. **Hạ ngưỡng FAIL.** Thang đánh giá: PASS · PARTIAL (lệch nhẹ, hoặc đạt ở một thiết lập hợp lý khác) · NOT YET (chưa kết luận / phụ thuộc thiết lập) · FAIL. Chỉ đánh **FAIL** khi hướng đó cho kết quả *thực sự quá tiêu cực*.
14. Trước khi đánh FAIL phải (i) **soát lại code thật kĩ** (tìm bug, kiểm đơn vị, kiểm định nghĩa chỉ số) và (ii) thử **ít nhất một thiết lập thí nghiệm khác**. Một ý tưởng có thể fail trong thiết lập này nhưng thành công trong thiết lập khác.
15. Hướng cho kết quả hơi tiêu cực thì **thử nghiệm thêm / biến thể nhỏ** (đổi phạm vi áp dụng, đổi chỉ số, đổi baseline, đổi tham số), ghi các biến thể vào hàng đợi và chạy luôn ở lượt sau.
16. Khi đưa kết quả lên repo: đọc lại **lịch sử ghi chép thật** (transcript/log), không chỉ dựa vào trí nhớ; đưa cả kết quả tích cực lẫn tiêu cực, giả thuyết, suy luận, hướng tiếp theo.

## Kiểm chứng và tái lập (thêm 16/12/2026, rút từ các lỗi ở audit D8–D9 của CASS-Q)
17. **Mọi con số ghi vào tài liệu phải tính lại được bằng máy** từ dữ liệu thô: thêm một dòng claim vào script kiểm
    (CASS-Q: `scripts/verify_claims.py`; GPTQ: `experiments/summarize_results.py` + quy trình đối chiếu ở `docs/HANDOFF.md` §13) và chạy nó trước commit.
    Tổng số (checks, test case) phải **tính xong rồi mới viết**, không ước.
18. Mỗi file kết quả phải có **lệnh chính xác** sinh ra nó (REPRODUCE.md hoặc mục tương đương) kèm phiên bản môi trường,
    nguồn dữ liệu + checksum, seed. Khi một cờ CLI được dùng để thu hẹp thí nghiệm (`--layers`, `--quants`…), kiểm tra
    output có ghi lại cờ đó (code có thật sự tôn trọng nó không).
19. Mỗi kết quả "mới" phải được đối chiếu prior art **trước khi** gọi là đóng góp (tìm cả bài cùng hiện tượng, không chỉ
    cùng phương pháp). Ghi nhãn rõ: mới / đã có (trích dẫn) / chưa kiểm.
20. Rà đầy đủ = trích tự động từ transcript các tin nhắn của mình, đối chiếu số/thuật ngữ với repo, rà file kết quả còn
    nằm ngoài repo (scratchpad); không rà bằng cách đọc lại cảm tính.

## Tối ưu thời gian và rà lỗi (thêm 17/12/2026 theo yêu cầu người dùng)
21. **Ở mỗi bước, tìm cách giảm tối đa thời gian mà không ảnh hưởng độ chính xác.** Các cách đã dùng:
    - chạy nhiều kernel Kaggle song song trên cả 4 tài khoản;
    - chạy nhiều tiến trình trong một kernel (`par` trong `research/cassq/kaggle/make_cassq_kernels.py`, mỗi tiến trình
      `cpu // par` luồng);
    - dùng GPU Kaggle cho phần đo trên GPU;
    - chia job theo layer hoặc quantizer để vừa 30 GB RAM;
    - dùng `--win_start` để chỉ tính các cửa sổ còn thiếu;
    - chạy phần nhẹ trên local trong lúc Kaggle chạy;
    - xoá thư mục code khỏi output kernel để tải về nhanh.
22. **Không chạy lại benchmark đã có số liệu report** (nhắc lại quy tắc 6). Áp dụng cả bên trong một benchmark: chỉ chạy
    phần còn thiếu (cửa sổ, layer, cấu hình chưa có), rồi gộp với phần đã có.
23. **Trước mỗi lượt chạy, rà code để tìm lỗi và chỗ chưa tối ưu, dù là nhỏ nhất.** Những thứ cần tìm:
    - tính toán thừa;
    - nhận diện cấu hình sai (ví dụ nhận dạng SR theo tên quantizer);
    - khe hở về tính chặt chẽ của chứng chỉ;
    - lỗi fail-closed làm chết cả lệnh;
    - ép kiểu bão hoà (FP8).
    Ghi mọi phát hiện vào `research/cassq/DECISION_LOG.md` (CASS-Q) hoặc `docs/HANDOFF.md` (GPTQ), kèm cách sửa và ảnh
    hưởng tới kết quả cũ.
