# Quy tắc làm việc (do người dùng đặt; phiên sau phải tuân theo)

Cập nhật lần cuối: 16/12/2026.

## Giao tiếp
1. **Hạn chế in nội dung ra màn hình.** Không in log dài, không dán bảng thô, không thuật lại từng bước.
2. Trong lúc chạy, **chỉ hiện thanh tiến độ %** (một dòng), ví dụ bằng
   `experiments/kaggle/tools/progress.sh START_EPOCH TONG_PHUT_UOC_LUONG tk/kernel ...`.
   Kaggle không cho xem log khi kernel đang chạy, nên % là ước lượng theo thời gian.
3. **Khi đã xong hầu hết**, báo cáo ngắn: kết quả tích cực hay tiêu cực, **trên bao nhiêu test case** (ví dụ: "phương pháp X thắng ở 9/12 cấu hình").
4. Trả lời bằng tiếng Việt, ngắn gọn.

## Tự chủ
5. **Không dừng lại hỏi ý kiến** về hướng đi. Những hướng mới nghĩ ra thì **ghi vào repo** (`docs/HANDOFF.md` mục 8 "Hàng đợi chạy đồng loạt"), để lần chạy sau chạy tất cả cùng lúc.
6. Kết quả đã có trong repo hoặc trong báo cáo (`docs/RESEARCH.md`, `docs/HANDOFF.md`, `experiments/results/`) thì **không chạy lại**; chỉ chạy cái chưa có.
7. **Chỉ hỏi người dùng khi:** gặp vấn đề môi trường (không có GPU, kẹt hàng đợi kéo dài ở mọi tài khoản, cần chấp nhận luật cuộc thi, hết hạn mức GPU…) hoặc cần thêm tài khoản Kaggle để tăng tốc.
8. **Không phát cảnh báo** về token Kaggle / HuggingFace trong chat. (Vẫn giữ nguyên quy tắc kỹ thuật bên dưới: token và tên tài khoản không bao giờ được ghi vào repo; đây là việc làm thầm lặng trước mỗi commit, không cần báo.)

## Kỹ thuật (giữ từ trước)
9. Kernel ở hàng đợi quá 10 phút: xoá và đẩy lại, hoặc đổi tài khoản.
10. Trước mỗi commit: quét token (`grep -rIl -E "KGAT_|hf_[A-Za-z0-9]{20,}" . --exclude-dir=.git`; chỉ được khớp `docs/HANDOFF.md` và file này, vì chúng chứa mẫu grep) và quét tên tài khoản (phải rỗng).
11. Mọi kết quả, kể cả âm, đều được đưa lên repo kèm dữ liệu gốc; dự đoán viết **trước** khi có kết quả; số liệu trong tài liệu được đối chiếu tự động với file kết quả (`docs/HANDOFF.md` mục 13).
12. Branch: `claude/gptq-calibration-minimax-free-probability`; không tạo PR khi chưa được yêu cầu.

## Đánh giá kết quả (thêm 16/12/2026 theo yêu cầu người dùng)
13. **Hạ ngưỡng FAIL.** Thang đánh giá: PASS · PARTIAL (lệch nhẹ, hoặc đạt ở một thiết lập hợp lý khác) · NOT YET (chưa kết luận / phụ thuộc thiết lập) · FAIL. Chỉ đánh **FAIL** khi hướng đó cho kết quả *thực sự quá tiêu cực*.
14. Trước khi đánh FAIL phải (i) **soát lại code thật kĩ** (tìm bug, kiểm đơn vị, kiểm định nghĩa chỉ số) và (ii) thử **ít nhất một thiết lập thí nghiệm khác**. Một ý tưởng có thể fail trong thiết lập này nhưng thành công trong thiết lập khác.
15. Hướng cho kết quả hơi tiêu cực thì **thử nghiệm thêm / biến thể nhỏ** (đổi phạm vi áp dụng, đổi chỉ số, đổi baseline, đổi tham số), ghi các biến thể vào hàng đợi và chạy luôn ở lượt sau.
16. Khi đưa kết quả lên repo: đọc lại **lịch sử ghi chép thật** (transcript/log), không chỉ dựa vào trí nhớ; đưa cả kết quả tích cực lẫn tiêu cực, giả thuyết, suy luận, hướng tiếp theo.
