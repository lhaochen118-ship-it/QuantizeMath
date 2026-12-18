# Quy tắc làm việc (do người dùng đặt; phiên sau phải tuân theo)

Cập nhật lần cuối: 18/12/2026.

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

## Kiểm chứng và tái lập (thêm 16/12/2026, rút từ các lỗi ở audit D8–D9 của CASS-Q)
17. **Mọi con số ghi vào tài liệu phải tính lại được bằng máy** từ dữ liệu thô: thêm một dòng claim vào script kiểm
    (CASS-Q: `scripts/verify_claims.py`; GPTQ: `experiments/summarize_results.py` + quy trình đối chiếu ở `docs/HANDOFF.md` §13) và chạy nó trước commit.
    Tổng số (checks, test case) phải **tính xong rồi mới viết**, không ước.
18. Mỗi file kết quả giữ **lệnh chính xác** trong metadata hoặc nhật ký máy cùng phiên bản môi trường,
    nguồn dữ liệu + checksum, seed. Khi một cờ CLI được dùng để thu hẹp thí nghiệm (`--layers`, `--quants`…), kiểm tra
    output có ghi lại cờ đó (code có thật sự tôn trọng nó không).
19. Mỗi kết quả "mới" phải được đối chiếu prior art **trước khi** gọi là đóng góp (tìm cả bài cùng hiện tượng, không chỉ
    cùng phương pháp). Ghi nhãn rõ: mới / đã có (trích dẫn) / chưa kiểm.
20. Rà đầy đủ = trích tự động từ transcript các tin nhắn của mình, đối chiếu số/thuật ngữ với repo, rà file kết quả còn
    nằm ngoài repo (scratchpad); không rà bằng cách đọc lại cảm tính.

## Cập nhật 17/12/2026 · áp dụng cho mọi lượt tiếp theo

21. Tra báo cáo và dữ liệu thô trước khi lập job. Nếu cấu hình đã có số hợp lệ thì dùng lại, không chạy lại benchmark đó. Khi bắt buộc dựng đầu vào chung cho một phương pháp mới, chỉ chấm phương pháp mới. Tách kiểm toán số liệu khỏi huấn luyện và đánh giá lại mô hình.
22. Chỉ đánh FAIL một hướng khi kết quả thực sự rất tiêu cực và đã kiểm tra kỹ mã, chiều ma trận, đơn vị, dữ liệu, baseline, ít nhất một thiết lập thay thế. Kết quả hơi âm, chưa chắc chắn hay nhạy với thiết lập được ghi PARTIAL hoặc NOT YET. Lỗi kỹ thuật phải sửa trước khi đánh giá hướng khoa học. Giữ nguyên kết quả và tiêu chí gốc, báo biến thể theo nhãn riêng.
23. Chủ động thử biến thể có lý do cho hướng yếu. Mỗi lượt ghi dự đoán trước và nêu điều gì sẽ thay đổi quyết định nghiên cứu. Không lựa điểm tốt nhất hậu nghiệm rồi thay endpoint gốc.
24. Tại mỗi bước chọn cách nhanh nhất không giảm độ chính xác. Dùng bộ nhớ đệm có fingerprint, dùng chung activation, chia việc độc lập giữa các CPU hoặc GPU, kiểm soát số luồng BLAS. Chỉ dùng Kaggle khi giảm thời gian thực sau khi tính cả xếp hàng và tải dữ liệu. Tuân thủ hạn mức và điều kiện nền tảng, không hạ precision của phép kiểm chuẩn để đổi lấy tốc độ.

## Cập nhật 18/12/2026 · lưu ý tưởng để đổi phiên

25. Mỗi ý tưởng phát triển có một thư mục riêng dưới [ideas](../ideas/README.md), kể cả biến thể độc lập trong cùng hướng. Tạo ngay khi mở ý tưởng, dùng [mẫu](../ideas/TEMPLATE.md), nối vào mục lục và hồ sơ cha. Viết tiếng Việt rõ ràng, đủ trực giác, công thức, lập luận, đối chứng, mã, bằng chứng thuận và nghịch, điều kiện quyết định và lời nhắn để chat khác tiếp quản. Ghi rõ mốc nguồn nếu ở nhánh khác.
26. Trước khi chạy lưu kế hoạch và dự đoán vào FREEZE.md của ý tưởng mới. Giữ các kế hoạch lịch sử tại đường dẫn gốc. Cập nhật hồ sơ khi có kết quả. Kiểm bằng `python experiments/ideas_check.py` trước khi push. Bàn giao trên GitHub, không nén ZIP.


## Áp dụng cho toàn repo từ 18/12/2026

27. Chỉ viết paper và hướng dẫn tái lập khi đã hoàn tất toàn bộ một hướng nghiên cứu. Viết cả hai một lần ở cuối. Trong quá trình phát triển, không soạn mới hay sửa dần hai loại tài liệu này, kể cả bản nháp đã có. Quy tắc này áp dụng cho mọi hướng và thay thế yêu cầu cũ về cập nhật hai tài liệu theo từng vòng. Vẫn giữ hồ sơ ý tưởng, chứng minh kỹ thuật, dự đoán trước thí nghiệm, code, dữ liệu gốc, metadata và kiểm toán tự động theo quy tắc 11, 17, 18 và 25–26.
