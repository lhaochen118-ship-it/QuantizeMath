# HANDOFF — Toàn bộ trạng thái nghiên cứu để một phiên khác tiếp tục

**18/12/2026 · [Sổ tay liên phiên](../ideas/README.md)** gồm 10 hướng và các nhánh con. Ý tưởng mới cần [thư mục riêng](../ideas/TEMPLATE.md).

**18/12/2026 · Minimax Rotation V9–V10** [Hồ sơ hiện hành](../ideas/01-minimax-rotation/README.md) · [Đối chứng theo bit](../ideas/01-minimax-rotation/compact-coset/README.md) · [Cận hữu hạn](../ideas/01-minimax-rotation/sharing-limit/README.md) · [Số liệu](../experiments/results/angular/schur). Kiểm lại số từ dữ liệu đã lưu bằng `python experiments/schur_audit.py`. Không lặp các thí nghiệm đã báo. Quy tắc 27 áp dụng mọi hướng.

**18/12/2026 · Hướng 1, V8.3** [Paper draft](ROTATION_PAPER.md) · [Định lý P](PIVOT_THEOREM.md) · [Kết quả](ANGULAR_RESULTS.md) · [Tái lập](ANGULAR_REPRO.md). Nhánh `research/minimax-rotation-feedback`. Đọc bảng audit trước khi tạo job, không chấm lại benchmark V1–V8.3.

**17/12/2026 · Hướng 1, V5.2** [Lý thuyết B1–B6](BOUNDED_THEORY.md) · [Kết quả và đặc tả](BOUNDED_RESULTS.md). Nhánh hiện tại `research/minimax-rotation-feedback`. Không lặp V5. Dùng audit từ dữ liệu đã lưu.

**17/12/2026 · V4.1** [Kết quả theo byte](BUDGET_RESULTS.md). Không lặp V4. Tiếp theo kiểm bit dấu trên kiến trúc khác, đối chứng residual cùng byte và kernel.


Tài liệu này gom **mọi** thông tin hữu ích từ phiên làm việc đã tạo ra branch
`claude/gptq-calibration-minimax-free-probability`: yêu cầu ban đầu, các quyết định và lý do, giả thuyết, suy luận,
kết quả (cả tích cực lẫn tiêu cực), lỗi đã gặp và cách sửa, kinh nghiệm hạ tầng (Kaggle, CPU), các lượt chạy còn dở,
và danh sách việc tiếp theo được xếp hạng.

- Tài liệu khoa học chính (định lý, chứng minh, thực nghiệm, đánh giá): `docs/RESEARCH.md` (tiếng Việt, Part I–IX).
- Bảng số sinh tự động: `experiments/results/summary.md` (chạy `python experiments/summarize_results.py > experiments/results/summary.md`).
- Tài liệu này **không** lặp lại chứng minh. Nó ghi lại *ngữ cảnh*, *lý do* và *những gì chưa được viết ở nơi khác*.

---

## 0. Cách đọc nhanh (10 phút)

1. Mục 1 dưới đây: yêu cầu của người dùng và ràng buộc.
2. Mục 2: bảng trạng thái từng kết quả.
3. Mục 5: kết quả end‑to‑end (phần mạnh nhất *và* kết quả âm). Đặc biệt mục 5.6 (**damping cố định 1.0 ngang hoặc tốt hơn CV — kết quả âm quan trọng nhất cho CV**), 5.5 (CV bị kẹt ở trần lưới damping) và 5.4 (phân kỳ của Qwen là lỗi số fp16, không phải thuật toán).
4. Mục 8: các hướng tiếp theo, đã xếp hạng.
5. Sau đó đọc `docs/RESEARCH.md` TL;DR, Part IV (định lý) và Part VIII (đánh giá).

---

## 1. Yêu cầu và ràng buộc của người dùng

**Yêu cầu gốc (prompt tiếng Việt "MASTER RESEARCH PROMPT").**
- Đóng vai principal AI researcher trên repo `lhaochen118-ship-it/QuantizeMath`.
- Khảo sát Quantization / Efficient AI 2023–2026; tìm khoảng trống lý thuyết *thật*; xây dựng cơ chế toán học mới với định lý và chứng minh chặt chẽ.
- Nêu giả thiết trung thực, phản ví dụ, conjecture; kiểm prior art **không bịa trích dẫn**.
- Thực nghiệm tối thiểu; đánh giá trung thực khả năng được nhận ở NeurIPS/ICML/ICLR (người dùng muốn ý tưởng "90% accept"; câu trả lời trung thực là *không thể hứa*, xem `RESEARCH.md` VIII.3).
- Báo cáo theo Part I–IX. Tạo branch mới đặt tên theo hướng nghiên cứu và đẩy mọi thứ lên.

**Các yêu cầu sau đó (theo thứ tự).**
1. "Hãy chạy thực nghiệm lớn hơn trên Kaggle GPU."
2. Hạn chế in log; chỉ báo khi có tiến độ, kết quả (tích cực hoặc tiêu cực), hoặc cần người dùng giúp (thêm tài khoản, môi trường, chấp nhận luật thi, không có GPU, CPU kẹt). **Nếu kernel đợi trong hàng đợi quá 10 phút thì huỷ và đẩy lại.**
3. Nếu kẹt GPU thì dùng một tài khoản Kaggle khác (người dùng chỉ định).
4. Chạy song song Qwen2.5‑7B trên một tài khoản khác.
5. Đưa mọi kết quả lên repo; chạy xong thì cập nhật và báo.
6. (Yêu cầu dẫn tới tài liệu này) Đưa **tất cả** hypothesis, suy luận, hướng phát triển, công việc tiếp theo, findings, experiments lên repo để một phiên khác đọc, đánh giá và đề xuất hướng tiếp theo.
7. "Kiểm tra xem còn thiếu gì nữa ko" — lặp lại nhiều lần, kèm phàn nàn rằng mỗi lần kiểm lại đều lộ ra chỗ thiếu. Vì vậy mục 13 mô tả quy trình kiểm **cơ học** (đối chiếu số tự động, đối chiếu file, đối chiếu scratchpad) thay vì kiểm theo trí nhớ.
8. "Chạy lại GPTQ‑1% Qwen bằng fp32 và 2 lượt 4 bit" (15/12/2026) — **đã xong cả hai** (mục 5.4).

9. (15/12/2026) "Chạy baseline damping cố định lớn trên OLMoE và Qwen" — kết quả nào đã có thì không chạy lại; kèm **bộ quy tắc làm việc mới**, ghi ở `docs/RULES.md` (hạn chế in, chỉ hiện % tiến độ, báo tích cực/tiêu cực trên bao nhiêu test case, ghi hướng mới vào repo để chạy đồng loạt, không dừng hỏi, không cảnh báo token, chỉ hỏi khi vướng môi trường hoặc cần thêm tài khoản). **Phiên sau phải đọc `docs/RULES.md` trước.**

**Bảo mật (bắt buộc giữ nguyên).**
- Người dùng đã dán vào chat một HF token và 4 cặp (tài khoản Kaggle, API token). Chúng **chưa bao giờ** được ghi vào repo.
- Token Kaggle chỉ nằm trong container, mỗi tài khoản một file `chmod 600` (`~/.kaggle/access_token` và `/root/.kaggle_<tên>/access_token`). Container là tạm thời: một phiên mới **sẽ không có** các file này; người dùng phải cung cấp lại (khuyến nghị qua kênh an toàn, không dán vào chat).
- HF token không được dùng (các mô hình tải ẩn danh).
- Trước mỗi commit chạy: `grep -rIl -E "KGAT_|hf_[A-Za-z0-9]{20,}" . --exclude-dir=.git` — kết quả duy nhất được phép là `docs/HANDOFF.md` và `docs/RULES.md` (vì chúng chứa mẫu grep này, không chứa secret). Tên tài khoản Kaggle cũng không được ghi vào repo: kiểm bằng grep các tên đó (danh sách chỉ có trong chat, không ghi ở đây); kết quả phải rỗng.
- Đã khuyên người dùng xoay vòng (rotate) các token và không dán secret vào chat.

**Git.** Làm việc trên `claude/gptq-calibration-minimax-free-probability`. Không tạo PR trừ khi được yêu cầu. Commit kết thúc bằng các dòng attribution theo hướng dẫn của phiên.

---

## 2. Bảng trạng thái (tóm tắt một trang)

| Kết quả | Toán học | Kiểm tổng hợp | Kiểm trên mô hình thật | Ghi chú |
|---|---|---|---|---|
| Bổ đề 1: sai số = $\frac{\Delta^2}{12}\sum_t c_t^\top B c_t$ | đúng, **của [ChenYeh]** | S1 | E1: 4 bit trung vị 0.992 (±3% ở 90% ô); 3 bit 0.953, đuôi 20% | không phải đóng góp mới |
| Định lý 1: luật hữu hạn mẫu chính xác dưới Gaussian | chứng minh đầy đủ | S2 (≤0.02%) | E2: khớp q_proj, gate_up; **down_proj có sàn** | mới |
| Định lý 2: minimax/equalizer, rủi ro ∞ khi $n\le d$ | chứng minh đầy đủ | S7 | gián tiếp: E2b, E5a, E6 | mới; thông điệp "damping là cược Bayes" |
| Định lý 3 + Hệ quả 3.2: profile S‑transform, trần $\ln(1/(1-c))/(c(1-c/2))$ | chứng minh dưới Haar | S3 | E2: q_proj 1.83–1.94 so với trần 1.85 tại $n=2d$; down vượt trần | mới trong ứng dụng; Hadamard thật chưa kiểm |
| Định lý 4: damping tối ưu $\delta^\star\approx\theta^\star/n$ | (a)–(c) chứng minh; **(d) phác thảo** | S6: tỉ số 1.29→1.05→1.01 | E3: độ dốc −0.79…−0.87 (bác bỏ −1/3); **hằng số lệch 2–4×** | cần chứng minh đầy đủ (d) |
| Mệnh đề 5: Stein‑GPTQ trội có điều kiện | chứng minh đầy đủ | S8: 20/20 | E4: 24/24 ô; Stein+CV tốt nhất 23/24; E6 OLMoE: tốt nhất 4/4 ở seed 0 (WikiText‑2), Stein ≤ CV 11/12 (WT2) và 8/12 (C4) qua 3 seed; E6 Qwen: Stein < CV ở 3 bit/16 chuỗi (cả hai tập) và 4 bit/16 chuỗi (chỉ WikiText‑2), > CV ở 3 bit/128 chuỗi | mới; lợi ích so với CV nhỏ và không ổn định khi $n$ lớn |
| Conjecture 1: Stein trội vô điều kiện | **mở** | S8 | – | đóng góp thống kê tiềm năng lớn nhất |
| Hệ quả 6: MoE starvation, luật căn bậc hai $n_e\propto\sqrt{\pi_eK_e}$ | chứng minh từ Đl 1–2 | – | E5a mức lớp: đạt; **luật căn bậc hai chưa kiểm end‑to‑end** | |
| End‑to‑end OLMoE‑1B‑7B (GPU) | – | – | **tích cực, vững qua 3 seed** ở 16 chuỗi; nhỏ ở 128 chuỗi 3 bit; **không có** ở 128 chuỗi 4 bit | 3 seed |
| End‑to‑end Granite (CPU) | – | – | tích cực ở 8 chuỗi; **âm ở 64 chuỗi, 3 bit** | xem mục 5 |
| End‑to‑end Qwen2.5‑7B (GPU) | – | – | **tích cực (1 seed)**: 16 chuỗi 3 bit, Stein+CV thu hẹp 36% khoảng cách; 4 bit 16 chuỗi: 27–29%; 128 chuỗi 3 bit: GPTQ‑1% phân kỳ (NaN) ở fp16, **hữu hạn ở fp32** (8.163) → lỗi số fp16 | xem mục 5.3, 5.4 |
| Baseline damping cố định (OLMoE 3 seed + Qwen, 41 test case) | – | – | **âm cho CV**: fixed 1.0 thắng CV 8/11 cấu hình (WT2), 6/11 (C4); fixed tốt nhất (chọn sau) thắng CV 10/11. **Stein+CV vẫn thắng fixed tốt nhất 8/11 (WT2)** | mục 5.6 |

---

## 3. Quá trình nghiên cứu, quyết định và lý do

### 3.1 Chọn bài toán
- Đã xét 6 ứng viên (P1–P6, bảng ở `RESEARCH.md` II.1): lý thuyết thống kê của calibration (P1), giới hạn phép quay cho absmax (P2), FP4/MX (P3), lan truyền sai số theo độ sâu (P4), hình học KV cache (P5), precision scaling law (P6).
- Chọn P1 vì: (i) gần với thực hành (damping 1%/5%/10% là hằng số không có lý thuyết), (ii) có chiều sâu toán (minimax, Stein, xác suất tự do), (iii) kiểm được rẻ ở mức một lớp trên CPU.

### 3.2 Cú pivot do prior art (quan trọng cho đánh giá tính mới)
- Ý tưởng ban đầu: "GPTQ = chuỗi hồi quy ridge" + chọn damping bằng cross‑validation.
- Lượt kiểm prior art tìm thấy cả hai trong **[ChenYeh]** (Zenodo, doi:10.5281/zenodo.24281200, v9, 16/11/2026). Ngoài ra **[GeorgeSaab]** (arXiv:2609.31560) đưa ra cận tổng quát hoá và khuyến nghị damping $(d/n)^{1/3}$; **[Keung]** (arXiv:2610.18139) cực tiểu $d\det(H)^{1/d}$ theo cặp (phép quay, feedback); **[AVELIN]** đo held‑out/in‑sample ≈ 2.6× ở $n/d\approx0.1$–$0.4$.
- Quyết định: dùng đồng nhất thức như bổ đề đã biết và dời đóng góp sang các **kết quả chính xác** (Định lý 1–4, Mệnh đề 5, Hệ quả 6). CV damping của chúng ta là *phương pháp của [ChenYeh]*; reviewer sẽ thấy điều đó.
- Rủi ro còn lại: lĩnh vực chuyển động theo tuần; phiên sau nên tìm lại prior art (từ khoá gợi ý ở mục 9).

### 3.3 Định vị bài viết
- Định vị trung thực: "lý thuyết thống kê của calibration trong PTQ bậc hai", **không** phải "phương pháp mới".
- Ước lượng chủ quan (`RESEARCH.md` VIII.3): khoảng 20–30% ở main track như hiện tại; 35–45% nếu chứng minh Conjecture 1 và viết đầy đủ Định lý 4(d); 50–60% nếu thêm mở rộng elliptic/phụ thuộc và thực nghiệm lớn. Không thể hứa 90%.

---

## 4. Giả thuyết đã kiểm trên lớp thật (Granite‑3.0‑1B‑A400M, CPU)

Thiết lập, tiêu chí bác bỏ và bảng đầy đủ ở `RESEARCH.md` VII.2. Tóm tắt:

| Giả thuyết | Kết luận | Bằng chứng chính |
|---|---|---|
| H1: Bổ đề 1 dự báo đúng GPTQ tất định (±15% ở 4 bit) | **Đạt ở 4 bit**, đạt một phần ở 3 bit | trung vị 0.992 (4 bit), 0.953 (3 bit); lệch lớn nhất 10.5% / 19.6% |
| H2: lạc quan in‑sample tăng khi $n/d$ giảm; không vượt trần Hệ quả 3.2 quá 20% khi $n/d\ge2$ | **Đạt ở q_proj, gate_up; không đạt ở down_proj** | down: vượt trần 14–164% ở $n/d=2$, sàn 1.09–1.58 ở $n/d=16$ |
| H3: $\delta^\star$ giảm với độ dốc ≈ −1 | **Bậc đạt, hằng số không** | độ dốc −0.79, −0.86, −0.87; $\delta^\star/(\theta^\star/n)$ = 1.75–4.15 |
| H4: Stein ≤ GPTQ không damping mọi nơi | **Đạt** | 24/24; Stein+CV tốt nhất 23/24 |
| H5: lợi ích CV tập trung ở expert đói dữ liệu | **Đạt ở mức lớp** | GPTQ‑1% tới 2.4× RTN ở expert hiếm; CV đưa về ≈1×; nhóm tệ nhất $n_e/d\in[0.25,1]$ (double descent) |

**Suy luận rút ra (chưa kiểm tách riêng).**
- Sàn của down_proj (E2) và hằng số lệch 2–4× (E3) có cùng các nghi phạm: (1) token trong một cửa sổ phụ thuộc nhau ⇒ $n_{\rm eff}<n$; (2) dịch phân phối train→test ⇒ ridge tối ưu có giới hạn khác 0; (3) đầu vào $\mathrm{silu}(g)\odot u$ đuôi nặng, ngoài giả thiết Gaussian; (4) tiệm cận của Định lý 4(d) cần $n/d$ vài chục.
- Nhóm expert tệ nhất là $n_e/d\in[0.25,1]$ chứ không phải nhóm đói nhất: khớp double descent của ridge gần như không điều chuẩn quanh $c\approx1$; khi $n\ll d$ damping 1% chiếm ưu thế trên không gian null nên GPTQ suy biến về gần RTN.
- Stein bổ sung chứ không thay damping: Mệnh đề 5 chỉ hứa trội so với GPTQ *không damping*, mà chính baseline này đã rất tệ ở down_proj.

---

## 5. Kết quả end‑to‑end (perplexity)

### 5.1 Granite‑3.0‑1B‑A400M trên CPU (WikiText‑2 test 40×512 token; calibration WikiText‑2 train; per‑channel đối xứng). FP16 = 9.180

| bit | chuỗi calib | RTN | GPTQ 1% | CV fold theo token | CV fold theo chuỗi |
|---|---|---|---|---|---|
| 3 | 8 | 2094.7 | 848.7 | 208.9 | **105.1** |
| 3 | 64 | – | **61.6** | 71.6 | 67.7 |
| 4 | 8 | 14.17 | 12.49 | **11.25** | (chưa chạy) |

- **Tích cực:** ở 8 chuỗi (37% ma trận có $n<d$), CV giảm perplexity 4× (token‑fold) đến 8× (sequence‑fold) so với 1%.
- **Tiêu cực, vẫn đứng:** ở 64 chuỗi, 3 bit, CV *thua* 1% (67.7–71.6 so với 61.6).
  - Giả thuyết A (đã kiểm, giải thích **một phần**): fold theo token để các token tương quan cùng chuỗi nằm ở cả train và val ⇒ CV lạc quan ⇒ damping quá nhỏ. Chuyển sang fold theo chuỗi: damping trung bình tăng 0.235 → 0.333, perplexity 71.6 → 67.7, nhưng vẫn kém 61.6.
  - Giả thuyết B (**chưa kiểm**): tiêu chí CV là sai số tái tạo *từng lớp* với đầu vào FP; ở 3 bit trên mô hình 1B, sai số tích luỹ giữa các lớp chiếm ưu thế; damping lớn làm GPTQ gần RTN hơn, có lợi theo lớp nhưng có thể có hại toàn mô hình. Thí nghiệm kiểm: xem mục 8, mục A3.
  - Giả thuyết C (**chưa kiểm**): ở 3 bit per‑channel, clipping làm Bổ đề 1 lệch tới 20% (E1), nên tiêu chí CV (dựa trên Bổ đề 1) chọn sai khi khác biệt thật giữa các mức damping nhỏ.
  - Lưu ý: GPU pipeline (OLMoE) **không** thấy hiện tượng này ở 128 chuỗi (CV ≤ 1% ở cả 2 cấu hình), nhưng nó dùng group‑128 / 4‑bit và mô hình khác.
- Dữ liệu: `experiments/results/e2e.jsonl`, log damping từng ma trận `experiments/results/e2e_*_dampinglog.json`.

### 5.2 OLMoE‑1B‑7B trên Kaggle (1×T4; calibration C4 train theo giao thức GPTQ, chuỗi 2048, seed 0, 16 lồng trong 128; đánh giá WikiText‑2 test / C4 val 256×2048). FP16 = 7.488 / 11.808

| bit | group | chuỗi | RTN | GPTQ 1% | GPTQ‑CV | Stein+CV |
|---|---|---|---|---|---|---|
| 3 | 128 | 16 | 9.883 / 13.963 | 10.303 / 13.894 | 9.433 / 13.362 | **9.372 / 13.325** |
| 3 | 128 | 128 | 9.883 / 13.963 | 9.239 / 13.256 | 9.205 / 13.208 | **9.137 / 13.203** |
| 4 | per‑channel | 16 | 8.426 / 12.718 | 8.542 / 12.612 | 8.306 / 12.509 | **8.296 / 12.499** |
| 4 | per‑channel | 128 | 8.426 / 12.718 | 8.278 / 12.478 | 8.235 / 12.454 | **8.235** / 12.466 |

- (Bảng trên là seed 0. Kết quả 3 seed ở mục 5.2b; một nhận định của seed 0 đã phải sửa.) **Tích cực (khớp Định lý 2, Hệ quả 6), seed 0:** ở 16 chuỗi, GPTQ‑1% **tệ hơn RTN** trên WikiText‑2 (3 bit 10.30 > 9.88; 4 bit 8.54 > 8.43). CV đảo ngược điều đó; Stein+CV thu hẹp khoảng cách tới FP16 thêm 33% (3 bit) và 23% (4 bit).
- **Nhỏ:** ở 128 chuỗi chỉ còn 5–6% khoảng cách (seed 0); xem 5.2b cho kết luận qua 3 seed.
- **Giới hạn:** Stein+CV@16 (9.37) vẫn kém GPTQ‑1%@128 (9.24): sửa được cách dùng ngân sách nhỏ, không bù được thiếu dữ liệu.
- Damping CV chọn: trung bình $\log_{10}$rel = −0.15 (rel ≈ 0.7) ở 16 chuỗi, −0.46 (≈ 0.35) ở 128 chuỗi ⇒ 35–70× lớn hơn 1%, giảm theo $n$ đúng chiều Định lý 4.
- `frac_n_lt_d` = 6.5% ma trận ở 16 chuỗi (expert hiếm), 0 ở 128 chuỗi.
- Chi phí: CV thêm ≈ 11–12 phút / lượt trên OLMoE (quantize ≈ 3 phút với 1%, 14–18 phút với CV). Damping CV không phụ thuộc số bit nên được lưu đệm theo (seed, ncal) và dùng lại cho các lượt sau, kể cả Stein+CV — **thời gian của các lượt dùng lại không gồm phần CV**.
- Dữ liệu: `experiments/results/kaggle/olmoe_results.jsonl`, log tiến độ `olmoe_progress.log`, damping từng ma trận `olmoe_damping/*.json` (mỗi bản ghi có `rel`, `n`, `d`, nguồn rel).

### 5.2b OLMoE qua 3 seed calibration
**Bảng (seed 0, 1, 2; mỗi seed một tập 16 ⊂ 128 chuỗi riêng).** Trung bình ± độ lệch chuẩn, WikiText‑2 / C4. Cột cuối: hiệu (GPTQ‑1% − Stein+CV) trên WikiText‑2 ghép cặp theo seed.

| bit | group | chuỗi | GPTQ 1% | GPTQ‑CV | Stein+CV | hiệu 1% − Stein (min…max) |
|---|---|---|---|---|---|---|
| 3 | 128 | 16 | 9.984±0.278 / 13.822±0.074 | 9.356±0.068 / 13.358±0.007 | **9.288±0.076 / 13.328±0.008** | 0.696 (0.570…0.931) |
| 3 | 128 | 128 | 9.230±0.012 / 13.246±0.009 | 9.174±0.029 / 13.201±0.019 | **9.140±0.027** / 13.202±0.005 | 0.090 (0.066…0.101) |
| 4 | per‑channel | 16 | 8.470±0.065 / 12.615±0.032 | 8.287±0.024 / 12.516±0.006 | **8.258±0.034 / 12.492±0.012** | 0.213 (0.174…0.246) |
| 4 | per‑channel | 128 | 8.254±0.034 / **12.450**±0.031 | 8.233±0.013 / 12.444±0.010 | **8.230**±0.008 / 12.458±0.013 | 0.024 (−0.007…0.043) |

RTN (không phụ thuộc seed): 9.883 / 13.963 (3 bit), 8.426 / 12.718 (4 bit). Kết luận qua 3 seed:
- **Ở 16 chuỗi, lợi ích vững:** Stein+CV thắng GPTQ‑1% ở **3/3 seed** cho cả hai mức bit và cả hai tập đánh giá; trung bình thu hẹp khoảng cách tới FP16 thêm 28% (3 bit) và 22% (4 bit).
- **Sửa lại nhận định của seed 0:** "GPTQ‑1% tệ hơn RTN" chỉ đúng ở **1/3 seed** với 3 bit (10.30; hai seed còn lại 9.79 và 9.85 tốt hơn RTN 9.88) và **2/3 seed** với 4 bit (8.54, 8.46 so với RTN 8.43; seed 1 là 8.42). Trung bình qua seed, GPTQ‑1% vẫn kém RTN trên WikiText‑2 ở cả hai mức bit (9.98 > 9.88; 8.47 > 8.43), nhưng tốt hơn RTN trên C4. Đây là vùng biên, không phải đảo ngược rõ rệt.
- **Phát hiện mới: damping lớn làm kết quả ổn định hơn theo seed.** Ở 16 chuỗi, độ lệch chuẩn qua seed giảm từ 0.278 xuống 0.076 (3 bit, ~3.7 lần) và từ 0.065 xuống 0.034 (4 bit). Điều này khớp trực giác của Định lý 2: damping là prior, nên giảm phương sai ước lượng theo mẫu calibration.
- **Ở 128 chuỗi, 3 bit:** lợi ích nhỏ (5% khoảng cách) nhưng **cùng dấu ở 3/3 seed** trên cả hai tập ⇒ có thật, không phải nhiễu.
- **Ở 128 chuỗi, 4 bit per‑channel: không có lợi ích (kết quả trung tính/âm).** Trên WikiText‑2 hiệu trung bình 0.024 với một seed âm; trên C4, Stein+CV **kém** GPTQ‑1% (12.458 so với 12.450; thua ở seed 1 và 2).
- Tổng cộng 12 cặp (seed × cấu hình): Stein+CV < GPTQ‑1% ở 11/12 trên WikiText‑2 và 10/12 trên C4; Stein+CV ≤ CV ở 11/12 trên WikiText‑2 nhưng chỉ 8/12 trên C4. **Lợi ích của Stein so với CV trên C4 không ổn định.**
- Dữ liệu: `experiments/results/kaggle/olmoe_seeds_results.jsonl`, `olmoe_seeds_damping/`, `olmoe_seeds_progress.log`, `olmoe_seeds_kernel_stdout.log`. Bảng sinh bởi `kaggle_seeds()` trong `summarize_results.py`.
- **Hệ quả cho hướng tiếp theo:** (i) thông điệp "GPTQ‑1% thua RTN" ở end‑to‑end yếu hơn ở mức lớp; nên nhấn mạnh *ổn định theo seed* và *thắng ở mọi seed* thay vì "thua RTN"; (ii) cần giải thích vì sao lợi ích biến mất ở 4 bit per‑channel, 128 chuỗi (có thể chỉ là $n/d$ đủ lớn, đúng Định lý 4); (iii) Stein so với CV trên C4 không ổn định ⇒ chưa nên quảng bá Stein như cải tiến end‑to‑end chắc chắn.

### 5.3 Qwen2.5‑7B (dense) trên Kaggle (2×T4). FP16 = 6.833 / 11.881. **Đã xong** (1 seed, 7/9 lượt + 3 lượt từ lần chạy đầu)

| Bit | Nhóm | Chuỗi | RTN | GPTQ‑1% | CV | Stein+CV |
|---|---|---|---|---|---|---|
| 3 | 128 | 16 | 11.971 / 18.343 | 8.940 / 14.022 | 8.314 / 13.381 | **8.189 / 13.327** |
| 3 | 128 | 128 | 11.971 / 18.343 | **NaN** (phân kỳ) | **8.052 / 13.183** | 8.071 / 13.194 |
| 4 | per‑channel | 16 | 9.122 / 15.294 | 8.052 / 13.193 | 7.718 / **12.844** | **7.700** / 12.860 |

- **Dự đoán viết trước (lợi ích nhỏ hơn OLMoE) đã sai:** ở 16 chuỗi 3 bit, Stein+CV thu hẹp 36% (WT2) / 32% (C4) khoảng cách tới FP16 so với GPTQ‑1%, lớn hơn OLMoE (28%). Chỉ 1 seed.
- **Phần dự đoán về `down_proj` có bằng chứng gián tiếp:** CV chọn rel = 0.75 cho `down_proj` ở 25/28 lớp (16 chuỗi) và ≥ 0.225 ở 26/28 lớp ngay cả với 128 chuỗi; các ma trận khác (q/k/v, o, gate/up) phần lớn 0.075–0.225 (16 chuỗi) và 0.0225–0.075 (128 chuỗi). Chưa có ablation (chỉ đổi damping của `down_proj`) để khẳng định nguồn lợi ích.
- **Kết quả bất ngờ: GPTQ‑1% với 128 chuỗi phân kỳ.** Sau khi lượng tử hoá lớp 0–3, mọi activation vào lớp 4 không hữu hạn (log: `layer 4..27: dropped 1048576 non-finite activation rows`), perplexity NaN. Với 16 chuỗi thì không. CV/Stein+CV cùng 128 chuỗi ổn. Đây gần như chắc là nguyên nhân của lỗi `cholesky failed` ở lượt Qwen đầu tiên; bản sửa "bỏ hàng không hữu hạn" chỉ tránh crash. **Giả thuyết (chưa kiểm):** tràn fp16 ở các kênh activation cực lớn của Qwen2.5 khi trọng số lượng tử hoá với damping nhỏ. Việc cần làm: chạy lại lượt này với forward fp32 hoặc bf16, ghi $\max|W_q|$ và $\max|$activation$|$ từng lớp; nếu phân kỳ do fp16 thì đây là lập luận *thực tiễn* cho damping lớn (ổn định số), khác với lập luận thống kê của Định lý 2. Không được viết là "GPTQ‑1% luôn phân kỳ".
- Stein so với CV: thắng ở 16 chuỗi, thua nhẹ ở 128 chuỗi (8.071 so với 8.052) — cùng mẫu hình với OLMoE.
- Thời gian lượng tử hoá: CV lần đầu 165 phút (16 chuỗi) và 203 phút (128 chuỗi), so với 13 phút cho GPTQ‑1%; Stein+CV dùng damping lưu đệm: 21 và 61 phút. Đây là điểm yếu thực tế cần nêu trong bài (hoặc thay CV bằng công thức $\delta^\star\approx\theta^\star/n$ của Định lý 4).
- Dữ liệu: `experiments/results/kaggle/qwen7b_results.jsonl` (lượt 2), `qwen7b_run1.jsonl` (FP16, RTN 3 bit, GPTQ‑1% 16 chuỗi), `qwen7b_damping/`, `qwen7b_progress.log`, `qwen7b_kernel_stdout.log`. `frac_n_lt_d` = 0.857 của lượt phân kỳ trong JSON là do $n=0$ sau khi bỏ hàng (`summary.md` nay lấy cột này từ lượt CV).

---

### 5.4 Lượt chạy tiếp theo cho Qwen: chẩn đoán phân kỳ (fp32) và 2 lượt 4 bit — dự đoán ghi **trước** khi có kết quả

Người dùng yêu cầu chạy lại GPTQ‑1% của Qwen bằng fp32 và chạy 2 lượt 4 bit bị bỏ. Thiết kế:
- **fp32 toàn mô hình không khả thi**: Qwen2.5‑7B ở fp32 ≈ 30 GB, lớn hơn 2×T4 (2×14.6 GB) và gần bằng RAM máy chủ Kaggle. Vì vậy chế độ `prec="fp32"` giữ trọng số trên RAM ở 16 bit nhưng **mọi phép tính trên GPU ở fp32**: từng lớp, embedding, norm cuối và `lm_head` được ép kiểu sang fp32 khi đưa lên GPU (cả lúc thu thống kê lẫn lúc đo perplexity). Ép fp16→fp32 không mất thông tin.
- Lớp **đã lượng tử hoá** được lưu trên RAM ở **bf16** (cùng dải số với fp32, nên trọng số lớn không thể thành inf). Sai số làm tròn bf16 (~0.2% tương đối) nhỏ hơn nhiều so với bước lượng tử 3 bit, nhưng đây vẫn là một khác biệt cần ghi nhận khi so với lượt fp16.
- `diag=true` ghi `diag_<tag>.json`: với từng ma trận, max|W|, max|Q|, số phần tử Q không hữu hạn và số phần tử vượt dải fp16 (65504); với từng lớp, max|activation| (trên phần tử hữu hạn) và số hàng activation không hữu hạn sau lớp đó. Progress log in một dòng `diag layer i` cho mỗi lớp.
- Kernel `qcal-qwen7b-fp32`, theo thứ tự: (1) GPTQ‑1%, 3 bit g128, 128 chuỗi, **fp32** + chẩn đoán; (2) cùng lượt đó ở **fp16** + chẩn đoán (để biết tràn bắt đầu ở đâu); (3) mô hình gốc đo bằng fp32 (mốc so sánh); (4) GPTQ‑1%, 3 bit g128, 16 chuỗi, fp32 + chẩn đoán (đối chứng với 8.940 ở fp16).
- Kernel `qcal-qwen7b-4bit`: GPTQ‑1% 4 bit per‑channel @16 (có chẩn đoán) và Stein+CV 4 bit @16. Stein+CV dùng lại **đúng** damping CV của kernel trước (`rel_init` nạp từ `qwen7b_damping/damping_cv_b4_gNone_n16.json`) để khỏi tính lại CV (~150 phút) và để so sánh nhất quán với ô CV 7.718.

**Dự đoán (viết trước khi có kết quả, để kiểm trung thực):**
1. Nếu nguyên nhân là tràn số fp16 (giả thuyết chính), lượt (1) fp32 cho perplexity **hữu hạn**, có lẽ trong khoảng 8.0–8.6 trên WikiText‑2 (gần CV 8.052, có thể kém hơn một chút), và lượt (2) fp16 cho thấy max|activation| hoặc max|Q| vượt 65504 ở khoảng lớp 3.
2. Nếu lượt (1) fp32 **cũng** phân kỳ hoặc cho perplexity rất lớn (> 20), thì nguyên nhân là thuật toán: GPTQ với damping 1% làm trọng số bùng nổ (max|Q| ≫ max|W|), không phải do định dạng số. Khi đó đây là bằng chứng thực nghiệm trực tiếp cho Định lý 2 (damping nhỏ = rủi ro lớn) chứ không chỉ là vấn đề ổn định số.
3. Lượt (4) fp32 @16 chuỗi cho kết quả gần 8.940 (sai khác < 1%); nếu lệch nhiều, mọi so sánh fp16 trước đây cần xem lại.
4. 4 bit @16: GPTQ‑1% nằm giữa RTN 9.122 và CV 7.718, khoảng 7.9–8.2; Stein+CV ≤ CV (khoảng 7.65–7.72).

**Kết quả kernel `qcal-qwen7b-4bit` (xong 15/12/2026, 81 phút, không lỗi) — so với dự đoán 4:**
- GPTQ‑1% = 8.052 / 13.193 → **đúng dự đoán** (trong 7.9–8.2).
- Stein+CV = 7.700 / 12.860 → **đúng trên WikiText‑2** (≤ CV 7.718, trong 7.65–7.72) nhưng **sai trên C4** (12.860 > CV 12.844). Lại cùng mẫu hình OLMoE: Stein thắng CV trên WikiText‑2, không ổn định trên C4.
- Thu hẹp khoảng cách tới FP16 so với GPTQ‑1%: CV 27% / 27%; Stein+CV 29% / 25% (WT2 / C4). Nhỏ hơn 3 bit (30–36%) — khớp trực giác: 4 bit sai số lượng tử nhỏ hơn nên phần do ước lượng Hessian chiếm tỉ trọng nhỏ hơn.
- Chẩn đoán lượt GPTQ‑1% 4 bit (fp16): max|Q|/max|W| = 0.86–1.07 ở mọi ma trận (không bùng nổ trọng số); activation lớn nhất ≈ 9 600 sau lớp 3 và ≈ 1.26·10⁴ ở lớp 4–25 (kênh activation cực lớn của Qwen2.5), giảm còn 2 752 và 5 636 ở hai lớp cuối; không có hàng không hữu hạn. Dải fp16 là 65 504, tức chỉ còn **biên ~5 lần**. Đây là bằng chứng gián tiếp ủng hộ giả thuyết tràn fp16 cho lượt 3 bit @128 phân kỳ: chỉ cần lượng tử hoá làm kênh lớn tăng ~5 lần là tràn. Lượt fp32/fp16 chẩn đoán của kernel còn lại sẽ trả lời trực tiếp.
- Thời gian: GPTQ‑1% 19 phút lượng tử + 20 phút đánh giá; Stein+CV 21 + 20 phút (damping nạp sẵn).

**Kết quả kernel `qcal-qwen7b-fp32` (xong 16/12/2026, 4/4 lượt, không lỗi) — so với dự đoán 1–3:**
- (1) GPTQ‑1% 3 bit @128 **fp32 = 8.163 / 13.267** (hữu hạn) → **dự đoán 1 đúng** (trong 8.0–8.6, kém CV 8.052 một chút). Chẩn đoán fp32: max|Q|/max|W| ≤ 1.27 ở mọi ma trận, activation lớn nhất 12 954, không hàng nào không hữu hạn.
- (2) Cùng lượt ở **fp16 lại cho NaN**, và chẩn đoán chỉ ra chính xác chỗ hỏng: ma trận `down_proj` của **lớp 3** có **67 891 712 phần tử Q không hữu hạn** (toàn bộ ma trận 3584×18944); trước khi lượng tử lớp 3, activation lớn nhất chỉ 45, sau lớp 3 mọi hàng (262 144) đều không hữu hạn. Ở fp32, cùng lớp này có activation đầu ra ≈ 9 941 (kênh activation cực lớn của Qwen2.5 sinh ra ở `down_proj` lớp 3). → **dự đoán 1 đúng về vị trí (lớp 3)**, nhưng cơ chế cụ thể là **GPTQ (Hessian/Cholesky) ở fp16 với damping 1% sinh Q = NaN/inf**, chứ không phải activation vượt 65 504 trước. Damping lớn hơn tránh được lỗi này ngay cả ở fp16 (fixed 0.1 @128 fp16: không phần tử nào không hữu hạn, mục 5.6). Dự đoán 2 (nguyên nhân thuật toán) **bị bác bỏ**.
- (3) GPTQ‑1% 3 bit @16 fp32 = **8.921 / 14.031** so với fp16 8.940 / 14.022 (lệch 0.2% / 0.06%) → **dự đoán 3 đúng**; các so sánh fp16 trước đây giữ nguyên.
- Mốc fp32 của mô hình gốc = 6.833 / 11.881, trùng fp16.
- Hệ quả cho bài báo: ô NaN của bảng Qwen nên ghi là "GPTQ‑1% thất bại về số ở fp16 (lớp 3 `down_proj`), fp32 cho 8.163"; vẫn là một ví dụ thực tế rằng damping 1% kém bền (một dạng rủi ro của Định lý 2 về mặt số), nhưng **không** được trình bày là bùng nổ trọng số do thống kê.

### 5.5 Phân tích damping mà CV đã chọn (phát hiện mới, rút từ file damping, không cần chạy thêm)

Script: `experiments/analyze_cv_damping.py`; đầu ra: `experiments/results/cv_damping_analysis.txt`. Lưới CV là rel ∈ {0.001, 0.01, 0.03, 0.1, 0.3, 1.0}, nhân với $(K-1)/K=0.75$ khi dùng trên toàn bộ dữ liệu, nên giá trị lớn nhất có thể chọn là **0.75** và nhỏ nhất là 0.00075.

1. **CV bị chặn ở trần lưới (censoring) — điểm yếu quan trọng của thiết kế thực nghiệm.**
   - OLMoE, 16 chuỗi: **97–98%** ma trận (gần như mọi expert) chọn đúng trần 0.75, ở cả 3 seed.
   - OLMoE, 128 chuỗi: 42–45% ở trần (expert `down` 61–63%).
   - Qwen, 16 chuỗi: 29% (`down_proj` 89%); 128 chuỗi: 7%.
   - Hệ quả: (a) với OLMoE @16 chuỗi, "Stein+CV" trên thực tế gần như là **damping cố định 0.75 cho expert** cộng Stein; damping tối ưu thật có thể còn lớn hơn, nên lợi ích đo được có thể bị **đánh giá thấp**; (b) reviewer sẽ hỏi ngay: *một baseline damping cố định lớn (ví dụ 0.1 hoặc 0.75 cho mọi ma trận) có đạt bằng CV không?* Hiện **chưa có** baseline này. Nếu baseline cố định đạt bằng CV thì đóng góp thực hành thu về "dùng damping lớn hơn nhiều so với 1%" (vẫn có giá trị, và khớp Định lý 2), còn CV chỉ là cách chọn tự động.
   - Việc cần làm: mở rộng lưới lên 3 và 10; thêm baseline rel cố định ∈ {0.1, 0.3, 1.0}.
2. **Tỉ lệ theo $n$:** từ 16 lên 128 chuỗi, trung vị rel giảm theo $n^{-\alpha}$ với $\alpha\approx0.53$–0.58 cho hầu hết loại ma trận (Qwen q/k/v: 1.11; expert `down` của OLMoE: 0 vì kẹt ở trần cả hai mức). Lưới có bước nửa thập phân nên $\alpha$ thô, và việc kẹt ở trần với 16 chuỗi làm $\alpha$ bị **đánh giá thấp**. So với lý thuyết: Định lý 4 dự đoán $\alpha=1$; E3 trên lớp thật cho độ dốc 0.79–0.87. Khoảng cách này phù hợp với giả thuyết $n_{\rm eff}<n$ (token trong một chuỗi phụ thuộc nhau) nhưng chưa kiểm.
3. **Tỉ lệ theo $d/n$:** trung vị của rel/($d/n$) nằm trong 0.7–17 tuỳ loại ma trận và mô hình — **không có hằng số chung**, nên một quy tắc đơn giản rel = c·d/n chưa thay được CV. Với Qwen, `down_proj` (d = 18944) có rel/(d/n) ≈ 1.3–3.1, gần với các ma trận hẹp; tức `down_proj` cần damping lớn chủ yếu vì $d/n$ lớn, khớp Định lý 2/4.
4. Ghi chú: rel của expert OLMoE tính với $n$ = số token được định tuyến tới expert đó.

### 5.6 Baseline damping cố định lớn (**đã xong 16/12/2026**, 41/41 lượt, không lỗi) — thiết kế và dự đoán viết trước

Mục đích: trả lời câu hỏi ở 5.5 — CV có cần thiết, hay chỉ cần damping lớn cố định? Đã kiểm: repo chưa có lượt end‑to‑end nào với damping cố định khác 1% (E3/E4 chỉ ở mức lớp), nên phải chạy.
- Phương pháp mới `fixed`: GPTQ với cùng một rel cho mọi ma trận (`run["rel"]`). Giá trị rel ∈ {0.1, 0.3, 1.0, 3.0} cho OLMoE (3.0 vượt trần lưới CV 0.75) và {0.1, 0.3, 1.0} cho Qwen.
- Kernel `qcal-olmoe-fixed`: seed 0, {3 bit g128, 4 bit per‑channel} × {16, 128 chuỗi} × 4 rel = 16 lượt. So với bảng 5.2 (cùng seed, cùng tập calibration).
- Kernel `qcal-olmoe-fixed-seeds`: seed 1, 2, 16 chuỗi, 2 mức bit × 4 rel = 16 lượt. So với bảng 5.2b.
- Kernel `qcal-qwen7b-fixed`: {3 bit g128 @16, 4 bit per‑channel @16, 3 bit g128 @128} × 3 rel = 9 lượt; lượt @128 bật chẩn đoán (xem damping lớn có tránh được phân kỳ không).
- Tổng: **41 test case** (cấu hình × seed × rel).

**Dự đoán (viết trước):**
1. OLMoE @16 chuỗi: fixed 1.0 ≈ CV (chênh < 1%), vì CV đã chọn trần 0.75 cho 97–98% ma trận; fixed 3.0 có thể **tốt hơn** CV (nếu tối ưu thật vượt trần) — nếu đúng thì lợi ích CV đã bị đánh giá thấp. Fixed 0.1 kém CV.
2. OLMoE @128 chuỗi và Qwen: không có hằng số nào thắng CV ở mọi cấu hình, vì damping CV chọn khác nhau theo loại ma trận (Qwen: `down_proj` 0.75 so với q/k/v 0.0225–0.225). Hằng số tốt nhất ở mỗi cấu hình có thể gần CV (trong 1–2%).
3. Qwen 3 bit @128: fixed ≥ 0.1 không phân kỳ (khác GPTQ‑1%).
4. Hệ quả cho bài báo: nếu (1) và (2) đúng, thông điệp là "damping phải lớn hơn nhiều so với 1% khi n/d nhỏ (Định lý 2), và CV là cách chọn không cần dò tay; một hằng số chỉ tốt khi biết trước chế độ n/d".

**Kết quả (bảng đầy đủ: `experiments/results/summary.md`, mục "fixed-damping baseline"; dữ liệu `olmoe_fixed_results.jsonl`, `olmoe_fixed_seeds_results.jsonl`, `qwen7b_fixed_results.jsonl`).** Đếm trên 41 test case (mỗi lượt fixed so với CV / Stein+CV cùng cấu hình và seed):
- Fixed thắng CV: **20/41 (WT2), 14/41 (C4)**. Theo rel: 0.1 → 1/11 và 0/11; 0.3 → 5/11 và 4/11; **1.0 → 8/11 và 6/11**; 3.0 → 6/8 và 4/8.
- Fixed thắng Stein+CV: chỉ **5/41 (WT2), 4/41 (C4)**; fixed 1.0: 3/11 và 1/11.
- Fixed tốt nhất mỗi cấu hình (chọn **sau** khi xem perplexity test, nên có lợi thế không công bằng): thắng CV 10/11 (WT2), 8/11 (C4); thắng Stein+CV 3/11 (WT2), 2/11 (C4).
- Fixed 1.0 so với CV (WT2): OLMoE −0.70%…+0.05% (thắng 7/8), Qwen 3 bit @16 −1.36%, Qwen 3 bit @128 +0.26%, Qwen 4 bit @16 +0.37%.
- Qwen 3 bit @128: fixed 0.1/0.3/1.0 đều hữu hạn (8.137 / 8.074 / 8.072), chẩn đoán: không ma trận nào có Q không hữu hạn.

**So với dự đoán:**
1. OLMoE @16: "fixed 1.0 ≈ CV (chênh < 1%)" — **đúng 6/6** (chênh −0.70%…+0.05%, fixed 1.0 tốt hơn ở 5/6). "Fixed 3.0 có thể tốt hơn CV" — **đúng 5/6**. "Fixed 0.1 kém CV" — **đúng 6/6**.
2. "Không hằng số nào thắng CV ở mọi cấu hình (OLMoE @128 và Qwen)" — **đúng về hình thức** (fixed 0.3 thắng 4/5, fixed 1.0 thắng 3/5, không hằng số nào 5/5) nhưng **sai về tinh thần**: dự đoán ngầm là CV có lợi thế nhờ chọn damping theo từng ma trận; thực tế một hằng số ngang hoặc tốt hơn CV ở đa số cấu hình.
3. Qwen 3 bit @128 fixed ≥ 0.1 không phân kỳ — **đúng 3/3**.
4. Hệ quả: thông điệp cũ "CV là cách chọn không cần dò tay" **yếu đi nhiều**. Lợi ích end‑to‑end chủ yếu đến từ "damping lớn hơn nhiều so với 1%" (khớp Định lý 2), không phải từ tính thích nghi của CV. CV còn bị trần lưới 0.75 cắt (mục 5.5), trong khi tối ưu nằm quanh 1.0. **Phần còn lại có giá trị: Stein** — Stein+CV thắng cả fixed tốt nhất (chọn sau) ở 8/11 cấu hình trên WT2 (chênh tới −0.70%), và trên C4 fixed tốt nhất chỉ thắng Stein+CV ở 2/11. Hướng tiếp theo hợp lý: `stein_fixed` (Stein + damping 1.0, bỏ chi phí CV 2.5–3.5 giờ trên Qwen) — mục 8, hàng đợi 2.

## 6. Các lượt chạy còn dở (tại thời điểm viết)

| Kernel | Nội dung | Nơi kết quả sẽ được lưu |
|---|---|---|
| `qcal-qwen7b` (v2) | **ĐÃ XONG** sau 10.8 giờ: 7/9 lượt; `default` và `stein_cv` 4b per‑channel @16 bị bỏ (hết ngân sách giờ) | `experiments/results/kaggle/qwen7b_results.jsonl` (+ damping, progress log, stdout) |
| `qcal-olmoe-seeds` | **ĐÃ XONG** (24/24 lượt, không lỗi) | `experiments/results/kaggle/olmoe_seeds_results.jsonl` |
| `qcal-qwen7b-fp32` | **ĐÃ XONG** (16/12/2026, không lỗi) | `experiments/results/kaggle/qwen7b_fp32_results.jsonl`, `qwen7b_fp32_diag/`, `qwen7b_fp32_damping/`, progress/stdout log |
| `qcal-olmoe-fixed` | **ĐÃ XONG** (16/12/2026, không lỗi) | `experiments/results/kaggle/olmoe_fixed_results.jsonl` (+ damping, progress, stdout) |
| `qcal-olmoe-fixed-seeds` | **ĐÃ XONG** (16/12/2026, không lỗi) | `experiments/results/kaggle/olmoe_fixed_seeds_results.jsonl` (+ …) |
| `qcal-qwen7b-fixed` | **ĐÃ XONG** (16/12/2026, không lỗi) | `experiments/results/kaggle/qwen7b_fixed_results.jsonl` (+ damping, diag, progress, stdout) |
| `qcal-qwen7b-4bit` | **ĐÃ XONG** (15/12/2026, 2/2 lượt, không lỗi; kết quả ở mục 5.4) | `experiments/results/kaggle/qwen7b_4bit_results.jsonl`, `qwen7b_4bit_diag/`, `qwen7b_4bit_damping/`, progress/stdout log |

- (16/12/2026) Không còn kernel nào đang chạy cho hướng GPTQ. Hướng mới CASS‑Q ở nhánh `research/cassq-v1`.
- **Nếu phiên này kết thúc trước khi kernel xong:** kernel vẫn chạy trên Kaggle và output được giữ lại. Phiên mới cần người dùng cung cấp lại token của tài khoản đã chạy kernel đó (container mới không có token), rồi `export KAGGLE_API_TOKEN=...`, `kaggle kernels status <tài khoản>/qcal-qwen7b-fp32` (và `qcal-qwen7b-4bit`), tải output, chép vào `experiments/results/kaggle/` theo tên ở bảng trên (`results.jsonl` → `qwen7b_fp32_results.jsonl` / `qwen7b_4bit_results.jsonl`; `damping_*` → `qwen7b_fp32_damping/` …; `diag_*` → `qwen7b_fp32_diag/` …; `progress.log`, `<kernel>.log` → `*_progress.log`, `*_kernel_stdout.log`), chạy `summarize_results.py`, rồi so với dự đoán ở mục 5.4. Người dùng biết tài khoản nào chạy kernel nào.
- Lấy kết quả: `kaggle kernels output <tài khoản>/<kernel> -p DIR` (chỉ hoạt động sau khi kernel kết thúc; trong lúc chạy không lấy được log hay file).
- `summarize_results.py` gộp mọi file Qwen (`qwen7b_run1`, `qwen7b_results`, `qwen7b_4bit_results`, `qwen7b_fp32_results`) thành một bảng fp16 và một bảng fp32 riêng; NaN không bao giờ được in đậm là "tốt nhất". Nó cũng tự nhận `olmoe_seeds_results.jsonl`; hàm `kaggle_seeds()` in trung bình ± độ lệch chuẩn qua seed 0–2 và hiệu ghép cặp (1% − Stein+CV) theo từng seed (đã thử với dữ liệu giả).
- Ngân sách thời gian trong code là 11.3 giờ; lượt nào không kịp sẽ được ghi `SKIP (time budget)` vào progress log.

---

## 7. Hạ tầng: kinh nghiệm và lỗi đã gặp

### 7.1 Kaggle (CLI 2.2.5)
- Chọn tài khoản bằng `export KAGGLE_API_TOKEN=$(cat <file token>)`. `KAGGLE_CONFIG_DIR` **bị bỏ qua** (đã đẩy nhầm sang tài khoản mặc định một lần vì điều này).
- Lệnh: `kaggle kernels push -p DIR --accelerator NvidiaTeslaT4`, `status`, `output`, `logs`, `delete -y`. **Không có lệnh cancel**: huỷ = `delete` rồi `push` lại.
- Log và output chỉ xuất hiện sau khi kernel dừng. Script tự ghi `/kaggle/working/progress.log` để xem lại sau.
- Hàng đợi GPU có thể > 10 phút; quy tắc người dùng: huỷ và đẩy lại, hoặc đổi tài khoản. Đã xảy ra 5–6 lần.
- Image: torch 2.11.0+cu130, transformers 5.20.2, Python 3.13, 2× Tesla T4 (≈14.56 GiB mỗi GPU).
- Transformers 5.x, OLMoE: expert hợp nhất `OlmoeExperts` với `gate_up_proj` (E, 2I, H) dạng (out, in), tách theo chunk gate rồi up; `down_proj` (E, H, I); router `OlmoeTopKRouter` trả (router_logits, scores, indices).
- Thời gian: đánh giá perplexity ≈ 5 phút (OLMoE) và ≈ 21 phút (Qwen‑7B) mỗi lượt; nạp lại mô hình mỗi lượt.
- Qwen2.5‑7B: lượt CV đầu tiên của mỗi ngân sách tốn 165–203 phút (thống kê K fold cho `down_proj` d = 18944 phải đẩy sang RAM); cả kernel 9 lượt cần > 11.3 giờ ⇒ chia thành nhiều kernel nhỏ và dùng `rel_init` để nạp lại damping CV đã tính thay vì tính lại.
- fp32 toàn mô hình 7B (~30 GB) không vừa 2×T4 lẫn RAM máy chủ ⇒ chế độ `prec="fp32"` tính fp32 theo từng lớp (mục 5.4).
- Bộ theo dõi nền trong container bị giới hạn ≤ 2 giờ mỗi lần (`timeout` tối đa 7 200 000 ms) ⇒ với kernel 10–11 giờ phải bật lại `wait_done.sh` nhiều lần. Bốn tài khoản Kaggle đã được dùng song song, mỗi kernel dài một tài khoản (tên tài khoản cố ý không ghi trong repo); hạn mức GPU Kaggle là ~30 giờ/tuần/tài khoản.
- Công cụ: `experiments/kaggle/make_kernels.py OUTDIR KAGGLE_USER [job ...]` sinh thư mục kernel; `experiments/kaggle/tools/watch.sh` (đợi rời hàng đợi ≤10 phút) và `wait_done.sh` (đợi kernel dừng).

### 7.2 Lỗi đã gặp và cách sửa (log gốc trong `experiments/results/kaggle/failed_runs/`)
| Lỗi | Nguyên nhân | Sửa |
|---|---|---|
| `NameError: name 'null'` | JOB nhúng dạng JSON không phải Python | `JOB = json.loads(repr(json.dumps(job)))` |
| CUDA illegal memory access khi chạy RTN trên 2 GPU | copy trực tiếp GPU↔GPU | `mv()` đi vòng qua CPU; OLMoE dùng `single_gpu` |
| Illegal memory access trong `magma_spotrs_batched` | `cholesky_inverse` batched trên 16 expert × 2048² | `upper_chol_inv` lặp từng ma trận |
| OOM "Tried to allocate 1.34 GiB" (Qwen CV) | thống kê K fold cho `down_proj` $d=18944$ tốn 5.7 GB | với $d>8192$ chỉ giữ fold hiện tại trên GPU, đẩy fold đã xong sang RAM |
| `cholesky failed` (Qwen, 128 chuỗi) | activation không hữu hạn sau khi lượng tử hoá lớp 0–3 với GPTQ‑1% (đã xác nhận ở lượt 2: lớp 4–27 có 100% hàng không hữu hạn) | bỏ hàng không hữu hạn tránh được crash nhưng lượt đó vẫn ra NaN; **nguyên nhân gốc chưa chẩn đoán** (mục 5.3) |
| E3: các độ dốc giống hệt nhau | argmin bị lượng tử hoá theo lưới | nội suy parabol theo $\log\delta$ (`refined_argmin`) |

### 7.3 CPU cục bộ
- Lệnh nền mặc định bị dừng sau 30 phút; lượt e2e Granite cần 25–55 phút ⇒ phải đặt timeout dài (đã mất một lượt vì điều này).
- Mô hình và dữ liệu lưu trong scratchpad của phiên (mất khi container bị thu hồi). Dữ liệu WikiText‑2 cần `wt2_train.parquet`, `wt2_test.parquet`.

### 7.4 Kiểm thử
- `experiments/tests/tiny_pipeline_test.py`: GPTQ batched khớp bản tham chiếu tới 2.7e‑7 (per‑channel) và 7.3e‑7 (g128); `lemma1_risk` khớp công thức tường minh (tỉ số 1.0); chạy toàn pipeline trên cấu hình Qwen2/OLMoE tí hon.
- `experiments/tests/tiny_prec_test.py`: kiểm chế độ `prec="fp32"`, `diag` và `rel_init` trên Qwen2 tí hon (CPU): lớp đã lượng tử hoá được lưu bf16, mô hình gốc giữ fp16; perplexity fp16 và fp32 lệch < 2% (514.27/514.27 và 512.17/512.11); damping nạp sẵn được dùng (`src="cache"`) và cho perplexity trùng hệt lượt CV. Đạt. `tiny_pipeline_test.py` vẫn đạt sau thay đổi.
- `experiments/explorations/t1.py`…`t8.py`: các script thăm dò ban đầu cho Bổ đề 1, Định lý 1–4, minimax, Stein (đã được hợp nhất vào `experiments/synthetic_checks.py`; giữ lại để truy vết).

---

## 8. Hướng tiếp theo (xếp theo lợi ích / chi phí)

### 18/12/2026 · Sau V15

- [Schur 1.5B](../ideas/01-minimax-rotation/paired-docs/README.md) thắng 26/32 tài liệu, [RTN 0.5B](../ideas/01-minimax-rotation/transfer-rtn/README.md) thắng J 31/32 cửa sổ. Không cộng hai đơn vị mẫu. Ưu tiên đổi nguồn calibration, so cùng checkpoint với GPTQ chuẩn có clipping tốt và giữ riêng tài liệu xác nhận mới.
- [GPU](../ideas/01-minimax-rotation/decode-graph/README.md) đã có kết quả sinh thực trên 0.5B T4. Ưu tiên đường W3/W4 tối ưu cùng backend và KV dài. [GEMV](../ideas/01-minimax-rotation/real-gemv/README.md) dùng tải công khai trên Kaggle.
- [M15](../ideas/01-minimax-rotation/many-rows/README.md) và [B15](../ideas/01-minimax-rotation/fixed-bank/README.md) cần phản biện cận dưới ở d=3, đối chiếu tiền lệ và xử lý r hữu hạn. Không suy từ định lý trên cầu sang W3 affine. Giữ mở d=2,K=2.
- [Audit](../experiments/audit15.py) · [metadata](../experiments/results/angular/schur/manifest15.json). Giữ log tiêu cực và dương ở cùng thư mục. Chưa đóng hướng nghiên cứu.

### 18/12/2026 · Sau V14

- [PPL dài](../ideas/01-minimax-rotation/long-ppl/README.md) R14 thắng J 3/3 miền với [ID chung](../ideas/01-minimax-rotation/shared-pack/README.md) và [offset scale](../ideas/01-minimax-rotation/scale-window/README.md). Kiểm thêm tài liệu độc lập vì nửa cuối WikiText-2 đổi dấu.
- [Plane](../ideas/01-minimax-rotation/gpu-plane/README.md) cải thiện so Graph nhưng [tile](../ideas/01-minimax-rotation/gpu-tile/README.md) và [ghép projection](../ideas/01-minimax-rotation/gpu-fused/README.md) chưa thắng dense. Ưu tiên profiler trên payload thật.
- [Minimax nhiều chiều](../ideas/01-minimax-rotation/dimension-box/README.md) cần phản biện cận dưới, tiền lệ và trường hợp r nhỏ hơn d.
- [Kiểm toán](../experiments/audit14.py) và [metadata](../experiments/results/angular/schur/v14_manifest.json). Giữ nguyên nguồn thực thi để kiểm hash, gồm biến acts không dùng trong long14 và biến vòng lặp t cục bộ trong kernel tile.

### 18/12/2026 · Sau V13

- [Toàn mô hình](../ideas/01-minimax-rotation/full-scale/README.md) đã đo NLL và sinh greedy trên CPU. R thắng J trên 12/12 cửa sổ ngắn Qwen2.5-1.5B, nhưng thua FP. Mở rộng bằng văn bản dài tách tài liệu và J lưu ID chung. Không lặp cell cũ.
- [Kaggle T4](../ideas/01-minimax-rotation/gpu-gemv/README.md) đã đo riêng GEMV, Graph chỉ thắng dense 1/6. Chưa có tốc độ toàn mô hình GPU.
- [Cặp có trọng số](../ideas/01-minimax-rotation/weighted-pair/README.md), [toàn hộp](../ideas/01-minimax-rotation/full-box/README.md) và [danh sách tất định](../ideas/01-minimax-rotation/phase-list/README.md) đã kiểm số. Ưu tiên tìm tiền lệ về tập hiệu góc và cận dưới kích thước danh sách. Chưa có phản biện chuyên gia bên ngoài.
- [Kiểm toán](../experiments/full_audit.py) và [metadata](../experiments/results/angular/schur/v13_manifest.json). Hai file qm13_cpu và qm13_gpu đã sắp xếp import sau chạy, hash khi gửi và khi lưu được tách riêng.

### 18/12/2026 · Sau V12

[Qwen2.5-1.5B](../ideas/01-minimax-rotation/scale-transfer/README.md) đã kiểm ở cấp projection, [GEMV](../ideas/01-minimax-rotation/packed-gemv/README.md) đã đo CPU trên các payload nhỏ, [cặp hai chiều](../ideas/01-minimax-rotation/pair-circle/README.md) đã kiểm trên Kaggle. Ưu tiên tiếp theo là PPL toàn mô hình lớn, throughput và đối chiếu chuyên gia về công thức đóng. Không lặp cell đã có.


### 18/12/2026 · Hàng đợi Minimax Rotation

[V9](../ideas/01-minimax-rotation/schur-bank/README.md) và [V9.1](../ideas/01-minimax-rotation/row-regret/README.md) dùng chung ngân hàng trọng số. Tách theo checkpoint và lớp, chấm từng payload một lần. Dùng metadata và số đã lưu trước khi mở cell mới. Đã hoàn tất V9–V9.3 và kiểm V10. [V11](../ideas/01-minimax-rotation/tile-budget/README.md) vào hàng đợi cho lượt tiếp theo. Chạy đồng thời kiểm tối ưu tile và kiểm thứ tự bit. Khi xác nhận cần checkpoint lớn hơn, giữ matched byte, đo cả thời gian suy luận. Quy tắc 27 áp dụng toàn repo.


### Cập nhật mới nhất · 17/12/2026 · V3.2

Đọc [V3](QuantizeMath_V3.md), [audit T2](rotation_proof_audit.md), [quy tắc 21–24](RULES.md) và [số đã đối chiếu](../experiments/results/rotation3/summary.txt). Nhánh hiện hành là `research/minimax-rotation-feedback`. Không chạy lại các benchmark đã có số hợp lệ. Hàng đợi mới ưu tiên cùng ngân sách byte giữa matched và block16, Procrustes khối hẹp có tối ưu theo metric, model và corpus chưa dùng. Các ghi chép bên dưới là lịch sử. Không áp cổng dừng của V1 cho thiết kế khác hoặc coi V3 như một định lý cho ridge.

### 17/12/2026 · Học phép quay từ calibration

Xem [bản nghiên cứu](QuantizeMath_Research.md) và [đặc tả thực thi](Research_Execution_Specification.md). Ưu tiên kiểm độc lập T2 và đối chiếu các định lý ước lượng shape. Conjecture 1 có lời giải dựa vào Dicker §8.2 và Baranchik khi d ≥ 4, xem T5, không tuyên bố là kết quả thống kê mới. Không dùng định lý đó cho ridge. Trạng thái thử nghiệm mới ở `experiments/results/rotation/audit.txt`. Cả kết quả âm được giữ. Chưa mở GPU cho rotation do không qua G4. Nếu mở Stein, xử lý khác biệt CPU/GPU khi n ≤ p và chạy S20 trước. Danh sách bên dưới là hàng đợi cũ.

### Hàng đợi chạy đồng loạt (lần chạy tiếp theo chạy tất cả cùng lúc, không cần hỏi; theo `docs/RULES.md`)

**Hướng 1, sau V7.2.** Ưu tiên phản biện độc lập lower bound Dirichlet và construction P3, cùng phép chuyển regret P4. Kiểm prior art GMD với finite-rate side information. So với mã pivot tối ưu địa chỉ ở vùng B nhỏ. Trên mô hình lớn, khóa so sánh G32 với spatial sign và Tyler2, giữ nguyên baseline GPTQ, thêm split mới. Đánh giá riêng mô hình có rotation thực sự trong payload trước khi liên hệ định lý P với PPL. Đọc [giao thức](ANGULAR_REPRO.md).


**Hướng 1, sau V5.2.** Xem [đặc tả](BOUNDED_RESULTS.md). Ưu tiên phản biện độc lập phép cắt prior B3, đối chiếu DRQ và thử chọn mã theo chứng chỉ toàn ma trận trước nominal trên checkpoint khác. Chỉ chạy các cell mới. Phân biệt chứng chỉ tại tâm với coverage trên target thật.

Thứ tự ưu tiên; mỗi mục ghi job cần thêm vào `make_kernels.py`. Bỏ mục nào đã có kết quả trong repo.
1. **CV với lưới mở rộng** rel ∈ {…, 1, 3, 10} (ưu tiên cao hơn sau 5.6: tối ưu ≈ 1.0 nằm trên trần 0.75) (thêm tham số `rels` cho job; hiện `RELS` cố định trong `qcal_e2e_gpu.py`) trên OLMoE @16 (3 seed) và Qwen @16. Lý do: 5.5 (kẹt trần).
2. **Stein + damping cố định 1.0** (method mới `stein_fixed`) — **ưu tiên số 1 sau 5.6**: Stein là thành phần duy nhất còn thắng fixed tốt nhất (8/11 WT2); bỏ chi phí CV.
3. **Ablation `down_proj` của Qwen**: damping 1% cho mọi ma trận trừ `down_proj` dùng damping CV (hoặc ngược lại).
4. **Damping theo công thức** rel = c·d/n (c ∈ {1, 3}) và rel = θ*/n (Định lý 4, θ* ước lượng từ dữ liệu): một quy tắc đóng không cần CV.
5. **Ngân sách trung gian** 32, 64 chuỗi trên OLMoE (3 seed): vẽ lợi ích theo n.
6. **Seed 1–2 cho Qwen @16** (CV, Stein+CV, GPTQ‑1%).
7. **Luật căn bậc hai MoE** (Hệ quả 6) end‑to‑end: calibration cân bằng expert so với n_e ∝ √(π_e K_e).
8. Chẩn đoán fp32 đã xác nhận lỗi số fp16 ở GPTQ‑1% (mục 5.4): thêm một lượt bf16 (chuẩn thực tế của nhiều pipeline) để biết vấn đề có xuất hiện ngoài fp16 không.
9. Damping cố định 1.0 + 3 seed Qwen và Granite CPU (xem bảng 5.6 có đúng ngoài OLMoE/Qwen seed 0 không).
10. Mô hình khác: Llama‑3‑8B (cần chấp nhận license trên HF — hỏi người dùng), Qwen1.5‑MoE / Mixtral (cần GPU lớn hơn; xem mục 12 về RTX PRO 6000).

### A. Thực nghiệm (rẻ, làm ngay)
1. ~~Gộp seed OLMoE~~ **đã xong** (mục 5.2b). Việc tiếp: thêm seed (≥5) và một ngân sách trung gian (32, 64 chuỗi) để vẽ đường lợi ích theo $n$ và so với dự báo $\Theta(n^{-2})$ của Định lý 4.
2. **Qwen2.5‑7B:** (a) chẩn đoán lượt GPTQ‑1% phân kỳ ở 128 chuỗi — **đang chạy** (`qcal-qwen7b-fp32`, mục 5.4); (b) 2 lượt 4 bit bị bỏ — **đã xong** (mục 5.4); (c) ablation chỉ đổi damping của `down_proj`; (d) thêm seed 1–2 cho cấu hình 16 chuỗi.
2b. **Ưu tiên cao nhất cho bài báo (mới, mục 5.5):** baseline **damping cố định lớn** (rel ∈ {0.1, 0.3, 1.0} cho mọi ma trận) và **mở rộng lưới CV** lên 3, 10 trên OLMoE và Qwen @16 chuỗi. Rẻ (dùng lại `make_kernels.py`, mỗi lượt ~10 phút trên OLMoE). Đây là câu hỏi reviewer chắc chắn sẽ hỏi.
3. **Kiểm giả thuyết B của kết quả âm Granite@64:** chọn damping theo *sai số đầu ra của khối* (block output) hoặc theo perplexity trên một tập calibration giữ lại, thay vì sai số tái tạo từng lớp; hoặc chạy GPTQ tuần tự với đầu vào đã lượng tử hoá (như pipeline GPU) cho CV. Nếu khác biệt biến mất ⇒ hạn chế là "CV theo lớp" chứ không phải lý thuyết.
4. **Granite 4 bit, 8 chuỗi, fold theo chuỗi** (ô còn thiếu trong bảng 5.1).
5. **Kiểm luật căn bậc hai (Hệ quả 6)** end‑to‑end: cùng tổng số token, so (a) calibration tự nhiên, (b) cân bằng expert, (c) $n_e\propto\sqrt{\pi_eK_e}$. Đây là dự đoán *mới* chưa được kiểm, có giá trị cho bài.
6. **Ước lượng $n_{\rm eff}$** từ tự tương quan token rồi kiểm lại E3 với $\theta^\star/n_{\rm eff}$; nếu hằng số lệch 2–4× biến mất thì đó là bằng chứng mạnh cho Định lý 4.
7. **Hadamard thật** (QuIP#/QuaRot) trước GPTQ: kiểm Định lý 3 và trần Hệ quả 3.2 với phép quay có cấu trúc thay vì Haar mô phỏng.
8. Mở rộng: Llama‑3‑8B, một MoE lớn (Qwen‑MoE/Mixtral), 2 bit, act‑order, ngân sách 32–1024 chuỗi; so với AWQ/QuIP#/OmniQuant nếu muốn benchmark.

### B. Lý thuyết (đắt nhưng quyết định tính mới)
1. **Chứng minh Conjecture 1** (Stein‑GPTQ trội vô điều kiện). Hướng: Baranchik với thiết kế ngẫu nhiên, dùng tính độc lập giữa các bước (Bổ đề 2) để tách rủi ro theo bước.
2. **Viết đầy đủ chứng minh Định lý 4(d)** (hiện là phác thảo).
3. **Mở rộng elliptic/phụ thuộc** của Định lý 1: thay $\frac{n-1}{n-1-p}$ bằng $\mathbb E\operatorname{tr}(\Sigma\hat H^{-1})$ tính qua phân phối bán kính (biến đổi tự do); mục tiêu giải thích sàn down_proj (E2). Với phụ thuộc theo chuỗi: mô hình khối (block‑exchangeable) ⇒ $n_{\rm eff}$.
4. **Định lý cho CV theo nhóm (sequence‑fold)**: tại sao fold theo token chọn damping quá nhỏ — có thể chứng minh độ chệch của CV token‑fold dưới mô hình phụ thuộc khối. Kết quả 5.1 (105 so với 209) là bằng chứng thực nghiệm mạnh cho điều này.
5. Lý thuyết cho act‑order (thứ tự phụ thuộc dữ liệu) và lan truyền sai số giữa các lớp (giả thuyết B).

### C. Viết bài
- Định vị: lý thuyết thống kê chính xác của calibration; CV damping ghi công [ChenYeh]; đóng góp chính là Định lý 1–4, Mệnh đề 5, Hệ quả 6 và các kiểm chứng.
- Nếu không làm được B1–B3: TMLR/JMLR hoặc workshop lý thuyết hợp hơn main track.
- Phải báo cáo kết quả âm Granite@64 và giới hạn down_proj; reviewer sẽ hỏi.

---

## 9. Câu hỏi mở và điểm cần một phiên khác đánh giá
1. Tính mới còn đứng không? Hãy tìm lại: "GPTQ damping minimax", "OBS calibration finite-sample", "Stein shrinkage quantization", "free probability GPTQ", "S-transform quantization", "MoE calibration allocation square root", và kiểm các bản cập nhật của [ChenYeh], [GeorgeSaab], [Keung].
2. Kết quả âm Granite@64 có làm yếu câu chuyện không, hay chỉ là giới hạn của tiêu chí theo lớp?
3. Ở 128 chuỗi, lợi ích có ý nghĩa thống kê không (chờ seed)?
4. Hằng số $\theta^\star$ lệch 2–4×: lỗi của lý thuyết hay của giả thiết i.i.d.?
5. Có nên đổi trọng tâm bài sang "khi nào GPTQ thua RTN" (Định lý 2 + E6) vì đây là thông điệp thực hành rõ nhất?
6. Lượt GPTQ‑1% phân kỳ của Qwen (128 chuỗi) là vấn đề số học (fp16) hay thuật toán? Câu trả lời quyết định có được dùng nó làm luận cứ cho damping lớn hay không (mục 5.4).
7. Lợi ích trên Qwen lớn hơn OLMoE mặc dù dense có $n/d$ lớn hơn: có phải vì `down_proj` rộng ($d=18944$) hay vì kênh activation cực lớn của Qwen2.5? Cần ablation.
8. CV kẹt ở trần lưới với 97–98% ma trận OLMoE @16 chuỗi (mục 5.5): CV có thật sự cần thiết, hay một hằng số damping lớn là đủ? Trả lời câu này quyết định đóng góp thực hành của bài.

---

## 10. Bản đồ file

| Đường dẫn | Nội dung |
|---|---|
| `docs/RESEARCH.md` | Báo cáo đầy đủ Part I–IX |
| `docs/HANDOFF.md` | Tài liệu này |
| `qcalib/core.py`, `qcalib/torch_ops.py` | Thư viện: GPTQ, pivots, dự báo Bổ đề 1, profile S‑transform, CV damping (`cv_choose`, có `groups=` cho fold theo chuỗi), Stein |
| `experiments/synthetic_checks.py` | S1–S8 (kết quả: `results/synthetic_checks_output.txt`) |
| `experiments/theory_numbers.py` | Các hằng số lý thuyết (`results/theory_numbers.txt`) |
| `experiments/collect_activations.py` | Thu activation Granite (lớp 4, 12, 20) |
| `experiments/layerwise_validation.py` | E1, E2, E2b, E5a (`results/expA.json`, `expB.json`) |
| `experiments/damping_scaling.py` | E3 (`results/damping_scaling.json`) |
| `experiments/stein_real.py` | E4 (`results/stein_real.json`) |
| `experiments/e2e_moe_ppl.py` | E5b CPU (`results/e2e.jsonl`; `--method cv_seq` = fold theo chuỗi) |
| `experiments/kaggle/qcal_e2e_gpu.py` | Pipeline GPU tự chứa (OLMoE, Qwen); hỗ trợ `seed` theo từng lượt |
| `experiments/kaggle/make_kernels.py` | Sinh kernel Kaggle cho các job |
| `experiments/kaggle/tools/` | Script theo dõi hàng đợi / chờ kernel |
| `experiments/results/kaggle/` | Kết quả GPU, log, damping; `failed_runs/` = log các lượt lỗi |
| `experiments/summarize_results.py` | Sinh `results/summary.md` |
| `experiments/tests/tiny_pipeline_test.py` | Kiểm thử đúng đắn cho pipeline GPU |
| `experiments/analyze_cv_damping.py`, `experiments/results/cv_damping_analysis.txt` | Phân tích damping CV đã chọn: tỉ lệ ở trần lưới, rel/(d/n), số mũ theo n (mục 5.5) |
| `docs/RULES.md` | Quy tắc làm việc do người dùng đặt (đọc trước tiên) |
| `experiments/kaggle/tools/progress.sh` | Một dòng thanh tiến độ % (ước lượng theo thời gian) cho các kernel đang chạy |
| `experiments/tests/tiny_prec_test.py` | Kiểm thử chế độ fp32 / chẩn đoán / nạp damping của pipeline GPU |
| `experiments/explorations/` | Script thăm dò ban đầu |
| `experiments/download_data.sh`, `experiments/requirements.txt` | Tải dữ liệu/mô hình; phiên bản môi trường |
| `experiments/kaggle/smoke_test.py` | Kernel thăm dò môi trường Kaggle |
| `experiments/results/kaggle/olmoe_kernel_stdout.log`, `qwen7b_run1_*` | Log đầy đủ lượt OLMoE thành công; damping và tiến độ lượt Qwen đầu |
| `experiments/results/kaggle/qwen7b_results.jsonl`, `qwen7b_damping/`, `qwen7b_progress.log`, `qwen7b_kernel_stdout.log` | Lượt Qwen2.5‑7B thứ hai (7 lượt, gồm lượt GPTQ‑1% phân kỳ) |
| `experiments/cpu_queues/` | Thứ tự chạy CPU thực tế (đường dẫn thay bằng `$REPO`, `$SCRATCH`) |
| `experiments/results/logs/` | Log các lượt chạy CPU (thu activation, E1–E4, e2e) |

---

## 11. Nhật ký tìm prior art (đầy đủ, theo thứ tự)

**11 truy vấn web:**
1. GPTQ calibration overfitting theory sample size random matrix damping optimal
2. Mixture-of-Experts post-training quantization calibration tokens per expert GPTQ imbalance 2025
3. Cholesky decomposition diagonal profile unitarily invariant random matrix S-transform free compression Schur complement
4. "Calibration Leakage" layer-wise quantization benchmark fewer calibration rows than input channels GPTQ
5. out-of-sample variance global minimum variance portfolio sample covariance exact (n-1)/(n-p-1) Kan Zhou ridge shrinkage
6. GPTQ OBS layer-wise reconstruction generalization error calibration samples theoretical analysis Hessian estimation arXiv 2025 2026
7. "GPTQ" ridge regression out-of-sample risk calibration "degrees of freedom" OR "leave-one-out" quantization Hessian damping theory
8. Gorin Sun "Gaussian fluctuations for products of random matrices" journal Cholesky S-transform
9. Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization MR-GPTQ arXiv
10. GPTAQ asymmetric calibration finetuning-free quantization ICML 2025 arXiv 2504.02692
11. Baranchik 1973 inadmissibility of maximum likelihood estimators in some multiple regression problems with three or more independent variables random design R^2 shrinkage

**Tài liệu đã đọc toàn văn hoặc phần chính** (bản PDF không đưa vào repo vì bản quyền; chỉ trích dẫn):
- [ChenYeh] Zenodo record 24281200 (PDF, toàn văn, qua subagent + pdftotext).
- [GeorgeSaab] arXiv:2609.31560 (định lý chính).
- [Keung] arXiv:2610.18139 (abstract, mở đầu).
- [Bar73] Baranchik, Ann. Statist. 1(2), 1973, doi:10.1214/aos/1176342368.
- [AVELIN] báo cáo kỹ thuật (trang web), đọc qua subagent "Fetch closest prior-art pages".
- Cùng subagent đó (14/12/2026) còn đọc trang abstract của hai bài; chỉ GLoRA từng được ghi, MaCa bị sót và được bổ sung ở lượt rà ngày 16/12/2026:
  - [GLoRA] arXiv:2606.01412 (Zhang & Saab, 05/2026), GPTQ + low-rank: thay ‖X‖_F² bằng phần dư hạng r. Không bàn in-sample/out-of-sample.
  - [MaCa] arXiv:2602.07465, *On the Importance of a Multi-Scale Calibration for Quantization* (Son, Seong, Kim, Jang, Jeon; ICASSP 2026). Hessian "length-aware" ghép nhiều độ dài chuỗi, coi mỗi chuỗi là một mẫu độc lập; thử trên Qwen3, Gemma3, LLaMA3. Abstract không bàn in-sample/out-of-sample, damping hay n/d, nên **không trùng** Định lý 1–4. Chỉ liên quan gián tiếp tới ý "đơn vị calibration độc lập" của [ChenYeh]. Chưa đọc toàn văn.

**Mối liên hệ cần lưu ý cho phiên sau:** hệ số $\frac{n-1}{n-1-p}$ của Định lý 1 cùng họ với công thức phương sai ngoài mẫu của danh mục minimum‑variance (Kan–Zhou) — truy vấn 5 được dùng để kiểm điều này; reviewer có thể chỉ ra mối liên hệ, nên trích dẫn khi viết bài.

---

## 12. Môi trường, dữ liệu và những gì *cố ý* không đưa vào repo

- Phiên bản: `experiments/requirements.txt` (CPU cục bộ: Python 3.13.18, torch 2.15.0+cpu, transformers 5.27.1, 4 vCPU, 15 GB RAM). Kaggle: torch 2.11.0+cu130, transformers 5.20.2.
- Tải dữ liệu/mô hình: `experiments/download_data.sh WORKDIR` (đúng lệnh đã dùng). Pipeline GPU tự tải C4 và WikiText‑2 trên Kaggle.
- **Không đưa vào repo (có lý do):**
  - activation thu được (≈ 579 MB) và cache mô hình (≈ 6.1 GB): tái tạo bằng `collect_activations.py` / `download_data.sh`;
  - PDF của các preprint: bản quyền;
  - token Kaggle/HF và tên tài khoản: bảo mật;
  - thư mục kernel sinh ra cho từng tài khoản: tái tạo bằng `make_kernels.py`.
- **Kernel có sẵn trong một tài khoản Kaggle (dự án khác của người dùng)** đã được kéo về để học cách dùng hạ tầng: một "asset kernel" CPU có internet tải trọng số mô hình thành file thật, công khai để mọi tài khoản mount qua `kernel_sources`, phục vụ các kernel GPU **RTX PRO 6000 không có internet** (cấp qua competition grant). Không dùng trong dự án này và không đưa vào repo (là dự án khác, metadata chứa tên tài khoản). **Gợi ý cho phiên sau:** nếu tài khoản còn quyền RTX PRO 6000 (96 GB), có thể chạy Qwen‑7B fp32 toàn mô hình hoặc mô hình lớn hơn theo cách asset kernel đó; cần xác minh lại quyền truy cập.
- **Đã chuẩn bị nhưng chưa dùng:** Qwen2.5‑0.5B (dense) được tải cho một kiểm tra theo lớp trên mô hình dense; `collect_activations.py --model qwen` hỗ trợ nhưng chưa chạy. Việc này nằm trong danh sách tiếp theo (dense nhỏ, rẻ, chạy CPU được).
- **Kernel tham khảo trong tài khoản Kaggle của người dùng** (đọc để học cách dùng, không phải của phiên này): có mẫu "asset kernel" chạy CPU có internet để tải sẵn trọng số thành file, rồi các kernel GPU offline (GPU RTX PRO 6000 theo grant cuộc thi, không có internet) gắn nó qua `kernel_sources`. Phiên này không dùng cách đó vì T4 thường có internet; nếu cần GPU mạnh hơn, đây là đường đi.
- Kernel thăm dò môi trường: `experiments/kaggle/smoke_test.py` (bị xoá khi kẹt hàng đợi, không có output).

## 13. Kiểm toán tính đầy đủ (đã làm khi viết tài liệu này)

- Liệt kê mọi lệnh và file của phiên từ lịch sử công cụ (235 lệnh shell, 15 lần ghi file, 11 truy vấn web, 2 subagent), đối chiếu với repo; mọi mục còn lại đã được đưa vào hoặc ghi lý do ở mục 12.
- Mọi cặp perplexity OLMoE trong `RESEARCH.md`, `HANDOFF.md`, `README.md` khớp `olmoe_results.jsonl`; mọi số Granite khớp `e2e.jsonl`.
- `summary.md` khớp đầu ra hiện tại của `summarize_results.py`.
- Chạy lại `synthetic_checks.py`: đầu ra **giống hệt** `results/synthetic_checks_output.txt`.
- `tests/tiny_pipeline_test.py`: đạt (GPTQ khớp tham chiếu 2.7e‑7 / 7.3e‑7; Bổ đề 1 tỉ số 1.0; pipeline chạy đủ phương pháp).
- Mọi file Python biên dịch được; mọi script shell qua `bash -n`; `make_kernels.py` sinh đủ 3 job (15, 9, 24 lượt).
- OLMoE seed 1–2 và Qwen2.5‑7B (kernel 2) đã xong và đã cập nhật (Qwen: 2 lượt bị bỏ vì hết giờ, ghi ở mục 5.3 và 6).
- **Lần kiểm 15/12/2026 (sau kết quả Qwen):** mọi số Qwen trong `RESEARCH.md`, `HANDOFF.md`, `README.md` khớp `qwen7b_results.jsonl`/`qwen7b_run1.jsonl`; các tỉ lệ 36%/32%/30% tính lại từ JSON; số lớp `down_proj` ở 0.75 (25/28) tính lại từ file damping. Phát hiện và sửa một mô tả sai ("các ma trận khác 0.0008–0.075"). Rà file damping phát hiện thêm **hiện tượng kẹt ở trần lưới** (mục 5.5), trước đó chưa được ghi ở đâu. `tiny_prec_test.py` và `tiny_pipeline_test.py` đạt; `make_kernels.py` sinh đúng 4 và 2 lượt cho hai kernel mới; quét token và tên tài khoản: sạch.
- `qcal-qwen7b-4bit` đã xong và đã cập nhật (mục 5.4).
- **Lần kiểm 16/12/2026:** 4 kernel `qcal-qwen7b-fp32`, `qcal-olmoe-fixed`, `qcal-olmoe-fixed-seeds`, `qcal-qwen7b-fixed` xong (4 + 16 + 16 + 9 lượt, không SKIP/OOM/lỗi trong progress log); số đếm 41 test case ở 5.6 tính lại bằng script từ JSON; quét tên tài khoản trong log tải về: sạch.
- **Quy trình kiểm cơ học (dùng lại được, lần chạy 15/12/2026):**
  1. Mọi số thập phân 3–4 chữ số trong `RESEARCH.md`, `HANDOFF.md`, `README.md` được đối chiếu tự động với mọi số trong `experiments/results/**` (làm tròn 1–4 chữ số): **không có số nào lệch** (chỉ còn hai DOI 10.5281, 10.1214).
  2. Mọi file trong git (trừ thư mục damping và failed_runs) được kiểm là có tên trong `HANDOFF.md`/`README.md`/`RESEARCH.md`: chỉ `.gitignore` không được nhắc (không cần).
  3. Mọi file trong scratchpad được đối chiếu: các log/kết quả đều có bản trong repo; phần không đưa lên đã ghi lý do ở mục 12 (activation, cache mô hình, PDF prior art, kernel của dự án khác, thư mục kernel sinh tự động có tên tài khoản, file dữ liệu giả dùng thử `summarize_results.py`).
  4. Quét token và tên tài khoản: sạch.
