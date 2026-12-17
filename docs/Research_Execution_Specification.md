# Research Execution Specification · QuantizeMath

**Bản 1.1 · 17/12/2026 · dùng cùng `QuantizeMath_Research.md`**
Nhánh đích `claude/gptq-calibration-minimax-free-probability`. Base `d84d8ab6fa4ba1a7c6be8a641f9fc97b93d50084`. Mục tiêu chính là kiểm chứng định lý minimax khi cùng mẫu được dùng cho rotation và feedback. Ưu tiên bài lý thuyết. Không thay thế baseline mặc định của repo.

## 0 · Bàn giao và quyết định hiện hành

| Cổng | Trạng thái trước khi chuyển Agent | Hành động |
|---|---|---|
| G0 · Tái lập số cũ | PASS | Kiểm JSON đã có. Không chạy lại Kaggle. |
| G1 · Chứng minh | NOT YET | Có bản chứng minh L1–L3, T1–T6 và T3b. Kiểm lại độc lập cận dưới và prior art. |
| G2 · Mã CPU | PASS cho các ca đã liệt kê | Chạy audit trước. Chỉ tạo lại đầu ra khi kiểm độc lập hoặc đổi mã. |
| G3 · Dự đoán cơ chế | PASS trong mô hình và pilot hẹp | 32/32 phép so trung bình. Thắng plug-in nhỏ 18/18 ở một lớp. |
| G4 · Thay GPTQ thực tế | Không đạt ngưỡng, dừng nhánh triển khai v1 | 0/18 so baseline mạnh. V2 exploratory chỉ 1/18 khi dùng bản đối xứng so fixed1. |
| G5 · Paper | NOT YET | Không mở rộng GPU. Ưu tiên kiểm tính mới. Đã kiểm tương quan hàng Gaussian trong §7. |

**Chỉ thị cho Agent.** Đọc Part III–IV trước. Đầu ra làm tiếp là `docs/rotation_proof_audit.md`, `docs/rotation_novelty.md` và `experiments/results/rotation_next/` ở đường dẫn mới, giữ dữ liệu gốc. Không đổi seed, chia tập, đơn vị so sánh, ngưỡng hay ưu tiên sau khi xem kết quả. Nếu sửa lỗi thì lưu dữ liệu cũ, tạo version khác, ghi diff, lý do và dự đoán trước khi chạy lại. Mỗi claim lưu đường dẫn nguồn, key hoặc lệnh, giá trị và mẫu số. Không điền số dự kiến vào bảng thực nghiệm.

## 1 · Hợp đồng toán học

**Chuẩn chỉ số.** Mọi ma trận thực. $X:[n,d]$, $W:[m,d]$, $Y:[N,d]$ là activation đánh giá. $S=X^\top X$, không center, không intercept. Partition là danh sách chiều nguyên dương, tổng $d$, theo thứ tự tăng của cột, chốt trước X. Khối $(a,b)$ bắt đầu ở chỉ số Python $a$, rộng $b$. $j=1,\ldots,b$ trong công thức. Lượng tử từ $d-1$ về 0 trong Python. **Khối cuối trong danh sách được lượng tử đầu tiên.** R block diagonal. C lower unit, không reset feedback tại ranh giới khối.

**Nhánh exact.** Gaussian iid, $\Sigma\succ0$ bất kỳ, loss một hàng $\|CR\,\mathrm{chol}(\Sigma)\|_F^2$ sau bỏ hệ số $\Delta^2/12$, chuẩn hóa cùng oracle. Lưới vô hạn, dither trừ độc lập, không clipping, bước không phụ thuộc R, không ridge. Với $d>1$ và $n\le d$, `risk` trả vô hạn, cấm tự cộng jitter hoặc đổi $n$ sang $n_{\rm eff}$. Với $d=1$ risk bằng 1. Nếu input không SPD dừng trước khi dựng factor. Dữ liệu lặp hoặc dựa trên token, ridge, FP16, scale theo max và deterministic rounding luôn gắn nhãn ngoài mô hình.

**Đại lượng cốt lõi.** Với $m_0=n-a,\ z=m_0+2/b$, $L=\mathrm{chol}(S)$ lower,
$$
h_j=\frac{n-1}{m_0-1}\frac{z-1}{(z-j)(z-j-1)},\qquad
c=2\prod_{k=m_0-b+1}^{m_0}\frac{\Gamma(k/2+1/b)}{\Gamma(k/2)}.
$$
Đặt $\mathrm{GM}(v)=\exp(\mathrm{mean}(\log v))$. Hệ số trên **metric** là $\mathrm{GM}(h)/h_j$, trên **factor** là căn của nó. $\kappa=c\,\mathrm{GM}(h)$, $\pi=c\,\mathrm{mean}(h)$. $T=\mathrm{chol}(\Sigma)$ chỉ có trong evaluator. Trọng số khối tỷ lệ $b\,\mathrm{GM}(\mathrm{diag}(T)_J)^2$. Rủi ro theo một covariance là trung bình có trọng số. Minimax là max các $\kappa$, không lấy max các loss quan sát. Không so hai partition chỉ bằng tỷ số đã chuẩn hóa.

## 2 · Danh sách chứng minh bắt buộc

Mọi mục cần có giả thiết, kiểm kích thước, xác định loại kỳ vọng, từng phép biến đổi và trường hợp biên. Đọc chứng minh ứng viên ở Part IV. Lập bảng `id | status | independent derivation | break case | citation | reviewer note`. **PASS toán** chỉ khi đủ chuỗi suy luận. Test số không thay chứng minh.

| ID | Kết luận cần tái chứng minh | Điều kiện đóng và lỗi buộc dừng |
|---|---|---|
| L1 | $\epsilon CR$ và oracle $\sum b g_J(T)$ | Chứng minh dither có điều kiện, GMD từng khối kể cả singular values lặp, AM–GM, khả đạt bằng $D(T)T^{-1}$. Dừng nếu chỉ dựng được C block diagonal. |
| L2 | $L=TA$, $H=D(L)^{-1}BL$ và phân rã loss | QR có đường chéo dương, auxiliary Q độc lập. Kiểm từng mẫu. Dừng nếu dùng $H\perp A$ cho quyết định thích nghi. |
| L3 | $\mathbb E g_J(A)=c$ và moment có trọng số $c h_j$ | Chỉ tilt các hàng J thêm $2/b$ bậc tự do. Chứng minh dấu triệt cross terms, truy hồi từng hàng, phân kỳ khi bậc $\le2$. |
| T1 | Risk cố định và trội plug-in | Dùng AM–GM trên singular values có trọng số. Singleton bằng nhau, mọi khối rộng hơn 1 trội ngặt về kỳ vọng. Chưa được suy ra minimax ở bước này. |
| T2 | $\inf\sup=\max_J\kappa_J$ nếu $n>d$, vô hạn nếu $n\le d,\ d>1$ | Tách auxiliary. Viết rõ prior cho U, log-diagonal. Kiểm Jacobian bằng 1, hộp trong chung cho mọi A compact, $\inf\omega\to1$, Tonelli, thứ tự giới hạn, cả hai cách phân kỳ tại $n=d$. Chứng minh cả randomized estimator. Nếu chỉ đạt cận trong nhóm equivariant thì gỡ chữ minimax toàn cục. |
| T3 | $n=d+1$, full cho $\kappa\to e,\ \pi/d^2\to1/(2e)$ | Chứng minh sai số log bằng $O(\log d/d)$, xử lý riêng hạng $2/d$. Khối cuối $b$ cố định có cận $(d/b)\kappa_{\rm full}(b+1,b)$. |
| T3b | Moment bậc $s$ hữu hạn iff $n-d+1>2s(1-1/d)$ | Full, $d\ge2$, $n\ge d$, factor tồn tại. Kiểm đường đi tam giác, hạng cuối, trường hợp bằng. Cấm SE tại $n=d+1$. |
| T4 | Full block, chuẩn hóa determinant của trung bình metric | Logdet lõm, trội trung bình từng mẫu. Trội một chiều theo kỳ vọng cần equalizer và phép quay cố định. Cấm chuyển sang nhiều khối hoặc ridge vô điều kiện. |
| T5 | Conjecture 1 sửa $d\ge4$, $n\ge d+1$ | Tra Dicker §8.2 (20), so hệ số Baranchik, conditional sign pairing sau whitening, tuyến tính kỳ vọng. $d\le3$ là equality. Ghi rõ phần đã có. |
| T6 | Identity và cận khi grid hữu hạn | Chứng minh trace và operator norm, counterexample hai chiều cùng metric, lỗi 0 và 0,2. Không gọi đây là bound PPL. |

**Rà prior art trước submission.** Tìm cả từ khóa tiếng Anh của Part VI, “relative generalized variance loss”, “special linear group shape estimation”, “best equivariant precision matrix”, “triangular transceiver under imperfect CSI”, “fixed determinant Gaussian prediction”, “optimized rotation GPTQ calibration”. Đối chiếu với bài [6,7,10,12–15] theo các cột decision set, loss, sample law, conditioning, chuẩn hóa, định thức, thứ tự inf/sup và hằng số. Nếu cùng bài toán qua nghịch đảo hoặc đổi cơ sở, trích định lý gốc và hạ xuống corollary. Nếu cả T2 theo khối lẫn T3 trùng, dừng đề cương novelty hiện tại. Chưa có toàn văn ghi NOT YET.

## 3 · Module và giao diện

| Đường dẫn từ root | Hợp đồng |
|---|---|
| `qcalib/rotation_risk.py` | `coefficients(n,a,b) -> (diag_metric,kappa,pi)`. `risk(n,parts,T=None,correct=True)` nhận Cholesky của population. `factor(S,n,parts,correct) -> B`. `realize(B,parts) -> C,R`. `quantize(W,C,R,bits=None,step=None,rng=None) -> Qeff,E,delta,clip`. |
| `qcalib/core.py` | Baseline theo thứ tự tăng. Đảo cả hai trục của Gram, đảo cột của W và output khi đối chiếu. Không chỉnh mã này. |
| `experiments/rotation_checks.py` | Tạo Gram trực tiếp, ghi `checks.json`, `draws.npz`, kiểm GMD và dither. Không tải model. |
| `experiments/rotation_edges.py` | Biên, so GPTQ native, sign pairing, equivariance, normalization, phản ví dụ. |
| `experiments/rotation_pilot.py` | Đọc 4 tệp đã chốt SHA-256, CPU, tham số thư mục dữ liệu rồi `v1` hoặc `v2`. Xuất JSON stdout. |
| `experiments/rotation_audit.py` | Đọc outputs gốc. Cờ `--repo` đối chiếu thêm logs Kaggle cũ, cần clone đúng nhánh. |
| `docs/ROTATION_PREDICTIONS.md`, `docs/ROTATION_FOLLOWUP.md` | Dự đoán theo thời điểm. Không sửa để làm lại lịch sử. |
| `experiments/results/rotation/` | Một mảng mỗi cấu hình trong NPZ, cột 0 corrected, 1 plug-in. JSON pilot gồm start, n, bits, method, unique, mse_rel, common, scaled, ratio, clip. |

## 4 · Pseudocode chuẩn

```text
BUILD(X, widths, mode, rel):
    require sum(widths)==d and every width positive integer
    require n>d or d==1
    A = X.T @ X / n
    if mode == EXACT: require rel==0
    else: A += rel * trace(A)/d * I
    L = chol_lower(A)                          # no hidden jitter
    for each block J at offset a with width b:
        j = 1..b
        z = n-a+2/b
        logp = log(z-j) + log(z-j-1)
        shift = (logp - mean(logp))/2 if corrected else zeros(b)
        v[J] = exp(mean(log(diag(L)[J])) + shift)
    B = transpose(solve_upper(L.T, diag(v)))
    for J:
        P[J,J], U[J,J] = GMD_LOWER(B[J,J])
    C = P @ B @ U
    R = U.T
    require max_abs(triu(C,1)), max_abs(diag(C)-1) <= 1e-8
    return tril(C,-1)+I, R

GMD_LOWER(D):
    U, sigma, V.T = svd(D.T)
    for i=0..b-2:
        swap a largest remaining sigma to i, also swap corresponding U,V columns
        k = index of smallest remaining sigma excluding i
        x,y = sigma[i],sigma[k]
        if x-y < 1e-13: break
        c = sqrt(clip((1-y*y)/(x*x-y*y),0,1))
        t = sqrt(max(0,1-c*c))
        V[:,(i,k)] @= [[c,-t],[t,c]]          # simultaneous two-column update
        U[:,(i,k)] @= [[x*c,-y*t],[y*t,x*c]] / hypot(x*c,y*t)
        sigma[i],sigma[k] = 1,x*y
    return V.T,U

QUANTIZE(W,C,R):
    Z = W @ R.T
    finite: K = 2^(bits-1)-1, delta = row_absmax(Z)/K, zero row uses delta=1
    exact: delta equals frozen positive scalar
    for j=d-1..0:
        v = copy(Z[:,j])
        exact: u = fresh Uniform(-.5,.5) for each row; q = delta*(round(v/delta+u)-u)
        finite: z = round_even(v/delta); count abs(z)>K; q = delta*clip(z,-K,K)
        E[:,j] = q-v
        Z[:,j] = q
        Z[:,:j] += E[:,j,None]*C[j,:j]
    Qeff = Z @ R
    assert Qeff-W == E @ C @ R within tolerance
    return Qeff,E,delta,clip_count/(m*d)
```

**Không nhầm hướng.** $x$ là cột nên activation mới là $Rx$. Đánh giá $Q_{\rm eff}=QR$. Không lưu $Q_{\rm eff}$ dense rồi tuyên bố tiết kiệm bộ nhớ. Cần lưu codes của Q, scale, metadata và chi phí của R. Với v2, tính $M_f=B_f^\top B_f$, $M_r=J^\top B_r^\top B_r J$ trên Gram đảo bằng ma trận reversal $J$. Lấy $M=(M_f+M_r)/2$ rồi chia $\exp(\log\det M/d)$. Lấy reverse Cholesky $B=J\mathrm{chol}(JMJ)^\top J$ trên metric đã chia, mới gọi GMD.

**Thiết kế kiểm độc lập.** Khi kiểm mean, lấy $A=T^{-1}L$ hoặc tính thẳng $L^{-1}T$, dùng $\sum_i v_i^2\|(L^{-1}T)_{i,:}\|^2/O(T)$. Không dùng mã sinh công thức để thay mô phỏng. Khi kiểm pilot, tính lại MSE bằng $Y(Q_{\rm eff}-W)^\top$ thay cho trace. Tính toán FP64 trên CPU. Lưu riêng NaN, rank, điều kiện SPD nếu có lỗi. Không lọc hàng xấu rồi coi là PASS.
## 5 · Ma trận smoke test

Ký hiệu A là `rotation_checks.py`, B là `rotation_edges.py`, C là `rotation_audit.py`, D là `rotation_pilot.py`. Các kiểm số dưới đây đã chạy. Trạng thái logic của T2 vẫn đòi phản biện riêng. Mọi kiểm tất định sai ngưỡng là **FAIL kỹ thuật**, dừng module đó, không đổi epsilon sau khi thấy lỗi. Dùng quy ước `abs(x-y) <= atol + rtol*abs(y)`.

| ID | Fixture và phép kiểm | PASS |
|---|---|---|
| S01 A | $d=1,n=0$ cho risk, $d=8,n=7,8$ | 1 cho scalar, vô hạn cho hai ca thiếu mẫu. Không yêu cầu Cholesky ở $n=0$. |
| S02 A | Gram 0, NaN, sai partition, $n=d=3$ | ValueError hoặc LinAlgError. |
| S03 A | Các partition [1], [2], [3,2,1], [1]×8, [4,4], [11], [3,5,7]. $n=d+9$ | $B(17S)=B(S)$, det từng khối B và minor đuôi $B^\top B$ tại boundary là 1, atol=rtol=$10^{-9}$. |
| S04 A | GMD trên cùng 7 fixture | Upper strict của C bằng 0, diag bằng 1, $CRR^\top=C$, norm bình phương mỗi khối R bằng b và metric đúng, cùng dung sai. |
| S05 A+B | Singleton, thứ tự nghịch | Factor bằng feedback_matrix đảo hai trục. Output 4-bit trùng GPTQ gốc ở d=2,3,7,12,32,128, rtol $10^{-9}$, atol $10^{-10}$. |
| S06 A | Plug-in trên S, kể cả partition không đều | $\mathrm{tr}(B_0 S B_0^\top)=O(L)$ trong $10^{-9}$ tuyệt đối và tương đối. |
| S07 A | Instantaneous error ở 3-bit và dither | $Q_{\rm eff}-W=ECR$, atol=rtol=$10^{-9}$. |
| S08 A | 50.000 hàng, $d=15,\Delta=0,2$, RNG 97 sau chuỗi test unit | $300 E^\top E/50000$ gần I, atol=rtol=0,025. |
| S09 A+C | $d=8,n=14,24$, I và AR(0,8), bốn partition, 16.000 draw/ô, RNG 813 | 32/32 mean trong $6\,SE+10^{-10}$. So corrected và plug-in theo cặp, 12 mean thấp hơn, 4 singleton bằng trong $10^{-12}$. |
| S10 A+B | $n=d+1$, so closed form plug-in và cận khối cuối b=1,2,d | So Gamma với $cd/2$ và so khối cuối với $(d/b)V_{\rm full}(b+1,b)$. Không dùng Monte Carlo tại biên. |
| S11 B | S và $TST^\top$ với T tam giác dưới đường chéo dương | $B(TST^\top)T=\det(T)^{1/d}B(S)$ full, rtol $10^{-9}$, atol $10^{-10}$. |
| S12 B | Partition [1,d−1], action có feedback ngoài khối, kiểm integrand L2 | Tổng có trọng số trước chia oracle bằng $\|FT\|^2$ trong dung sai B. |
| S13 B | Đảo thứ tự và trung bình metric full | logdet sau chuẩn hóa bằng 0, eigenvalue nhỏ nhất của chênh lệch trước và sau lớn hơn $-10^{-9}$. |
| S14 B | 200 vector 6 chiều kiểm dấu T5 và ví dụ 2 chiều T6 | Mỗi hạng chênh lệch phần âm không âm. Bình phương lỗi finite-grid đúng 0 và 0,2. |
| S15 D | Hash model/config/tokenizer/corpus và thực hiện forward MLP input | Hash đúng. So trace với phép nhân test trực tiếp rtol $10^{-10}$, kiểm telescoping rtol $10^{-9}$ và atol $10^{-11}$. |
| S16 C | Kiểm pilot 18 khóa mỗi phiên bản | 144 và 90 dòng duy nhất, không nonfinite, clip trong [0,1], ratio × scaled tái tạo mse_rel trong $10^{-10}$. |
| S17 C | So cặp fixed1 với CV cũ theo model, ncal, bits, group, seed | Chỉ trong repo. 41 lượt fixed, 11 cặp rel 1, thắng 8 WT2 và 6 C4. |

**Ca kiểm bổ sung.** S18 và S19 đã PASS trong B sau khi đóng băng protocol. S20 là việc riêng chưa chạy, chỉ áp dụng nếu mở lại nhánh Stein. S18 dùng $d=4,\mathcal P=(2,2)$ và $T$ có log diagonal $(t,t,-t,-t)$ rồi đảo dấu, $t=1,2,4$. Đánh giá risk bằng công thức có trọng số, phải hội tụ về $\kappa$ của khối lớn về thang. Sai lệch đúng $|\kappa_1-\kappa_2|/(1+e^{4t})$, kiểm tuyệt đối $10^{-12}$ với $n=9$. S19 kiểm prior của T2 trên hộp tọa độ với $d=3,k=2,3$, $A$ có đường chéo $(1,2,1/2)$ và dưới chéo $A_{21}=0,3,A_{31}=-0,2,A_{32}=0,4$. Tính Jacobian giải tích theo thứ tự $(v,U_{21},U_{32},U_{31})$ và autodiff FP64, det bằng 1 sai số $10^{-10}$. Không coi kiểm hộp nhỏ là chứng minh giới hạn. Nếu phát triển Stein, S20 bắt buộc so CPU/GPU với $p=n+3,n+4$ và $R^2=0,5$. Phiên bản mới phải đánh dấu ngoài định lý và trả s=1 cho $p\ge n$ theo quy ước fallback mới, lưu baseline gốc riêng để tái lập. Không sửa lịch sử.

## 6 · Tái lập và dữ liệu

Gói ZIP đã có đầy đủ dữ liệu số cho audit mới. Chạy từ thư mục có `qcalib/`. Không dùng Python -O vì sẽ tắt assertions. Phiên bản tham chiếu Python 3.12.16, numpy 2.3.5, scipy 1.17.0, tokenizers 0.21.4. Hai lệnh đầu không cần tokenizers. Repo đầy đủ cần cho cờ `--repo`.

```bash
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH=.
python experiments/rotation_edges.py
python experiments/rotation_audit.py
# Chỉ ở clone đầy đủ đã ghép patch
python experiments/rotation_audit.py --repo
```

Để tái tạo từ đầu khi review, giải nén **bản sao mới** rồi chạy các lệnh sau. Script checks ghi lại file cùng tên. Không ghi đè phiên bản lưu trữ. Các file public được so SHA-256 trước khi đọc. Nếu upstream đổi, truy tìm revision có cùng hash. Không bỏ kiểm hash. Không tải model không cần thiết.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python experiments/rotation_checks.py
python experiments/rotation_shift.py
mkdir -p inputs
for name in config.json tokenizer.json model.safetensors
do
    curl -fLsS "https://huggingface.co/EleutherAI/pythia-14m/resolve/main/$name" -o "inputs/$name"
done
curl -fLsS https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o inputs/input.txt
python experiments/rotation_pilot.py inputs v1 > experiments/results/rotation/pilot.json
python experiments/rotation_pilot.py inputs v2 > experiments/results/rotation/pilot2.json
python experiments/rotation_audit.py
```

Ghi chú lịch sử. Lần v1 ban đầu chưa có đối số version. Phiên bản hiện tại thêm trường JSON version và nhánh v2. Dùng v1 để tái lập các dòng số. GMD không duy nhất, phiên bản LAPACK hoặc đổi dấu vector SVD có thể đổi mã hữu hạn. Khi đó kiểm lại S03–S07 và báo khác biệt thay vì ép trùng bit. Pilot đầu không có random seed vì không có bước ngẫu nhiên.

**Protocol pilot.** Tokenize toàn văn một lần. $X$ lấy từ embedding, LayerNorm với epsilon trong config, affine learnable của post_attention_layernorm lớp 0. Ánh xạ kiểm là dense_h_to_4h.weight, không GELU. Với $n=160,256,512$, bits=3,4, v1 lấy offset 0,4096,8192, test là 8192 token cuối. V2 lấy 16384,20480,24576, test là đoạn 8192 ngay trước test v1. Các cỡ mẫu cùng offset lồng nhau. Điểm số $L=\|Y(Q_{\rm eff}-W)^\top\|_F^2/\|YW^\top\|_F^2$. So sánh bằng dấu < nghiêm, tie không tính thắng. Trung vị gain theo cặp $100(1-L_A/L_B)$. Cấm coi các cặp là độc lập. V1 và v2 không phải hai corpus.

- v1 so RTN, fixed01, fixed1, had01, plug, correct, plug32, correct32. Tất cả phương pháp ngoài RTN và fixed1 dùng rel 0,01. Hadamard chuẩn hóa không random dấu. Full block 128 hoặc 4 khối 32. Dự đoán hẹp thắng ít nhất 4/6 tại $n=160$ trước plug. G4 cần cùng lúc thắng min(plug,fixed01,fixed1) ở ít nhất 12/18, median gain so min ít nhất 2% và không NaN.
- v2 đều rel 1. So fixed1, had1, plug1, correct1, sym1. Dự đoán plug1 và sym1 mỗi phương pháp thắng correct1 ít nhất 12/18. Đây là kiểm cơ chế sau kết quả v1. Dù đạt cả hai vẫn không đổi G4.

## 7 · Quyết định tiếp theo và ngân sách

**Nhánh lý thuyết.** Đã thực hiện trên CPU song song với chuẩn bị rà soát G1. File `experiments/rotation_shift.py`. Đóng băng cấu hình trong JSON trước khi sinh dữ liệu. Dùng $d=16,n=28,48$, partition [16] và [4]×4, $\Sigma_{ij}=0.8^{|i-j|}$. Sinh $X=K^{1/2} Z T^\top$ với $K_{ij}=\rho^{|i-j|}$, $\rho=0,0.7$, căn bậc hai là Cholesky lower, $Z$ iid chuẩn. Chạy 8.192 ma trận mỗi $(n,\rho)$, RNG NumPy 20261217 theo thứ tự n rồi rho tăng, cùng Z cho hai partition. So raw với $X_w=\mathrm{solve}(\mathrm{chol}(K),X)$. Tính loss bằng norm trên T, không cần dither thật. Chứng minh trường hợp K biết bằng biến đổi song ánh tới Z, cùng không gian quyết định. PASS nếu max sai khác tương đối Gram sau whitening so $ZT^\top$ theo Frobenius $<10^{-10}$ và từng mean whitened đạt chuẩn S09. Raw với $\rho=0,7$ là stress test, không gán PASS giả định iid. Báo đầy đủ cả khi không có khoảng cách. Đây là kiểm soát phụ thuộc, không gọi là lời giải cho K chưa biết.

**Kết quả §7.** Cấu hình lưu trong `shift_config.json`, toàn bộ loss trong `shift.npz` theo thứ tự [partition, raw/whitened, draw]. C đối chiếu `shift.json`. PASS 8/8 trung bình whitened. Tương quan 0,7 khiến mean raw vượt kỳ vọng iid 20,84–26,72%. Bằng chứng cơ chế, chưa có ước lượng K thực tế. Chứng minh khi K SPD biết trước và không phụ thuộc tham số là ánh xạ hai chiều giữa X và $Z T^\top$ qua nhân trái Cholesky và phép giải tam giác. Mỗi quy tắc ở một phía có đúng cùng loss khi ghép với ánh xạ ngược bên kia, nên hai inf-sup trùng nhau.

**Nhánh phương pháp.** Chỉ mở lại khi có nguyên lý mới phân biệt regularizer thật và số mẫu ảo. Bắt đầu bằng Bayes trong Part VIII. Tạo prior cố định trước mẫu. So với plug-in có ridge đúng prior, fixed 0,01, fixed 1, RTN, Hadamard cùng damping, Stein fixed khi có implementation kiểm parity và CV mở rộng nếu tuyên bố về CV. Không dùng kết quả tốt nhất theo test để đặt tham số. Cần pilot mới đóng băng trên dữ liệu không dùng chỉnh ý tưởng, đạt chính tiêu chí G4 với các đối chứng liên quan. Chỉ khi đó mới dùng GPU.

**Kaggle nếu G4 được mở lại.** Kế thừa `docs/RULES.md` và `docs/HANDOFF.md` §7.1. Chọn đúng profile qua secret runtime, xác minh owner của kernel, không đóng gói credentials. Dùng generator `experiments/kaggle/make_kernels.py` và thêm job mới với tên khác. Không tái chạy job có kết quả hợp lệ. Dùng CPU cho unit, audit, checksum. Bắt đầu với 1 T4 và OLMoE đã có harness, 16 chuỗi 2048, 3 bit g128 và 4 bit per-channel, seed calibration 0,1,2. Chỉ triển khai khi có chính sách rõ cho $n_e\le d$, khuyến nghị fallback fixed1 nếu có dữ liệu, RTN nếu rỗng. Log tỉ lệ trọng số fallback. Không gộp nhóm fallback vào đánh giá định lý. Với activation, thứ tự cột, baseline hay revision khác phải tạo matched control mới.

Dùng theo dõi hàng đợi của repo, sau 10 phút kiểm trạng thái trong giới hạn được phép, không xóa job đã chạy hoặc có output. Tách Qwen 7B sau OLMoE, 2 T4 nếu dùng harness cũ. FP32 theo lớp khi chẩn đoán overflow, không giấu NaN. Cache chỉ tái dùng khi hash của calibration, input của layer, model, grid, order, dtype và version trùng. Khi job kết thúc lưu config, seed, checksum, log, wall time, peak VRAM, metrics cả hai corpus, code SHA, chi phí R và fallback. Nếu sau này báo PPL, báo từng seed WT2 và C4 kèm paired log-PPL và không dùng 3 seed để khẳng định độ tin cậy 90%.

**Giao thức quyết định.** PASS khi đạt endpoint đã khóa. PARTIAL khi chỉ đạt cơ chế hoặc một thiết lập đã tách nhãn. NOT YET nếu thiếu kiểm chứng, nguồn hoặc thiết bị. FAIL khoa học khi bằng chứng trái rõ rệt vẫn còn sau review code, đơn vị, kiểm một thiết lập hợp lý khác. Không đổi endpoint sau khi thấy số. FAIL kỹ thuật là lỗi triển khai cần sửa trước. Giữ phân biệt kết quả âm trên một lớp với phủ định định lý.

**Điều kiện chuyển sang bản thảo NeurIPS.** Bắt buộc G1 hoàn tất, G2 tái lập độc lập, G3, một stress test phụ thuộc và rà novelty không trùng. Bài lý thuyết phải có bảng thất bại G4, phần đuôi nặng, phạm vi dither và chi phí quay. Bài phương pháp hoặc tuyên bố triển khai cần thêm G4 cùng đo bộ nhớ, latency và PPL có đối chứng. Nếu chỉ có giả định đẹp và pilot yếu, giữ là research draft. Không biến số cổng đạt được thành xác suất accept.
