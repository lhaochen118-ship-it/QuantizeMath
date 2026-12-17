# V5.2 · sau khi xem bảng V5

Giữ nguyên 6 cell ridge ban đầu. Cell phổ 1–8 với h=4 lệch ngưỡng. Kiểm đúng cell này ở n=1048576, seed 20261218, cùng số mẫu và dung sai. Dự đoán sai lệch tương đối giảm ít nhất một nửa và đạt ngưỡng. Không gộp với bảng chính.

Phần mở rộng lý thuyết về đuôi phân phối. Kiểm mọi d=2..8, mọi partition, K trong {1, 1.2, 4, 32}. Dùng GMD để dựng covariance cực trị cho RTN, kiểm chênh ≤ 1e-8 tương đối. Kiểm projection Frobenius lên nón cond ≤ K với Gram thiếu hạng, kiểm bất đẳng thức biến thiên tại covariance khả thi, so K thực và kiểm cận log-det từng mẫu. Dung sai tương đối 1e-8. Không chạy lại cell cũ.
