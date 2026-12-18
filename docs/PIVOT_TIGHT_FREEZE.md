# V7.4 · Sau V7.3

V7.3 cho MSE cao ở chặn toàn cục. Cùng calibration, lớp, dữ liệu, seed, payload và hai loại rotation. Chỉ chạy phương án mới. Với F=CR, v=wR^T, thay bước toàn cục bằng FP16 làm tròn lên max_j |v_j|/(k - 0.5 sum_{i>j}|C_ij|), giữ dither trừ. Kiểm no-clip, byte, 5 SE và đối chiếu trực tiếp với dữ liệu V7.3. Dự đoán giảm MSE so với chặn cũ trong mọi cell và tỷ lệ trung vị so với absmax dưới 2. Vì bước phụ thuộc rotation, chỉ thừa nhận công thức trace có trọng số riêng sau khi cố định action.
