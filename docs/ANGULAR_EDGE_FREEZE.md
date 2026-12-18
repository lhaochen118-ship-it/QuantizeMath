# V6 · Bổ sung trước chạy thí nghiệm toán

Chưa xem điểm PPL. Khóa kiểm định số cho các bổ đề mới, không sửa tiêu chí V6.

1. Dùng d=4, n=2048, 4096 lần lặp độc lập với cùng tập hướng giữa các partition. Shape có phổ 1,2,3,5 và quay ngẫu nhiên cố định, K công bố bằng 8. Đo n lần excess tại shape đó, không so kỳ vọng tại một điểm với supremum. Hệ số dự đoán là trung bình alpha có trọng số oracle nhân (d+2)/d. Đo cả score pair và sai số Taylor trên mẫu nhỏ. Không thay ngưỡng 5 SE + 5%.
2. Phổ không chặn. Kiểm d=2,n=3, full dùng median và căn tích hai gap. Singleton dùng midpoint cặp gần nhất ở n=4. Kiểm d=3..8,n=d+1 full dùng chart x/x1. Thử bất biến theo tam giác dưới và thay norm từng hàng, đối chiếu loss tới sai số tương đối 1e-7 trong các trường hợp số học ổn định. Tích phân đuôi và cận dưới phải chứng minh riêng, không suy từ variance Monte Carlo. Thử phát hiện phân kỳ qua lower bound từng vỏ dyadic cho singleton n=3.
3. Kiểm GQA bằng tính độc lập từng head và từng token, forward prefix và GPTQ trực tiếp theo từng cột so với phiên bản chia tile. Không chấp nhận mã sau decode lệch với reference.
