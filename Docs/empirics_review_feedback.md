# Phản biện và Điểm cần chỉnh sửa cho 3 Notebook Empirics

> **Đối tượng rà soát:** `notebooks/05_empirics_drift.ipynb`, `notebooks/06_empirics_shift.ipynb`, `notebooks/07_empirics_lambda_d.ipynb` (commit `be7e9d1` trên `main`)  
> **Mục tiêu:** Ghi lại các vấn đề về toán học, thiết kế thí nghiệm, độ tin cậy khi bảo vệ trước giám khảo và hiệu năng chạy trên Kaggle T4 để nhóm / Opus chỉnh sửa trước khi chạy lấy số liệu Poster.

---

## 1. Điểm tốt đã đạt được
- Cả 3 notebook đều có **đối chứng khoa học** rõ ràng: `06` có `contrast_scale <= 1` kiểm chứng bất biến L2; `05` có `none` + `acc_old` đo đánh đổi stability–plasticity; `07` dùng chung một bộ thống kê cho hai $\lambda$.
- Có **sanity check** đối chiếu thẳng với kết quả E1 và E8-B đã chạy.
- Có cơ chế lưu JSON từng run (`done_record`) chống mất dữ liệu khi Kaggle ngắt phiên và gắn đúng thẻ `lab:empirics` trên W&B.

---

## 2. Chi tiết các điểm yếu cần sửa theo từng notebook

### A. `notebooks/05_empirics_drift.ipynb` (Concept & Covariate Drift — Kiên)

1. **Sai định nghĩa `n_effective` trong `DecayingStats` cho `oas_shrink`:**
   - **Hiện trạng:** `decay(beta)` nhân `self._N` với `beta`, và `n_effective` trả về `float(self._N)`, tức đang dùng $\sum w_i$.
   - **Vấn đề:** Công thức OAS giả định $n$ mẫu độc lập đồng phân phối. Khi mẫu có trọng số không đều $w_i$, cỡ mẫu hiệu dụng chuẩn thống kê phải là **Kish's effective sample size**:
     $$n_{\text{eff}} = \frac{(\sum w_i)^2}{\sum w_i^2}$$
   - **Cách sửa:** Lưu thêm `self._sum_w2` trong `DecayingStats` (lúc `update` cộng `phi.shape[0]`, lúc `decay(beta)` nhân `beta ** 2`), rồi trả về `(self._N ** 2) / self._sum_w2` trong `n_effective`.

2. **Chỉ thử 1 giá trị `BETAS = [0.5]` là quá gắt và thiếu góc nhìn đánh đổi:**
   - **Vấn đề:** Với `STAGES = 10`, $\beta = 0.5$ khiến trọng số giai đoạn đầu chỉ còn $0.5^9 \approx 0.002$ (quên gần sạch 80% dữ liệu đầu), làm `decay0.5` tụt oan trên `none` (không drift) và `acc_old`.
   - **Cách sửa:** Thêm ít nhất một mức nhẹ hơn, ví dụ `BETAS = [0.5, 0.8]` (hoặc `0.85`), để thấy rõ đường cong đánh đổi giữa khả năng nhớ (stability) và khả năng thích nghi (plasticity).

3. **Làm rõ bản chất kịch bản `concept` drift khi trình bày:**
   - Đổi nhãn 2 chiều với xác suất tăng tuyến tính $k/9$ làm trung bình cả luồng thành 50% nhãn A – 50% nhãn B $\to$ hai vector trung bình $\mu_A, \mu_B$ chồng khít lên nhau. Khi đưa lên poster, cần gọi chính xác đây là kịch bản *gradual label swap* (hoán đổi nhãn tăng dần từ 0% lên 100%).

---

### B. `notebooks/06_empirics_shift.ipynb` (RFF trên pixel & Biến đổi ảnh — Huy)

1. **Bẫy gộp 2 nguyên nhân ở phép `translate` mức lớn (`6, 8` pixel) và `rotate` (điền đen):**
   - **Vấn đề:** Trên ảnh $32 \times 32$, dịch `8` pixel và điền đen `0` làm **$43.75\%$ diện tích ảnh thành màu đen** và cắt mất góc vật thể. Giám khảo có thể phản biện rằng độ chính xác tụt ở `6–8` px là do mất gần nửa nội dung ảnh chứ không riêng gì RFF không bất biến dịch chuyển.
   - **Cách sửa:**
     - Trên poster, **nhấn mạnh kết quả ở mức dịch nhỏ 1–3 pixel** (hầu như không mất thông tin vật thể nhưng accuracy đã suy giảm mạnh).
     - Cân nhắc thêm cấu hình hoặc ghi chú về biên lặp (`replicate` / `border`) thay cho điền đen hoàn toàn ở `translate` để không tạo vùng 0 nhân tạo làm thay đổi phân bố norm L2.

2. **Chi phí thời gian rất lớn ở `DIM = 25000` × `SEEDS = [0, 1, 2]`:**
   - **Vấn đề:** Mỗi seed phải train ở $D = 25.000$ (`float64`) cộng thêm **26 lần `predict_all`** trên 10.000 ảnh test. Chạy cả 3 seed liên tiếp dễ tốn nhiều thời gian và quota GPU T4.
   - **Cách sửa:** Chạy thử `SEEDS = [0]` trước để đo thời gian thực tế và có ngay số liệu/biểu đồ dự phòng, sau đó mới chạy bổ sung `1, 2` (vì `done_record` tự bỏ qua seed đã xong).

---

### C. `notebooks/07_empirics_lambda_d.ipynb` ($\lambda$ cố định × $D$ & Cost Scaling — Đăng)

1. **Kỳ vọng độ dốc `time_accumulate_s` ở Hình (c) cần giải thích chính xác hơn:**
   - **Vấn đề:** Markdown "Cách đọc kết quả" ghi kỳ vọng `tích lũy ≈ D²`. Tuy nhiên trong `accumulate` còn có phép chiếu `rff.transform(x_batch)` tốn $O(N \cdot d \cdot D)$ (với $d = 3072$ khá lớn so với $D = 5.000$). Do số hạng bậc nhất $D^1$ còn chiếm tỷ trọng đáng kể, độ dốc log-log thực tế của `time_accumulate_s` thường chỉ đạt khoảng **1.4–1.7** chứ chưa tròn `2.0`.
   - **Cách sửa:** Cập nhật lại phần "Cách đọc kết quả" để giải thích rõ tác động của $O(N \cdot d \cdot D)$ so với $O(N \cdot D^2)$ ở dải $D \in [5\text{K}, 25\text{K}]$.

2. **Quản lý RAM CPU khi chạy liên tiếp 2 dataset ở `D = 25000`:**
   - **Vấn đề:** Dòng `backup = cov.to("cpu", copy=True)` cấp phát thêm **4.66 GiB** trên RAM CPU ở $D = 25.000$ (`float64`).
   - **Cách sửa:** Gọi thêm `import gc; gc.collect()` ngay sau `del cov, backup, means, rff` ở cuối vòng lặp `dim` để giải phóng RAM triệt để trên phiên Kaggle.

---

## 3. Vệ sinh code chung cho cả 3 notebook
- Ô 3 của cả 3 notebook hiện đang copy-paste giống hệt nhau: `DecayingStats` nằm thừa trong `06` và `07`; các hàm `rotate`, `translate`, `brightness`, `contrast_scale` nằm thừa trong `07` dù không dùng tới.
- Khi Opus viết lại, nên rút gọn Ô 3 ở từng notebook để chỉ giữ đúng các hàm thực sự được gọi.
