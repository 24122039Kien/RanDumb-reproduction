# Nhận xét chi tiết 3 Notebook Empirics (05, 06, 07) — Đăng

**Người nhận xét:** Đăng  
**Ngày rà soát:** 04/12/2026  
**Phiên bản đối chiếu:** nhánh `main` tại commit `ab27dfe` (đã tích hợp các bản sửa từ `fix/kien/empirics-feedback`).  
**Đối tượng rà soát:**
1. [`notebooks/05_empirics_drift.ipynb`](../notebooks/05_empirics_drift.ipynb) — Drift trong luồng dữ liệu (Kiên)
2. [`notebooks/06_empirics_shift.ipynb`](../notebooks/06_empirics_shift.ipynb) — RFF trên pixel & Biến đổi ảnh (Huy)
3. [`notebooks/07_empirics_lambda_d.ipynb`](../notebooks/07_empirics_lambda_d.ipynb) — Tương tác $\lambda$ cố định $\times D$ & Cost Scaling (Đăng)

---

## 1. Đánh giá tổng quan chung cho cả 3 notebook

### 1.1. Những điểm làm rất tốt (đáng giữ nguyên)
- **Kiến trúc nhất quán và sạch sẽ:** Cả 3 notebook đều tái sử dụng đúng phần lõi từ gói `randumb` trên `main` (`RandomFourierFeatures`, `SufficientStats`, `oas_shrink`, `fit_lda`, `predict`, `Timer`, `init_run`), đảm bảo tính nhất quán tuyệt đối với E1 và E8. Ô 3 ở từng notebook đã được dọn gọn, chỉ giữ đúng các hàm được gọi.
- **Tư duy đối chứng khoa học chặt chẽ:**
  - `05` có mốc `none` + đo đồng thời `acc_final` và `acc_old` để phản ánh trung thực đánh đổi *stability–plasticity*, không chỉ trình bày chiều có lợi.
  - `06` bổ sung `translate_edge` (lặp biên) song song với `translate` (điền đen), thêm đối chứng `ncm_pixel` và phép kiểm tra bất biến L2 (`contrast_scale <= 1`).
  - `07` dùng chung đúng một bộ thống kê `cov` cho hai chế độ `fixed` và `relative`, hiệu chỉnh $\alpha$ thuần túy từ covariance **train** tại `CALIB_DIM = 5000` (không rò rỉ dữ liệu test).
- **Cơ chế an toàn vận hành trên Kaggle & W&B:**
  - Có `SMOKE = True` để chạy thử nhanh không làm bẩn W&B.
  - Có `done_record` / `save_record` lưu JSON từng run kèm kiểm tra lệch cấu hình để resume khi Kaggle ngắt phiên.
  - Có ô **4b** xuất `run_ids.csv` và gắn đúng thẻ `lab:empirics` cùng Group riêng (`Emp-drift`, `Emp-shift`, `Emp-lambdaD`).
  - Có **sanity check** đối chiếu thẳng độ chính xác với các run E1 / E8-B đã khóa trên W&B.
- **Đã xử lý triệt để các góp ý trước đó** trong `Docs/empirics_review_feedback.md` (cỡ mẫu hiệu dụng Kish, thêm $\beta = 0.8$, thêm `translate_edge`, tách thời gian chiếu RFF vs cộng $\Phi^T\Phi$, thêm `gc.collect()`).

### 1.2. Các điểm chung cần lưu ý trước khi chốt số liệu Poster
- **Định dạng hình cho Poster A2 dọc:** Các hình hiện tại đều có tỉ lệ ngang rất rộng (`13 × 4.5` ở 05; `22 × 4.2` ở 06; `16 × 4.5` ở 07). Khi đưa lên Poster khổ A2 dọc (chiều ngang hẹp), cần vẽ lại từ file `*_runs.csv` với bố cục lưới gọn hơn và cỡ chữ lớn hơn.
- **Tính đồng bộ trên `main`:** Nhớ đảm bảo khi chạy thật trên Kaggle, `SMOKE = False` và toàn bộ các run đều có `State = finished` trên W&B Public.

---

## 2. Nhận xét chi tiết từng notebook

### A. `notebooks/05_empirics_drift.ipynb` — Drift trong luồng dữ liệu (Concept & Covariate Drift)

#### Điểm mạnh
1. **Toán học của `DecayingStats` chuẩn xác:** Việc theo dõi thêm `_sum_w2` (nhân $\beta^2$ mỗi lần `decay`) và truyền cỡ mẫu hiệu dụng Kish $n_{\text{eff}} = (\sum w_i)^2 / \sum w_i^2$ vào `oas_shrink` là hoàn toàn chuẩn mực về mặt thống kê, khắc phục lỗi ước lượng quá tự tin khi dùng $\sum w_i$.
2. **Hai mức hệ số quên `BETAS = [0.5, 0.8]` hợp lý:** Sau 9 lần nhân, trọng số giai đoạn đầu còn $0.5^9 \approx 0.002$ (quên mạnh) và $0.8^9 \approx 0.134$ (quên nhẹ), đủ để quan sát rõ phổ đánh đổi *stability–plasticity*.
3. **Tối ưu tài nguyên thông minh:** Chiếu RFF **một lần** rồi cập nhật song song vào cả 3 bộ thống kê (`cumulative`, `decay0.5`, `decay0.8`). Ở $D = 5.000$ (`float64`), 3 ma trận chỉ tốn $\approx 570\text{ MiB}$ VRAM, chạy rất nhanh và an toàn trên T4.
4. **Định danh trung thực:** Đã gọi đúng tên kịch bản `concept` là *"hoán đổi nhãn tăng dần (gradual label swap)"* và giải thích rõ vì sao $\mu_A, \mu_B$ bị trộn lẫn ở mức 50/50.

#### Các điểm cần lưu ý / cải thiện
1. **Rủi ro tiềm ẩn ở `SufficientStats.finalize` khi dùng trọng số thực `_dem` (Edge case):**
   - Trong `src/randumb/stats.py:96`, hàm `finalize()` đang có dòng `dem_safe = self._dem.clamp(min=1.0)` (viết cho số đếm nguyên). Với `DecayingStats`, `_dem` là tổng trọng số thực $\sum w_i$.
   - *Đánh giá tác động:* Trên CIFAR-10 (50.000 mẫu train $\times 2$ flip, 10 lớp, 10 giai đoạn), mỗi giai đoạn có $\sim 1.000$ mẫu/lớp nên sau decay `_dem[c]` vẫn rất lớn ($\sim 2.000 \gg 1.0$), **không ảnh hưởng đến số liệu CIFAR-10 của notebook này**. Tuy nhiên, nếu sau này mở rộng sang dataset nhiều lớp (như CIFAR-100) hoặc nhiều giai đoạn hơn với $\beta$ nhỏ, `_dem[c]` có thể tụt xuống dưới `1.0`, khi đó `clamp(min=1.0)` sẽ làm sai cả $\mu_c$ lẫn phép trừ hiệp phương sai. Nên ghi chú giới hạn này hoặc override/bảo vệ riêng trong `DecayingStats`.
2. **Hiệu ứng góc đen không đơn điệu trong `covariate` drift:**
   - Phép xoay `rotate(..., padding_mode="zeros")` trên ảnh vuông $32 \times 32$ tạo ra các góc đen lớn nhất ở góc xoay quanh $45^\circ, 135^\circ$, nhưng tại đúng $90^\circ$ và $180^\circ$ ảnh xoay **khớp khít hoàn toàn** vào khung hình vuông (0% diện tích đen).
   - Hệ quả: Ở mức `covariate` = $90^\circ$ hoặc $180^\circ$, tập test cuối luồng **không có góc đen**, trong khi các giai đoạn giữa luồng ($k = 1 \dots 8$) lại có góc đen. Khi giải thích biểu đồ `covariate` trên poster/bảo vệ, cần nắm rõ chi tiết này nếu thấy đường cong có độ gãy nhẹ quanh $60^\circ - 90^\circ$.
3. **Thiếu mốc tham chiếu "chỉ học giai đoạn cuối" (Last-stage baseline / Oracle):**
   - Hiện tại đã so RanDumb gốc với `decay0.5` và `decay0.8`. Nếu bị giám khảo hỏi *"Làm sao biết `decay0.5` đã phục hồi tốt hay vẫn còn kém xa mức trần?"*, có thể lưu ý mốc trần là độ chính xác của mô hình chỉ học trên 1–2 giai đoạn cuối (nhưng chịu phương sai lớn vì ít mẫu). Không nhất thiết phải chạy thêm nếu hết giờ GPU, nhưng cần chuẩn bị sẵn lập luận này.
4. **Phân chia giai đoạn chưa phân tầng (non-stratified):**
   - Dòng 337 dùng `torch.chunk(torch.randperm(...), STAGES)` là chia ngẫu nhiên đều. Trên 50.000 ảnh CIFAR-10 thì mỗi giai đoạn xấp xỉ 500 ảnh/lớp (rất đều), không gây vấn đề, nhưng trên chế độ `SMOKE` nhỏ (3.000 ảnh) số lượng giữa các lớp có thể chênh nhẹ.
5. **Chặn chia 0 ở `n_effective`:**
   - Thuộc tính `n_effective` tính `float(self._N) ** 2 / self._sum_w2` chưa kiểm tra `self._sum_w2 == 0` (chỉ có nguy cơ nếu ai gọi trước `update`).

---

### B. `notebooks/06_empirics_shift.ipynb` — RFF trên pixel & Biến đổi ảnh

#### Điểm mạnh
1. **Tách bạch tốt hai nguyên nhân ở phép dịch chuyển:** Việc chạy song song `translate` (điền đen) và `translate_edge` (lặp hàng/cột biên) cùng giải thích định lượng diện tích mất $1 - (1 - k/32)^2$ là điểm cộng rất lớn. Cách làm này bịt kín lỗ hổng phản biện phổ biến của giám khảo về vùng đen 0 làm thay đổi chuẩn L2.
2. **Thiết kế đối chứng toàn diện:**
   - `ncm_pixel` giúp tách rõ sự suy giảm đến từ bản chất biểu diễn pixel thô hay bị khuếch đại thêm bởi RFF + khử tương quan LDA.
   - `contrast_scale <= 1.0` đóng vai trò phép kiểm tra dương tính giả (positive control): xác minh tính bất biến theo hệ số nhân của chuẩn hóa L2, đồng thời cung cấp thêm 1 điểm mạnh có bằng chứng cho cấu hình của nhóm.
3. **Chiến lược chạy thực tế:** Chạy mặc định `SEEDS = [0]` ở $D = 25.000$ để có số liệu sớm và đo thời gian trước, kèm sanity check đối chiếu thẳng với 3 run E1 CIFAR-10 (`x3s3o6nj`, `ffpn5wnz`, `qq04qkbw`).

#### Các điểm cần lưu ý / cải thiện
1. **Thiếu dọn bộ nhớ GPU/CPU giữa các seed ở $D = 25.000$ (Rủi ro OOM khi chạy 3 seed):**
   - Cuối vòng lặp `for seed in SEEDS:` (dòng 382), code chỉ có `del rff, weights, means`, **chưa có `del pixel_means` và chưa gọi `gc.collect()` + `torch.cuda.empty_cache()`** (trong khi notebook 07 đã làm rất kỹ bước này).
   - Ở $D = 25.000$ (`float64`), mỗi run sát trần VRAM 16 GB của T4. Khi đổi `SEEDS = [0, 1, 2]`, nên thêm `gc.collect(); torch.cuda.empty_cache()` cuối mỗi seed để tránh phân mảnh VRAM gây OOM ở seed 1 hoặc 2.
2. **Tính toán thừa 4 lần cho cùng một tập ảnh sạch:**
   - Trong `TRANSFORMS`, có tới 5 điểm đều trả về đúng tập ảnh test sạch: `translate/0`, `translate_edge/0`, `rotate/0`, `brightness/0.0`, `contrast_scale/1.0`. Vòng lặp ở dòng 365–372 đang chạy lại `predict_all` (chiếu RFF $D = 25.000$ trên 10.000 ảnh test) đủ 5 lần cho cùng 1 đầu vào. Có thể cache kết quả ảnh sạch để tiết kiệm thời gian đánh giá (nhất là khi chạy 3 seed).
3. **Làm rõ định nghĩa mức dịch `k` trên Poster:**
   - Hàm `translate(images, pixels)` dịch đồng thời sang phải `k` px **và** xuống dưới `k` px. Khoảng cách dịch Euclid thực tế là $k\sqrt{2}$ pixel (ví dụ `k = 2` tương ứng dịch chéo $\approx 2.83$ px). Khi ghi chú lên poster (như mục Cách đọc kết quả gợi ý "dịch 2 điểm ảnh"), cần ghi rõ là **dịch $(k, k)$ px (phải $k$, xuống $k$)** để thống nhất với công thức diện tích $1 - (1 - k/32)^2$ và tránh bị giám khảo hỏi vặn.
4. **Cải thiện bố cục biểu đồ `fig_shift.png` khi lên Poster:**
   - Hiện tại hình vẽ 5 subplot nằm ngang trên một hàng (`figsize = (22, 4.2)`), quá dài và dẹt cho Poster A2 dọc.
   - *Đề xuất:* Gộp `translate` và `translate_edge` vào **cùng một subplot** (4 đường: RanDumb đen/biên và NCM đen/biên) để người xem nhìn thấy ngay lập tức sự trùng khớp/khác biệt giữa hai cách điền biên, và sắp xếp tổng thể thành lưới `2 × 2` (Dịch, Xoay, Cộng độ sáng, Nhân cường độ).

---

### C. `notebooks/07_empirics_lambda_d.ipynb` — Tương tác $\lambda$ cố định $\times D$ & Cost Scaling

#### Điểm mạnh
1. **Thiết kế thí nghiệm trúng đích và công bằng tuyệt đối:**
   - Chạy `CALIB_DIM = 5000` đầu tiên, hiệu chỉnh $\alpha = \lambda_{\text{paper}} / (\text{trace}(S_{\text{ref}})/5000)$ thuần túy từ thống kê tập train.
   - Tích lũy thống kê **một lần** cho mỗi $D$, sao lưu `cov` ra RAM CPU (`backup = cov.to("cpu", copy=True)`), rồi giải lần lượt cho `fixed` và `relative` bằng `fit_lda(..., inplace=True)`. Hai đường so sánh dùng chung đúng một phép chiếu RFF và cùng một ma trận hiệp phương sai.
2. **Đo thời gian chuẩn xác, giải thích lý thuyết sắc bén:**
   - Tách riêng `time_features_s` ($O(N \cdot d \cdot D)$) và `time_stats_s` ($O(N \cdot D^2)$), dùng `Timer` có `torch.cuda.synchronize()` nên số đo thời gian GPU đáng tin cậy.
   - Phần "Cách đọc kết quả" đã phân tích chính xác vì sao độ dốc gộp chỉ khoảng 1.6–1.8 ở dải $D \in [5\text{K}, 25\text{K}]$ (do $d = 3.072$ chưa nhỏ hơn $D$ nhiều bậc).
3. **Quản lý bộ nhớ chặt chẽ và có đối chiếu rộng:**
   - Đã có `del cov, backup, means, rff`, `gc.collect()` và `torch.cuda.empty_cache()` cuối mỗi `dim`.
   - Đối chiếu tự động 8 điểm với kết quả E8-B đã khóa trên W&B (CIFAR-10 & CIFAR-100 ở $D = 5.000$ và $25.000$).

#### Các điểm cần lưu ý / cải thiện
1. **Trục tung Y của Hình (c) đang gộp hai đại lượng khác đơn vị:**
   - Trong Ô 6, `axes[2]` vẽ chung **thời gian (giây)** (`time_features_s`, `time_stats_s`, `time_solve_s`) và **bộ nhớ (GB)** (`peak_vram_gb`) trên **cùng một trục Y** mà không ghi nhãn đơn vị `ylabel`.
   - *Đề xuất:* Dùng để xem nhanh độ dốc log-log trong notebook thì tạm ổn, nhưng **khi đưa lên Poster hoặc README bắt buộc phải tách thành 2 trục Y (`twinx`) hoặc 2 hình con riêng biệt** (1 hình Thời gian [s], 1 hình VRAM đỉnh [GB]) để đảm bảo chuẩn mực khoa học.
2. **Trường hợp resume khi một nửa cặp `(fixed, relative)` đã xong:**
   - Ở dòng 284, `if all(done.values()):` chỉ bỏ qua khi **cả hai** file `fixed` và `relative` cùng tồn tại. Nếu Kaggle bị ngắt đúng lúc `fixed` đã log W&B xong nhưng `relative` chưa xong, phiên sau sẽ chạy lại và **log thêm một run W&B trùng tên** cho `fixed` (tuy vẫn an toàn theo quy tắc lấy run mới nhất trong `empirics_run_guide.md`, nhưng sẽ gây dư run trên W&B). Có thể cải thiện nhẹ bằng cách kiểm tra `if done[mode] is not None:` trong vòng lặp `for i, mode in enumerate(MODES)` (chỉ bỏ qua bước `save_record` nếu run đó đã có).
3. **Lưu ý lý thuyết khi diễn giải đường cong dọc theo trục $D$:**
   - Cần ghi chú rõ khi phân tích Hình (a): tại **cùng một $D$**, so sánh `fixed` vs `relative` hoàn toàn công bằng (cùng ma trận $\omega$, cùng $S$). Tuy nhiên **giữa các mức $D$ khác nhau**, dù cùng `seed = 0`, ma trận $\omega \in \mathbb{R}^{d \times D}$ sinh từ `torch.randn(d, D)` không lồng nhau theo tập con, nên đường cong dọc trục $D$ có thể có nhiễu khởi tạo kernel nhỏ ($\pm 0.1 - 0.2$ điểm).
4. **Chi phí đồng bộ CUDA trong `accumulate()` ở $D$ nhỏ:**
   - Vì `accumulate()` gọi `with Timer()` 2 lần cho mỗi batch 512 ảnh ($\approx 392$ lần `torch.cuda.synchronize()` cho 100.000 mẫu), ở $D = 1.000, 2.000$ thời gian đo có dính một phần nhỏ overhead đồng bộ CPU–GPU. Việc notebook đã lọc `dim >= 5000` khi fit độ dốc log-log là xử lý rất hợp lý.
5. **Vấn đề 1 seed (`SEEDS = [0]`):**
   - Nhờ kết quả E8-B đã có sẵn, chênh lệch tại $D = 25.000$ là **+2.18 điểm** trên CIFAR-10 (`54.36%` vs `52.18%`) và **+1.32 điểm** trên CIFAR-100 (`27.26%` vs `25.94%`), lớn hơn rất nhiều so với độ lệch chuẩn của E1 ($\approx 0.1 - 0.2$ điểm). Do đó 1 seed đã đủ chứng minh hiện tượng rõ ràng; chỉ cần chạy thêm seed 1, 2 nếu còn dư quota GPU.

---

## 3. Tổng hợp mức độ sẵn sàng chạy trên Kaggle

| Notebook | Mức độ sẵn sàng | Việc nên sửa nhanh trước khi chạy (nếu có thời gian) | Việc cần lưu ý khi vẽ hình / viết Poster |
|---|---|---|---|
| **05 (Drift)** | **Sẵn sàng chạy ngay** | Không bắt buộc (nhớ giữ lưu ý `clamp(min=1.0)` nếu mở rộng dataset nhiều lớp). | Gọi đúng tên *"gradual label swap"*; lưu ý hiệu ứng góc đen ở $90^\circ, 180^\circ$; trình bày cả `acc_final` và `acc_old`. |
| **06 (Shift)** | **Sẵn sàng cho seed 0** | Nên thêm `gc.collect(); torch.cuda.empty_cache()` cuối vòng `seed` trước khi chạy đủ 3 seed ở $D = 25.000$; có thể cache ảnh sạch. | Ghi rõ dịch chéo $(k, k)$ px; nhấn mạnh dải $1 - 3$ px; gộp `translate` và `translate_edge` chung 1 đồ thị và đổi sang lưới `2 × 2`. |
| **07 ($\lambda \times D$)** | **Sẵn sàng chạy ngay** | Không bắt buộc (có thể thêm check skip từng `mode` khi resume để tránh log trùng W&B). | **Bắt buộc** tách đơn vị Thời gian (s) và VRAM (GB) ở Hình (c) khi lên Poster; ghi chú RFF không lồng nhau giữa các $D$. |

---

**Kết luận của Đăng:** Cả 3 notebook hiện tại đều đã đạt chất lượng kỹ thuật rất cao, thiết kế đối chứng chặt chẽ và đủ điều kiện chạy lấy số liệu chính thức trên Kaggle ngay. Các góp ý trên tập trung vào các chi tiết biên (bộ nhớ giữa các seed của notebook 06, tách đơn vị trục Y ở Hình (c) của notebook 07, và lập luận phòng thủ câu hỏi giám khảo) để bài bảo vệ Poster đạt độ thuyết phục cao nhất.
