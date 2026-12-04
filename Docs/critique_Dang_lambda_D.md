# Critique & Empirics: Tương tác giữa $\lambda$ cố định và số chiều $D$ — Đăng

**Người phụ trách:** Đăng  
**Cập nhật:** 04/12/2026  
**Phạm vi:** Sprint 5 (Critique lý thuyết), Sprint 6 bước 1 (Tổng hợp E8-B & xác định điểm còn thiếu) và khung nội dung phần của Đăng cho **Poster A2** (Sprint 7).  
**Notebook thực nghiệm tương ứng:** [`notebooks/07_empirics_lambda_d.ipynb`](../notebooks/07_empirics_lambda_d.ipynb) (W&B group `Emp-lambdaD`, thẻ `lab:empirics`).

---

## 1. Lập luận lý thuyết (Critique — Sprint 5)

### 1.1. Giả định ẩn của bài báo
Trong Mục 3 (*Implementation Details*) và Hình 3 / Bảng 6 của bài báo RanDumb (Prabhu et al., NeurIPS 2024), tác giả chọn **một giá trị $\lambda$ cố định cho mỗi tập dữ liệu** (MNIST: $10^{-6}$, CIFAR-10/100: $10^{-5}$, Tiny/miniImageNet: $10^{-4}$) và giữ nguyên $\lambda$ đó khi thay đổi số chiều biểu diễn $D$ từ $1\text{K}$ đến $25\text{K}$.

Bài báo ngầm giả định rằng việc tăng $D$ trong Hình 3 phản ánh thuần túy lợi ích của việc **mở rộng không gian biểu diễn ngẫu nhiên** (xấp xỉ RBF kernel chính xác hơn), trong khi cường độ chính quy hóa (regularization strength) không đổi.

### 1.2. Vì sao giả định này bị vi phạm (Chứng minh toán học)
Với cài đặt Random Fourier Features (RFF) dạng $D$ chiều mà bài báo sử dụng (khớp `RBFSampler` của scikit-learn):
$$\phi_j(x) = \sqrt{\frac{2}{D}} \cos(\omega_j^T x + b_j), \qquad j = 1, \dots, D$$

1. **Phương sai từng chiều tỉ lệ nghịch với $D$:**
   Vì $\mathbb{E}[\cos^2(\omega_j^T x + b_j)] \approx \frac{1}{2}$, mômen bậc hai của mỗi tọa độ đặc trưng là $\mathbb{E}[\phi_j(x)^2] \approx \frac{1}{D}$. Do đó, chuẩn bình phương trung bình của vector đặc trưng $\|\phi(x)\|_2^2 = \sum_{j=1}^D \phi_j(x)^2 \approx 1$ (bất biến theo $D$), kéo theo tổng phương sai trong lớp $\operatorname{tr}(S) = \sum_{j=1}^D \operatorname{Var}(\phi_j \mid y) = O(1)$ không đổi khi $D$ thay đổi.

2. **Trị riêng trung bình của ma trận hiệp phương sai $S$ giảm theo $1/D$:**
   $$\bar{v}(D) = \frac{\operatorname{tr}(S)}{D} \propto \frac{1}{D}$$
   (Tương tự cho $S_{\text{oas}}$ vì phép co OAS bảo toàn vết: $\operatorname{tr}(S_{\text{oas}}) = (1 - \rho)\operatorname{tr}(S) + \rho D \cdot \frac{\operatorname{tr}(S)}{D} = \operatorname{tr}(S)$).

3. **Tỉ số chính quy hóa hiệu dụng tăng tuyến tính theo $D$ khi giữ $\lambda$ cố định:**
   Khi giải hệ LDA $(S_{\text{oas}} + \lambda I) w_c = \mu_c$, mức độ phạt tương đối giữa số hạng ridge $\lambda I$ và quy mô phương sai trung bình của dữ liệu $\bar{v}(D)$ là:
   $$r(D) = \frac{\lambda}{\bar{v}(D)} = \frac{\lambda D}{\operatorname{tr}(S)} \propto D$$
   Như vậy, giữ nguyên $\lambda = 10^{-5}$ khi tăng $D$ từ $1.000$ lên $25.000$ thực chất làm **cường độ chính quy hóa tăng gấp 25 lần** (và tăng gấp **5 lần** từ $D = 5.000$ lên $D = 25.000$).

4. **Vai trò thực sự của $\lambda$ so với OAS:**
   Trên tập ảnh lớn ($N = 100.000$ gồm flip trên CIFAR), hệ số co của OAS rất nhỏ ($\rho \approx 3.8 \times 10^{-4}$ trên CIFAR-10 và $\approx 4.3 \times 10^{-4}$ trên CIFAR-100). Điều này có nghĩa lượng cộng vào đường chéo từ OAS ($\rho \bar{v}$) nhỏ hơn nhiều so với $\lambda$ ở $D$ lớn $\Rightarrow$ **$\lambda I$ mới là thành phần chính quy hóa chi phối**, khiến sai lệch thang đo của $\lambda$ tác động trực tiếp đến nghiệm $w_c$ và độ chính xác phân loại.

### 1.3. Hệ quả
- Đường cong độ chính xác theo $D$ (Hình 3 trong bài báo) **trộn lẫn hai hiệu ứng**: (i) tăng năng lực biểu diễn / giảm phương sai xấp xỉ kernel nhờ tăng $D$, và (ii) thay đổi cường độ chính quy hóa hiệu dụng $r(D) \propto D$.
- Nếu $\lambda$ được dò tối ưu ở một $D$ cụ thể rồi đem áp cố định cho các $D$ khác, mô hình có nguy cơ **quá chính quy hóa (over-regularized)** ở $D$ lớn (hoặc thiếu chính quy hóa ở $D$ nhỏ), làm sai lệch đánh giá về khả năng mở rộng (scaling) của RanDumb.

---

## 2. Tổng hợp bằng chứng ban đầu từ E8-B & Xác định điểm còn thiếu (Sprint 6)

### 2.1. Tổng hợp kết quả E8 pha B đã có trên W&B
Nguồn: [`Docs/e1-e8-B/e8b_summary.csv`](e1-e8-B/e8b_summary.csv) (24 run, CIFAR-10/100, L2 + $\gamma = 1.0$, flip, `float64`, seed 0). Hiệu chỉnh $\alpha = 10^{-5} / (\operatorname{tr}(S_{\text{ref}})/5000)$ tại $D = 5.000$ từ thống kê **train**.

| Dataset | Shrink | $D = 5.000$ Fixed = Relative (%) | $D = 25.000$ Fixed ($\lambda = 10^{-5}$) (%) | $D = 25.000$ Relative ($\lambda_{\text{eff}} \approx 2.00\times 10^{-6}$) (%) | Chênh lệch (Rel − Fix) | W&B ID (D=25K Fix / Rel) |
|---|---|---:|---:|---:|---:|---|
| **CIFAR-10** | `oas` | 50.04 | 52.18 | **54.36** | **+2.18** | `t2wnwvb4` / `mkmovd2g` |
| **CIFAR-10** | `none` | 50.04 | 52.18 | **54.37** | **+2.19** | `fy1gkdnz` / `xpdab5eq` |
| **CIFAR-10** | `oas_per_class` | 50.04 | 52.20 | **54.34** | **+2.14** | `7zwb7a9x` / `itr5pvad` |
| **CIFAR-100** | `oas` | 24.47 | 25.94 | **27.26** | **+1.32** | `wxp5zmpn` / `o4ra6gkm` |
| **CIFAR-100** | `none` | 24.47 | 25.94 | **27.27** | **+1.33** | `dfhlaoli` / `xqsrtcpg` |
| **CIFAR-100** | `oas_per_class` | 24.37 | 25.90 | **27.26** | **+1.36** | `dac47mt7` / `9xdee1m8` |

**Ba rút ra trực tiếp từ bảng E8-B:**
1. **Xác nhận mạnh giả thuyết ở 2 mốc biên:** Khi giữ tỉ số chính quy hóa không đổi theo $D$ ($\lambda_{\text{eff}}$ tự giảm $\approx 5\times$ từ $10^{-5}$ xuống $2.00 \times 10^{-6}$ ở $D = 25.000$), độ chính xác tăng mạnh **+2.18 điểm** trên CIFAR-10 và **+1.32 điểm** trên CIFAR-100 (gấp 7–13 lần độ lệch chuẩn seed của E1 là $0.17 - 0.18$ điểm).
2. **Xác nhận OAS gần như không quyết định độ chính xác ở đây:** Trên cả 3 chế độ (`none`, `oas`, `oas_per_class`), kết quả chênh nhau $\le 0.04$ điểm (do $\rho \approx 0.00038 - 0.00044$ quá nhỏ), chứng tỏ **$\lambda$ mới là yếu tố chi phối**.
3. **Đo được tính chất $\operatorname{tr}(S)/D \propto 1/D$:** Hệ số $\lambda_{\text{eff}}$ tại $D = 25.000$ bằng $1.998 \times 10^{-6}$ (CIFAR-10) và $1.996 \times 10^{-6}$ (CIFAR-100) — khớp chính xác tỉ lệ $1/5 = 2.00 \times 10^{-6}$ so với mốc $D = 5.000$!

### 2.2. Các điểm còn thiếu cần chạy bổ sung trong Empirics
E8-B mới chỉ có **2 điểm** ($D = 5.000$ và $D = 25.000$), chưa đủ dựng toàn bộ đường cong theo $D$ (tương ứng Hình 3 của bài báo) và chưa đo đầy đủ đường cong chi phí thời gian/bộ nhớ ($O(N d D)$, $O(N D^2)$, $O(D^3)$, $O(D^2)$).

- **5 điểm $D$ cần chạy thêm:** $D \in \{1.000, 2.000, 10.000, 15.000, 20.000\}$ (chạy lại cả $5.000$ và $25.000$ trong cùng phiên để đo chi phí thời gian/VRAM nhất quán và đối chiếu sanity check với 8 mốc E8-B).
- **Tổng số run Empirics (`07_empirics_lambda_d.ipynb`):** 2 dataset (CIFAR-10, CIFAR-100) $\times$ 7 mức $D$ $\times$ 2 quy tắc $\lambda$ = **28 run** (group `Emp-lambdaD`, thẻ `lab:empirics`).

---

## 3. Thiết kế thí nghiệm Empirics (Sprint 5 & 6)

| Thành phần | Thiết kế chi tiết |
|---|---|
| **Biến thay đổi** | $D \in \{1\text{K}, 2\text{K}, 5\text{K}, 10\text{K}, 15\text{K}, 20\text{K}, 25\text{K}\}$; quy tắc $\lambda \in \{\text{fixed}, \text{relative}\}$. |
| **Cố định** | CIFAR-10 & CIFAR-100, L2 + $\gamma = 1.0$, OAS gộp, có flip, `float64`, seed 0; mỗi $D$ dùng chung đúng 1 ma trận RFF và 1 ma trận covariance `cov` cho hai chế độ $\lambda$. |
| **Mô hình so sánh** | (1) RanDumb gốc ($\lambda = 10^{-5}$ cố định) vs (2) RanDumb với $\lambda$ bất biến thang đo ($\lambda_{\text{eff}} = \alpha \cdot \operatorname{tr}(S)/D$, hiệu chỉnh $\alpha$ tại $D = 5.000$ từ tập train). |
| **Metric** | (a) Độ chính xác test (%); (b) Tỉ số chính quy hóa thực $r(D) = \lambda_{\text{eff}} / (\operatorname{tr}(S)/D)$; (c) Chi phí thực tế: thời gian chiếu RFF ($O(N d D)$), cộng $\Phi^T\Phi$ ($O(N D^2)$), giải Cholesky ($O(D^3)$), và VRAM đỉnh ($O(D^2)$). |
| **Dự đoán kết quả** | Hai đường trùng tại $D = 5\text{K}$; với $D < 5\text{K}$ đường `fixed` có thể thiếu chính quy hóa nhẹ; với $D > 5\text{K}$ đường `fixed` tách xuống thấp dần so với `relative` (đạt khoảng cách $\approx 2.2$ điểm trên CIFAR-10 và $\approx 1.3$ điểm trên CIFAR-100 tại $D = 25\text{K}$). $r(D)$ của `fixed` tăng tuyến tính độ dốc $\approx 1$ trên log-log; `relative` nằm ngang hằng số. |

---

## 4. Hướng phát triển đề xuất (gắn với hạn chế)

**Đề xuất: Chính quy hóa Ridge bất biến theo số chiều (Dimension-Scaled / Trace-Normalized Ridge)**

Thay vì chọn $\lambda$ tuyệt đối phụ thuộc từng $(D, \text{dataset})$, tham số hóa bước giải LDA bằng hệ số không thứ nguyên $\alpha$:
$$\left(S_{\text{oas}} + \alpha \frac{\operatorname{tr}(S_{\text{oas}})}{D} I\right) w_c = \mu_c$$

- **Lợi ích 1 (Tách bạch vai trò của $D$ và regularization):** Giữ nguyên cường độ phạt tương đối $\alpha$ ở mọi kích thước biểu diễn $D$.
- **Lợi ích 2 (Tiết kiệm chi phí chọn siêu tham số):** Cho phép dò $\alpha$ tối ưu ở $D$ nhỏ (ví dụ $D = 2\text{K} - 5\text{K}$, chỉ tốn vài giây) rồi chuyển trực tiếp sang $D = 25\text{K}$ mà không cần grid-search lại $\lambda$ ở $D$ lớn.
- **Lợi ích 3 (Chi phí tính toán gần bằng 0):** $\operatorname{tr}(S_{\text{oas}})/D$ vốn đã được tính sẵn trong bước `oas_shrink` (chính là đại lượng $\mu$ của OAS), không phát sinh thêm bộ nhớ hay vòng lặp nào.

---

## 5. Đóng góp của Đăng cho phần "Điểm mạnh có bằng chứng" & Khung Poster A2

### Điểm mạnh có bằng chứng (đóng góp chung cho Critique)
1. **Tính bất biến theo thứ tự luồng và tương đương online–batch (đã chứng minh bằng kiểm thử `test_stats.py` & E9):** Do chỉ tích lũy $A = \sum \Phi^T\Phi$ và tổng theo lớp, kết quả hoàn toàn không phụ thuộc thứ tự xuất hiện của lớp/mẫu và đồng nhất giải tích 100% với bản batch (chênh lệch $S_{\text{oas}} \le 10^{-17}$ trong E9 run `icae4r9o`).
2. **Độ ổn định hạt giống (seed stability) rất cao (đã chứng minh qua E1):** Trên cả 5 bộ dữ liệu ở $D = 25.000$, độ lệch chuẩn qua 3 seed chỉ nằm trong khoảng $0.06 - 0.18$ điểm phần trăm ([`e1_summary.csv`](e1-e8-B/e1_summary.csv)), khớp nhận định $\pm 0.2$ của bài báo.
3. **Hiệu quả trên đặc trưng tiền huấn luyện (đã chứng minh qua E2):** Khi thay RFF bằng đặc trưng ViT-B/16, chỉ cần bộ phân loại LDA + OAS (không cần RFF, không cần fine-tune) đã vượt NCM ở cả 8/8 cặp dataset $\times$ backbone từ $+2.7$ đến $+14.8$ điểm ([`report4.md`](report4.md)).

### Khung trình bày ô của Đăng trên Poster A2 (đặt lập luận cạnh bằng chứng)
- **Cột trái (Lập luận lý thuyết):**
  - Công thức $\bar{v}(D) = \operatorname{tr}(S)/D \propto 1/D \implies r(D) = \lambda / \bar{v}(D) \propto D$.
  - Hậu quả: Hình 3 của bài báo trộn lẫn tăng $D$ và tăng phạt regularization; $\lambda$ cố định làm mô hình bị phạt quá mạnh ở $D$ lớn.
  - Hướng cải thiện: $\lambda(D) = \alpha \cdot \operatorname{tr}(S)/D$ (bất biến theo $D$, tốn $O(1)$ chi phí phụ).
- **Cột phải (Bằng chứng thực nghiệm + Link W&B):**
  - **Hình (a):** Đường cong Accuracy theo $D \in [1\text{K}, 25\text{K}]$ của `fixed` vs `relative` (CIFAR-10 & CIFAR-100) — chú thích nổi bật khoảng cách **+2.18%** (CIFAR-10) và **+1.32%** (CIFAR-100) tại $D = 25\text{K}$.
  - **Hình (b):** Log-log $\lambda / \bar{v}(D)$ theo $D$ (đường `fixed` dốc $+1$, đường `relative` nằm ngang).
  - **Ghi chú trung thực:** Dẫn đủ link W&B group `Emp-lambdaD`; nếu đưa thêm biểu đồ scaling $D^2 / D^3$ vào README hoặc Poster thì **tách riêng trục Thời gian (s) và trục VRAM (GB)**.
