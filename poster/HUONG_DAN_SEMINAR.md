# Hướng dẫn trình bày poster RanDumb ở seminar

Môn Nhập môn Học máy (CSC14005). Nhóm 24TNT: Kiên (24122039), Đăng (24122030), Huy (24122035).
Poster: `RanDumb_poster_24TNT.pptx`, khổ A2 dọc, một slide.
Bản xem trước: `RanDumb_poster_24TNT_preview.png`. Chỉ mở và sửa bằng Microsoft PowerPoint (xem mục 7).

Mọi số trong file này lấy từ chính poster. Poster đã được `verify_poster.py` đối chiếu với W&B và paper gốc, đạt 58/58 mục, ngày 05/12/2026. Nếu sửa số trên poster, chạy lại script (xem mục 7) trước khi in.

---

## 1. Thông điệp chính

Thuộc một câu này, ai hỏi "poster nói gì?" thì trả lời bằng nó:

> Tụi em tự cài lại RanDumb và kiểm chứng ba điểm mạnh của nó: không học representation mà vẫn thắng representation học online, học one pass mà chính xác như batch, và dùng được ngay trên pretrained model. Rồi tụi em chỉ ra hai giới hạn: running statistics **không có cơ chế quên** khi label đổi giữa stream, và RFF trên pixel **không có translation invariance**, dịch ảnh 4 px là mất khoảng 1/3 accuracy.

Bố cục poster đi theo đúng câu đó, từ trên xuống: **Phương pháp → Điểm mạnh → Hạn chế 1 → Hạn chế 2**. Đúng yêu cầu của đề: poster là phần critique (ít nhất 3 điểm mạnh, 2 hạn chế, 2 hướng phát triển gắn với hạn chế) cộng empirics. Phần tái lập chi tiết nằm trong slide deck.

---

## 2. Phân vai (đề xuất)

Phân theo người đã chạy thí nghiệm, để ai bị hỏi sâu cũng trả lời được. Nhóm đổi lại tùy ý.

| Phần trên poster | Người nói | Lý do |
|---|---|---|
| Mở đầu, Phương pháp | Kiên | Chủ repo, nắm toàn bộ pipeline |
| Điểm mạnh 1 (bảng VAE-GC và E1, chú thích E8-A) | Đăng | Chạy notebook 03 (E1, E8) |
| Điểm mạnh 2 (one pass = batch) | Kiên | Run streaming thuộc notebook 05 |
| Điểm mạnh 3 (bảng E2, ViT features) | Ai chạy notebook 02/04 thì nói | |
| Câu hỏi về E9, code gốc (không có trên poster) | Huy | Chạy notebook 09, đọc code gốc |
| Hạn chế 1: label swap, decay | Kiên | Chạy notebook 05 |
| Hạn chế 2: shift, rotate, data augmentation | Huy | Đề xuất và chạy notebook 06; notebook 08 là phần tiếp |
| Câu hỏi về λ và D (không có trên poster) | Đăng | Chạy notebook 07 |

Khi đông khách, mỗi người đứng một cụm và tự nói trọn vẹn phần của mình. Vì vậy **cả ba đều phải nói được bản 30 giây** ở mục 3.

---

## 3. Kịch bản nói

### Bản 30 giây (khách đi ngang qua)

> "Bài gốc NeurIPS 2024 cho thấy một mô hình **không học representation**, chỉ có random projection cộng LDA, lại thắng các phương pháp online continual learning dùng deep network. Tụi em cài lại và kiểm chứng: cùng một classifier, chỉ đổi representation học online sang RFF ngẫu nhiên là accuracy cao hơn ở cả 4 dataset. Sau đó tụi em tìm ra hai giới hạn. Một: label đổi giữa stream thì RanDumb tụt từ 50 xuống 28%, vì nó không biết quên. Hai: dịch ảnh 4 px là tụt từ 52 xuống 36%, vì RFF so ảnh theo từng pixel."

### Bản đầy đủ (khoảng 6–7 phút)

Vừa nói vừa **chỉ tay vào hình**, đừng đọc chữ trên poster.

**① Mở đầu và Phương pháp (Kiên, khoảng 1,5 phút)**

- Chỉ sơ đồ ở khung Phương pháp: cùng một ảnh rẽ hai nhánh, cả hai đều kết thúc ở một **linear classifier** (khung nét đứt).
- Làn dưới là deep network truyền thống (kiểu ResNet): ảnh đi qua nhiều layer conv có skip connection, rồi tới FC; mũi tên đỏ là backpropagation cập nhật mọi weight sau mỗi batch.
- Làn trên là RanDumb: thay cả khối layer bằng **một** random projection cố định. Ý chính của bài: khác biệt nằm ở representation, còn classifier ở cuối đều tuyến tính.
- RanDumb xử lý mỗi ảnh **một lần** (one pass) qua ba bước. Chỉ tay theo ba con số tròn trên sơ đồ, mỗi bước có công thức ở cột phải:
  1. **Random projection.** Dùng RFF φ(x) = √(2/D)·cos(Wx + b). W và b được sample một lần rồi **cố định, không học**. Đây là xấp xỉ RBF kernel.
  2. **Running stats.** Mỗi ảnh tới thì cập nhật trung bình class μ_c và ma trận A = Σφφᵀ. Không backpropagation, không replay buffer. Bộ nhớ O(D²) và không tăng theo số ảnh.
  3. **LDA.** Dự đoán class có khoảng cách Mahalanobis nhỏ nhất. Covariance được làm ổn định bằng OAS shrinkage cộng λI.
- Câu chốt: *"Thứ duy nhất được 'học' là trung bình và covariance. Chính điều này dẫn tới hai hạn chế phía dưới."*

**② Điểm mạnh (Đăng, Kiên, rồi người phụ trách E2; khoảng 2 phút)**

Ba điểm mạnh chọn theo **tính mới** và **tính hữu ích** của bài. Mỗi cột có cùng cấu trúc: tên điểm mạnh, lập luận, rồi bằng chứng. Nói theo đúng thứ tự đó.

- **Điểm mạnh 1, không học vẫn thắng học online (tính mới)** (Đăng):
  - Lập luận: VAE-GC và RanDumb dùng cùng một kiểu classifier Gaussian. Bài nói rõ chúng chỉ khác nhau ở representation: VAE-GC học representation online, RanDumb dùng RFF ngẫu nhiên. RanDumb cao hơn, nên representation học online của các phương pháp hiện có chưa hiệu quả. Đây là phát hiện chính của bài.
  - Bằng chứng: bảng bên trái. Cột VAE-GC và RanDumb "Bài báo" là số trong Bảng 1 của bài; cột "Nhóm, 3 seed" là E1 của nhóm. Cột cuối "Nhóm − VAE-GC" là RanDumb của nhóm trừ VAE-GC của bài: vẫn dương ở cả 4 dataset, từ +3,74 (miniImageNet) đến +14,42 (MNIST).
  - Vì sao số nhóm thấp hơn RanDumb của bài (dòng chú thích): paper ghi γ = 1, nhưng code gốc dùng z-score với γ = `scale`. Chạy đúng config code gốc thì được 55,56 và 28,62, gần như trùng bài (E8-A). Std giữa 3 seed không quá 0,18.
- **Điểm mạnh 2, one pass mà chính xác như batch (tính hữu ích)** (Kiên):
  - Lập luận: μ_c và A chỉ là tổng theo từng mẫu nên thứ tự không quan trọng; một lượt qua stream cho đúng nghiệm học batch (chỉ vào công thức). Không cần replay buffer, bộ nhớ không tăng theo stream.
  - Bằng chứng: ô "0,00". Streaming và batch lệch đúng 0,00 điểm (CIFAR-10, D = 5.000).
  - Nghĩa là với stream dừng (stationary), RanDumb không có catastrophic forgetting.
- **Điểm mạnh 3, dùng ngay trên pretrained model (tính hữu ích)** (người phụ trách E2):
  - Lập luận: chỉ thay NCM bằng LDA (covariance chung Σ, bước ③) để khử tương quan giữa các chiều. Không fine-tune, không prompt, vẫn one pass.
  - Bằng chứng: bảng E2, features của ViT-B/16 pretrained. RanDumb thắng NCM cả 8 cặp, hơn 2,7 đến 14,8 điểm, giống kết luận của bài.
- Câu nối sang phần sau: *"Chính Điểm mạnh 2, mọi mẫu cùng trọng số, lại thành điểm yếu khi dữ liệu đổi. Đó là Hạn chế 1."*

**③ Hạn chế 1: không có cơ chế quên (Kiên, khoảng 1,5 phút)**

- Chỉ dải 5 ảnh mèo. Stream có 10 stage. Ở stage k, ảnh của một cặp class bị swap mang label của class kia với xác suất k/9. Đến stage cuối thì 100% ảnh mèo mang label "chó", và ngược lại.
- Đây là **concept drift**: ảnh không đổi, chỉ có label đổi.
- **Lý thuyết** (chỉ vào đoạn "Lý thuyết" dưới dải ảnh): mọi mẫu có cùng trọng số 1/n_c, cũ hay mới (chính là Điểm mạnh 2). Tỉ lệ ảnh mèo mang label "chó" là k/9 ở stage k, trung bình qua 10 stage đúng bằng 50%. Vậy μ_chó ≈ μ_mèo, và LDA chỉ còn đoán may giữa hai class trong cặp.
- **Hình (a)**, đánh giá theo label mới: khi swap đủ 5 cặp, RanDumb gốc tụt từ 50,2 xuống 27,8%.
- Thử thêm **decay factor β**: nhân các thống kê với β trước mỗi stage mới. Với β = 0,5, accuracy giữ được 47,4%.
- **Hình (b)** là cái giá: theo label cũ, bản decay chỉ còn 7,4%, tức nó thật sự quên label cũ. RanDumb gốc ở mức 27,2%, nghĩa là nó không theo được label nào.
- **Hướng phát triển** (dòng đỏ dưới hình): phát hiện drift theo từng class (so μ_c của stage mới với stage cũ), rồi chỉ decay class bị drift. Như vậy class ổn định vẫn giữ dữ liệu cũ, tránh cái giá ở hình (b). Đây là đề xuất, nhóm chưa làm.
- Câu chốt: *"Decay sửa được, nhưng phải đánh đổi."*

**④ Hạn chế 2: không có translation invariance (Huy, khoảng 2 phút)**

- Chỉ bộ 3 ảnh: ảnh gốc, ảnh dịch 4 px, và ảnh độ chênh từng pixel.
  - Mắt người vẫn thấy con mèo.
  - Nhưng RBF kernel exp(−γ‖x − x′‖²) so **từng pixel**, nên ‖x − x′‖ lớn và hai ảnh thành "khác nhau".
- **Hình (a)**, dịch ảnh test với edge padding: RanDumb đi từ 52,4 xuống 36,1% ở 4 px, tức chỉ còn 69,0% accuracy ban đầu. NCM trên pixel còn 89,2%.
- **Hình (b)**, xoay ảnh: chỉ xoay 15° thì RanDumb còn 32,8%.
- **Đường xanh** (notebook 08) là thử khắc phục bằng data augmentation: mỗi ảnh train thêm 2 bản, xoay ngẫu nhiên ±15° rồi dịch ngẫu nhiên ±4 px.
  - Xoay 15° tăng lên 47,4%, tức +14,6 điểm.
  - Dịch 4 px chỉ lên 38,2%, tức +2,1 điểm.
- **Hướng phát triển** (dòng đỏ dưới kết luận): đặt RFF lên features đã có translation invariance (CNN/ViT pretrained) thay vì pixel, rồi chạy lại đúng thí nghiệm dịch ảnh ở hình (a) để kiểm chứng. Đây là đề xuất, nhóm chưa làm.
- Câu chốt: *"Augmentation cứu được rotation nhưng không cứu được shift. Hạn chế 2 vẫn đứng."*

**⑤ Kết thúc (người đang nói)**

> "Mọi số trên poster đều có link tới run W&B, và code ở GitHub. Anh/chị muốn xem chi tiết phần nào ạ?"

---

## 4. Bảng số cần nhớ, kèm nguồn

Run W&B nằm ở `wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/<ID>`.

| Số | Ý nghĩa | Nguồn |
|---|---|---|
| 98,42 / 52,36 / 26,05 / 10,55 / 15,84 | E1, lần lượt MNIST / CIFAR-10 / CIFAR-100 / TinyImageNet / miniImageNet, 3 seed | Nhóm W&B `E1` |
| 98,3 / 55,6 / 28,6 / 11,6 / 17,7 | Số trong bài: Table 1 (TinyImageNet ở Table 3/4) | `Randumbofficial.pdf` |
| 55,56 / 28,62 | E8-A, z-score + γ = scale (config code gốc) | xt5ndf1l, jcimgvig |
| 10,09 / 1,12 | E8-A, z-score + γ = 1 (như paper ghi): gần mức random | README, mục E8 pha A |
| 8/8, +2,7 đến +14,8 | E2, RanDumb hơn NCM | Nhóm W&B `E2` |
| 100% | E9, prediction trùng code tác giả, dữ liệu tổng hợp D = 500 (không có trên poster, chỉ dùng khi bị hỏi) | icae4r9o |
| ≤ 0,18 | Std lớn nhất giữa 3 seed của E1 (Điểm mạnh 1) | Nhóm W&B `E1` |
| 84,0 / 42,7 / 19,7 / 12,1 | VAE-GC trong Bảng 1 của bài (MNIST / CIFAR-10 / CIFAR-100 / miniImageNet) | `Randumbofficial.pdf` |
| +14,42 / +9,66 / +6,35 / +3,74 | Cột "Nhóm − VAE-GC": RanDumb của nhóm trừ VAE-GC của bài | E1 trừ VAE-GC |
| 0,00 | Streaming so với batch, CIFAR-10, D = 5.000 | eet90gou, fko9ubv1 |
| 50,2 → 27,8 | Hạn chế 1, RanDumb gốc, 0 → 5 cặp swap, theo label mới | Nhóm `Emp-drift`, 30 run |
| 47,4 / 46,5 | Decay β = 0,5 / β = 0,8 khi swap 5 cặp, theo label mới | như trên |
| 7,4 / 9,2 / 27,2 | β = 0,5 / β = 0,8 / RanDumb gốc khi swap 5 cặp, theo label cũ | như trên |
| 52,4 → 36,1 | Hạn chế 2, dịch 4 px | jk3u75x7, qf8vbgw5, zt3o823e |
| 69,0% / 89,2% | Tỉ lệ accuracy giữ lại ở 4 px: RanDumb / NCM (pixel) | như trên |
| 47,4 / 38,2 | Data augmentation: xoay 15° / dịch 4 px | car4s7in, j8ndg8kr, a2kkhoav |

Mang theo laptop, mở sẵn W&B project và README. Khi bị hỏi "số này ở đâu ra?" thì bấm link cho xem ngay.

---

## 5. Câu hỏi dự kiến và cách trả lời

**Về phương pháp**

- **"Không học representation thì học cái gì?"**
  Chỉ học μ_c của từng class và một covariance dùng chung. Đó chính là LDA trên features ngẫu nhiên cố định. Cập nhật từng ảnh với chi phí O(D²).

- **"D = 25.000 thì A tốn bao nhiêu bộ nhớ?"**
  A là ma trận D × D. Với float64 thì 25.000² × 8 byte ≈ 5 GB.
  Bộ nhớ này không tăng theo số ảnh, nhưng tăng theo D².
  Notebook 07 đo trên T4, độ dốc log-log từ D = 5.000 đến 25.000:
  - thời gian giải: 2,64 (cận lý thuyết 3);
  - VRAM đỉnh: 1,86 (cận lý thuyết 2).

- **"RanDumb có thật sự thắng các phương pháp deep không?"**
  Đó là kết luận của bài. Nhóm **không chạy lại** các baseline deep. Nhóm chỉ tái lập số của RanDumb (E1) và so RanDumb với NCM trên ViT features (E2).
  Đừng nhận là nhóm đã kiểm chứng phần so với deep baseline.

**Về tái lập**

- **"Sao CIFAR thấp hơn bài 3 điểm?"**
  Do config. Paper ghi γ = 1 và chỉ nói "we normalize all images", trong khi code gốc dùng z-score với γ = scale.
  - Chạy đúng config code gốc: 55,56 so với 55,6 của bài.
  - Chạy z-score với γ = 1 đúng như paper ghi thì chỉ được 10,09, gần mức random.
  - Vì vậy E1 dùng L2 với γ = 1, là cách hợp lý nhất khi chỉ đọc paper.

- **"Có so với code của tác giả không?"**
  Có, E9 (Huy): trên dữ liệu tổng hợp (N = 1000, D = 500, 10 class), prediction của bản tự cài trùng 100% với code tác giả, đã so từng tầng. Lưu ý đó **không phải ảnh thật**; trên ảnh thật, bằng chứng là con số E8-A sát số trong bài. E9 không có trên poster vì poster dành cho critique; chi tiết nằm trong slide deck.

- **"Streaming = batch có ý nghĩa gì?"**
  Running stats là sufficient statistics: tổng của mọi φ và φφᵀ không phụ thuộc thứ tự cộng. Vì vậy học online cho đúng kết quả của học batch.
  Ô 0,00 ở Điểm mạnh 2 là kiểm chứng bằng thực nghiệm.

**Về Hạn chế 1**

- **"RanDumb sinh ra để chống catastrophic forgetting, vậy không quên là tốt chứ, sao lại là hạn chế?"** (câu dễ bị hỏi nhất, cả ba người phải trả lời được)
  "Không quên" có hai mặt:
  - **Mặt tốt:** catastrophic forgetting là quên kiến thức cũ **vẫn còn đúng** khi học cái mới. Ví dụ học mèo, chó rồi học ô tô, máy bay: deep network ghi đè weight nên quên mèo, chó, dù mèo vẫn là mèo. RanDumb chỉ cộng dồn thống kê, không ghi đè gì, nên không bị. Đó là Điểm mạnh 2.
  - **Mặt xấu:** khi kiến thức cũ **không còn đúng**, ví dụ label "chó" giờ dùng cho ảnh mèo, mô hình phải bỏ bớt cái cũ để cập nhật. RanDumb không làm được, vì ảnh cũ mãi giữ trọng số bằng ảnh mới.
  - Đây là **stability–plasticity dilemma** quen thuộc trong continual learning. Stability là giữ kiến thức cũ, plasticity là thích nghi với cái mới. RanDumb nằm ở cực stability.
  - Vì sao bài không thấy vấn đề này: mọi benchmark trong bài có class rời nhau giữa các task, kiến thức cũ không bao giờ bị mâu thuẫn, nên "không bao giờ quên" là tối ưu. Thí nghiệm label swap tạo đúng tình huống giả định đó sai.
  - Chỉ vào hai hình: RanDumb gốc (cực stability) không theo được label mới, còn 27,8%. Decay β = 0,5 (đẩy về plasticity) theo được label mới, 47,4%, nhưng quên sạch label cũ, hình (b) còn 7,4%. Hướng phát triển "chỉ decay class bị drift" là tìm điểm cân bằng giữa hai cực.
  - Câu chốt: *"RanDumb không quên cái cần nhớ, đó là điểm mạnh; nhưng cũng không quên được cái cần quên, đó là Hạn chế 1."*

- **"Label swap có thực tế không?"**
  Kịch bản này **cố ý cực đoan**, để tách riêng việc không có cơ chế quên. Ngoài thực tế, label có thể đổi nghĩa theo thời gian, ví dụ sở thích người dùng hay định nghĩa class thay đổi.
  Notebook 05 cũng chạy covariate drift (xoay ảnh tăng dần), không đưa lên poster. Kết quả nằm trong nhóm W&B `Emp-drift`; mở xem trước khi trích số.

- **"Swap cặp nào?"**
  Cặp class được chọn ngẫu nhiên theo seed (`class_perm` trong notebook 05). "Mèo ↔ chó" trên poster chỉ là ví dụ minh họa.

- **"Sao drift chạy D = 5.000 chứ không phải 25.000?"**
  Để tiết kiệm tính toán: 30 run, mỗi run cập nhật song song 3 mô hình.
  Khi không drift, accuracy là 50,2% ở D = 5.000, so với 52,4% ở D = 25.000 (E1). Mức chênh hợp lý.

- **"Decay có hại gì không?"**
  Có:
  - Khi **không có drift**, β = 0,5 đạt 48,4 so với 50,2 của RanDumb gốc, mất khoảng 1,8 điểm vì bỏ phí dữ liệu cũ.
  - Mô hình quên luôn label cũ: hình (b) chỉ còn 7,4%.
  Hướng tiếp theo là chỉ decay các class có dấu hiệu drift. Hướng này **chưa làm**.

**Về Hạn chế 2**

- **"NCM giữ 89% thì NCM tốt hơn RanDumb à?"**
  Không. Đó là tỉ lệ **so với chính nó**. Xét accuracy tuyệt đối, RanDumb vẫn cao hơn NCM ở mọi mức dịch: 36,1 so với 26,9 ở 4 px, và 23,6 so với 22,2 ở 8 px.
  Ý của poster là RanDumb **mất nhiều hơn** khi ảnh bị dịch.

- **"Sao data augmentation cứu được rotation mà không cứu được shift?"**
  **Chưa có kiểm chứng.** Giả thuyết: kernel RBF trên pixel không có cấu trúc chia sẻ weight hay pooling. Thêm ảnh dịch chỉ làm μ_c mờ đi, không tạo ra invariance.
  Muốn có invariance thì cần features có cấu trúc, ví dụ ViT/CNN pretrained như E2. Lưu ý là nhóm **chưa đo** shift trên ViT features.

- **"Chi tiết augmentation?"**
  - Mỗi ảnh train thêm 2 bản: xoay U[−15°, 15°], rồi dịch nguyên pixel trong [−4, 4]², lặp biên.
  - Tổng 300.000 mẫu, bằng 50.000 ảnh × 2 (flip, như bài) × 3 (gốc + 2 bản).
  - Vẫn one pass. Accuracy trên ảnh sạch giảm 1,11 điểm.
  - Chưa thử nhiều bản hơn hay lưới dịch đều.

- **"Sao xoay 90° lại cao hơn 45°?"**
  21,6 so với 17,9. Giải thích khả dĩ: xoay 90° không tạo góc đen, còn xoay 45° làm mất các góc ảnh (zero fill). Đây là giải thích, chưa kiểm chứng riêng.

- **"Std của NCM gần bằng 0?"**
  NCM trên pixel không có thành phần ngẫu nhiên. Trung bình class là tổng nên không phụ thuộc thứ tự, vì vậy 3 seed cho cùng kết quả.
  Std của RanDumb đến từ việc sample W và b.

**Câu khó**

- **"VAE-GC là gì, nhóm có chạy lại không?"**
  VAE-GC là phương pháp online continual learning học representation bằng VAE, rồi phân loại bằng classifier Gaussian. Bài so nó với RanDumb vì hai bên chỉ khác ở representation. Nhóm **không chạy lại** VAE-GC; số 84,0 / 42,7 / 19,7 / 12,1 lấy từ Bảng 1 của bài, poster có ghi rõ. Phần nhóm tự chạy là cột RanDumb (E1).

- **"Cột Nhóm − VAE-GC tính thế nào, sao không lấy số RanDumb của bài?"**
  Lấy trung bình 3 seed E1 của nhóm trừ số VAE-GC trong Bảng 1 của bài. Cố ý dùng số của nhóm vì nó **thấp hơn** số của bài ở CIFAR (do config, xem câu "Sao CIFAR thấp hơn bài 3 điểm?"). Dù lấy số thấp hơn, RanDumb vẫn hơn VAE-GC ở cả 4 dataset, nên kết luận không phụ thuộc vào việc tái lập có khớp tuyệt đối hay không.

- **"Điểm mạnh 3 ghi không fine-tune, không prompt. Có so với các phương pháp fine-tune hay prompt-tuning không?"**
  Câu đó chỉ tả cách RanDumb chạy: features của ViT-B/16 pretrained giữ cố định, RanDumb chỉ cộng dồn μ_c và A, không cập nhật weight của ViT và không học prompt. Bảng E2 trên poster là phần nhóm chạy lại, so RanDumb với NCM trên **cùng features**, cùng one pass. Phần so với fine-tune và prompt-tuning (L2P, DualPrompt, CODA-Prompt, ...) là **Bảng 7 của bài**, nhóm không chạy lại. Nếu được hỏi, nói rõ là số của bài, không phải của nhóm.

- **"Hướng phát triển là gì, đã làm chưa?"**
  Hướng phát triển là đề xuất cho bước tiếp theo, gắn với từng hạn chế, đúng yêu cầu của đề. Nhóm chưa làm. Cả hai đều kiểm chứng được bằng chính thí nghiệm trên poster: decay theo class kiểm bằng hình 1a và 1b; RFF trên features kiểm bằng hình 2a.

- **"Sao điểm mạnh lấy bằng chứng từ phần tái lập?"**
  Đề cho phép: mỗi điểm mạnh phải có lập luận và bằng chứng "from the reading or from the reproduction". Bảng E1, E2 và ô 0,00 đều là run của nhóm, có link W&B.

- **"Nhóm đóng góp gì mới?"**
  Có ba ý:
  1. Chỉ ra nguồn lệch config giữa paper và code (γ, normalization).
  2. Đưa ra hai giới hạn có thí nghiệm đo được, kèm lập luận lý thuyết ngay cạnh.
  3. Thử hai cách khắc phục (decay, augmentation) và báo kết quả thật, kể cả phần chưa thành công.

---

## 6. Những điều không được nói quá

- Không nói "trùng 100% code tác giả trên CIFAR". 100% (E9) chỉ đúng trên dữ liệu tổng hợp.
- Không nói hai hướng phát triển đã được thử. Cả hai đều ghi "chưa thử/chưa đo" trên poster.
- Không nói "RanDumb mất 31% accuracy" như thể đó là điểm tuyệt đối. Nói "còn 69,0% accuracy ban đầu", hoặc "từ 52,4 xuống 36,1%".
- Không nói "decay giải quyết được drift". Decay đổi lấy việc quên label cũ.
- Không nói "augmentation không giúp gì". Nó giúp rotation rất rõ (+14,6 điểm ở 15°).
- Không nhận đã chạy lại các baseline deep của bài.
- Nếu bị hỏi về dịch ảnh kiểu điền đen (không có trên poster): trong notebook 08, augmentation tăng 9–10 điểm ở 2–4 px. Nguyên nhân chưa kiểm chứng; nói đó là giả thuyết.
- Hạn chế 3 (λ cố định với D) chỉ có 1 seed, nằm trong README. Chỉ nhắc khi được hỏi.

---

## 7. Cách chỉnh poster (pptx)

Mọi phần tử đều sửa được trực tiếp trong PowerPoint:

- **Chữ:** mọi khung chữ là text box hoặc shape thường. Font Calibri.
- **Công thức:** là Office Math gốc (16 khung có công thức). Bấm đúp để sửa. Chỉ Microsoft PowerPoint đọc được; Canva, WPS và LibreOffice làm hỏng công thức (xem phần In và nộp bên dưới).
- **Bảng E1 và E2:** là bảng PowerPoint thật, sửa từng ô được.
- **4 biểu đồ:** là chart gốc. Chuột phải, chọn **Edit Data** để mở bảng tính nhúng. Error bar là custom error bar.
- **Sơ đồ phương pháp:** mọi khối, mũi tên (connector) và cung skip connection là shape gốc. Khối layer deep network gom trong nhóm "Deep network (ResNet)"; chữ trong layer là chữ dọc, sửa trực tiếp được.
- **Nhóm hình** (dải ảnh drift, bộ 3 ảnh, dải ảnh dưới trục, chú thích): Ctrl + click để chọn từng phần tử con, hoặc Ungroup.
- **Ảnh minh họa** (từ CIFAR-10 test set) nằm trong thư mục `img/`, sinh bằng `illustrations.py`.

**Quan trọng:** `build_poster.py` sinh lại file pptx từ đầu. Mọi chỉnh tay trong PowerPoint sẽ **mất** nếu chạy lại script. Chọn một trong hai cách:

1. **Sửa trong code rồi build lại** (nên dùng khi đổi số hoặc nội dung):
   ```
   cd "d:/study_file/Nhập môn ML/ProjectPaper/RanDumb-reproduction/poster"
   python -I build_poster.py
   python -I verify_poster.py data/paper.txt
   ```
   `data/paper.txt` (chữ trích từ `Randumbofficial.pdf`) và `data/cifar10-test.npz` không được commit; cần chép vào `poster/data/` trước khi build. `verify_poster.py` kéo lại số từ W&B và đối chiếu với poster cùng paper. Phải ra `58/58 mục PASS`.
2. **Chốt bản code hiện tại, sau đó chỉ sửa tay** (căn chỉnh, màu, xuống dòng). Nhớ lưu file dưới tên khác. Nếu có sửa con số thì vẫn chạy `verify_poster.py`, vì script đọc trực tiếp file pptx.

Xuất ảnh xem trước bằng PowerPoint (PowerShell):
```
.\render.ps1 -pptx "$PWD\RanDumb_poster_24TNT.pptx" -png "$PWD\RanDumb_poster_24TNT_preview.png"
```
Phải truyền đường dẫn đầy đủ. Chạy không có tham số sẽ báo lỗi.

### In và nộp

Nhóm chỉ mở và sửa poster bằng **Microsoft PowerPoint** (bản Desktop). Canva, WPS và LibreOffice không hỗ trợ Office Math nên làm mất công thức, Canva còn có thể đổi khổ giấy. Không mở rồi lưu lại file bằng các phần mềm này.

- **Nộp Moodle:** nộp thẳng file `RanDumb_poster_24TNT.pptx` (đổi tên bản sao theo quy định nếu có).
- **In:** trong PowerPoint chọn File → Export → PDF. Công thức giữ nguyên dạng vector, in A2 sắc nét.

---

## 8. Checklist trước buổi seminar

- [ ] In **A2 dọc** (420 × 594 mm), chọn "Actual size / 100%", không chọn "Fit to page". Xem bản in thử A4 trước để kiểm tra màu và chữ nhỏ.
- [ ] Ba người đều nói trôi chảy bản 30 giây, và mỗi người nói được phần của mình trong khoảng 2 phút.
- [ ] Laptop mở sẵn: W&B project, GitHub repo, README mục "Phản biện và Empirics", và file pptx.
- [ ] Mỗi người đọc lại mục 5 và 6, nhất là câu "không quên là tốt chứ?" (stability–plasticity), E9 (dữ liệu tổng hợp), NCM 89% và decay.
- [ ] Nộp poster lên **Moodle** dưới dạng **một file pptx** (yêu cầu của đề), nộp bản PowerPoint gốc.
- [ ] Đọc thông báo nộp trên Moodle và **đổi tên file** đúng quy định (đợt nộp slide dùng dạng `ID.pptx`). Đổi tên một bản sao, không đổi tên file trong repo.
- [ ] Mở file lần cuối bằng PowerPoint, kiểm tra khổ A2 dọc (42 × 59,4 cm) và công thức còn nguyên.
- [ ] Chạy lại `verify_poster.py` lần cuối nếu đã sửa poster sau ngày 05/12/2026.
