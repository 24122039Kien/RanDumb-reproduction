# Theo dõi các phiên Kaggle phần Empirics

Sổ theo dõi các phiên Kaggle: 6 phiên theo bảng ở [empirics_run_guide.md](empirics_run_guide.md) mục 2b, cộng 3 phiên notebook 08 (phiên 7–9). Số liệu trong file được sinh bằng script đọc W&B API công khai (nhóm W&B theo notebook) và `Docs/e1-e8-B/e8b_summary.csv`, không gõ tay.

**Cập nhật lần cuối:** 05/12/2026

## 1. Tình trạng các phiên

| Phiên | Người | Notebook | Setting | Trạng thái | Kaggle | Run W&B | Kiểm tra |
|---|---|---|---|---|---|---|---|
| 1 | Đăng | 07 λ × D | `DATASETS = ["cifar10"]` | **Xong** | [07-dang](https://www.kaggle.com/code/bokinnguyn/07-dang) | 14/14 `finished` | Khớp E8-B 4/4 (lệch 0,00) |
| 2 | Kiên | 07 λ × D | `DATASETS = ["cifar100"]` | **Xong** | [07-empircs](https://www.kaggle.com/code/bokinnguyn/07-empircs) | 14/14 `finished` | Khớp E8-B 4/4 (lệch 0,00) |
| 3 | Huy | 06 biến đổi ảnh | `SEEDS = [0]` | **Xong** | [randumb-reproduction-notebook06](https://www.kaggle.com/code/phannguyngiahuy/randumb-reproduction-notebook06) | 1/1 `finished` | Ảnh sạch khớp E1 seed 0 (lệch 0,00) |
| 4 | Kiên | 05 drift | `SEEDS = [0]` | **Xong** | [randumb-05-empirics](https://www.kaggle.com/code/bokinnguyn/randumb-05-empirics) | 10/10 `finished` | Mốc `none` khớp E8-B (lệch 0,00) |
| 5 | Huy | 06 biến đổi ảnh | `SEEDS = [1, 2]` | **Xong** | [randumb-reproduction-notebook06](https://www.kaggle.com/code/phannguyngiahuy/randumb-reproduction-notebook06) | 2/2 `finished` (+1 run trùng) | Ảnh sạch khớp E1 seed 1, 2 (lệch 0,00) |
| 6 | Đăng | 05 drift | `SEEDS = [1, 2]` | **Xong** | [notebook05-dang](https://www.kaggle.com/code/phmhonghing/notebook05-dang) | 20/20 `finished` | Mốc `none` 50.32 / 50.16, gần seed 0 (50.04) |
| 7 | Kiên | 08 tăng cường dịch/xoay | `SEEDS = [0]`, `AUG_COPIES = 2` | **Xong** | [randumb-notebook8-kien](https://www.kaggle.com/code/bokinnguyn/randumb-notebook8-kien) | 1/1 `finished` ([car4s7in](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/car4s7in)) | Mốc 06 seed 0 khớp repo (52.18) |
| 8 | Đăng | 08 tăng cường dịch/xoay | `SEEDS = [1]`, `AUG_COPIES = 2` | **Xong** | [notebook8-dang](https://www.kaggle.com/code/phmhonghing/notebook8-dang) | 1/1 `finished` ([j8ndg8kr](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/j8ndg8kr)) | Mốc 06 seed 1 khớp repo (52.52) |
| 9 | Huy | 08 tăng cường dịch/xoay | `SEEDS = [2]`, `AUG_COPIES = 2` | **Xong** | [notebook8](https://www.kaggle.com/code/phannguyngiahuy/notebook8) | 1/1 `finished` ([a2kkhoav](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/a2kkhoav)) | Mốc 06 seed 2 khớp repo (52.38) |

Notebook 08 thử hướng khắc phục hạn chế 2 (tăng cường dịch ±4 px lặp biên và xoay ±15° khi học), mốc so sánh là kết quả 06 cùng seed đọc từ `Docs/empirics/shift-seed*/shift_runs.csv`. Ước lượng khoảng 30–35 phút mỗi seed trên T4; mọi seed phải dùng cùng `AUG_COPIES`. Gửi về: `shiftaug_runs.csv`, `shiftaug_summary.csv`, `shiftaug_effect.csv`, `run_ids.csv`, JSON và `fig_shiftaug.png`.

Tổng: 64/64 run dùng được, cộng 1 run trùng tên (seed 1 của 06, xem mục 7).

### File output đã tải về repo

Tải từ tab Output của Kaggle (API output công khai), đặt trong `Docs/empirics/`. Mỗi thư mục là một phiên, giữ nguyên tên file notebook ghi ra.

| Thư mục | Phiên | Nội dung | Đối chiếu với W&B |
|---|---|---|---|
| [empirics/lambda-d-cifar10/](empirics/lambda-d-cifar10/) | 1 | `lambda_d_runs.csv`, `lambda_d_gap.csv`, `run_ids.csv`, 14 JSON, `fig_lambda_d.png` | 14/14 dòng khớp `final_accuracy` |
| [empirics/lambda-d-cifar100/](empirics/lambda-d-cifar100/) | 2 | `lambda_d_runs.csv`, `lambda_d_gap.csv`, `run_ids.csv`, 14 JSON, `fig_lambda_d.png` | 14/14 dòng khớp `final_accuracy` |
| [empirics/shift-seed12/](empirics/shift-seed12/) | 5 | `shift_runs.csv`, `shift_summary.csv`, `run_ids.csv`, 2 JSON, `fig_shift.png` | 132/132 giá trị khớp |
| [empirics/shift-seed0/](empirics/shift-seed0/) | 3 | `shift_runs.csv`, `shift_summary.csv`, `run_ids.csv`, 1 JSON, `fig_shift.png` | 66/66 giá trị khớp |
| [empirics/drift-seed12/](empirics/drift-seed12/) | 6 | `drift_runs.csv`, `drift_summary.csv`, `run_ids.csv`, 20 JSON, `fig_drift.png` | 294/294 giá trị metric khớp |
| [empirics/drift-seed0/](empirics/drift-seed0/) | 4 | `drift_runs.csv`, `drift_summary.csv`, `run_ids.csv`, 10 JSON, `fig_drift.png` | 147/147 giá trị metric khớp |
| [empirics/shiftaug-seed0/](empirics/shiftaug-seed0/) | 7 | `shiftaug_runs.csv`, `shiftaug_summary.csv`, `shiftaug_effect.csv`, `run_ids.csv`, 1 JSON, `fig_shiftaug.png` | 42/42 giá trị khớp |
| [empirics/shiftaug-seed1/](empirics/shiftaug-seed1/) | 8 | như trên | 42/42 giá trị khớp |
| [empirics/shiftaug-seed2/](empirics/shiftaug-seed2/) | 9 | như trên | 42/42 giá trị khớp |

Hình trong các thư mục này là hình của từng phiên. Hình gộp cho poster sẽ vẽ lại từ các `*_runs.csv` khi đủ phiên.

## 2. Phiên 2: notebook 07, CIFAR-100

- Số run: 14, trạng thái: `finished`
- Commit code: `24853a2` (merge vào `main` ngày 04/12), `git_dirty = False`, GPU: Tesla T4
- Thời gian (giờ VN, theo W&B): 05/12 06:38 → 05/12 07:04, khoảng 26 phút cho cả phiên. Ước lượng 20–30 phút trong hướng dẫn là đúng.

### Kết quả

| D | λ cố định: acc (%) | run | λ tương đối: acc (%) | run | λ tương đối | tương đối − cố định | t tích lũy (s) | t giải (s) | VRAM đỉnh (GiB) |
|---|---|---|---|---|---|---|---|---|---|
| 1,000 | 21.39 | [bzeja882](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/bzeja882) | 21.18 | [h8wn25nt](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/h8wn25nt) | 4.89e-05 | -0.21 | 8.8 | 0.01 | 0.07 |
| 2,000 | 22.80 | [jaqf78ys](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/jaqf78ys) | 22.78 | [7poxbteo](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/7poxbteo) | 2.50e-05 | -0.02 | 14.3 | 0.03 | 0.13 |
| 5,000 | 24.47 | [3ipuif7h](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/3ipuif7h) | 24.47 | [ps4gn473](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/ps4gn473) | 1.00e-05 | +0.00 | 38.2 | 0.33 | 0.51 |
| 10,000 | 25.41 | [vyzr6bj4](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/vyzr6bj4) | 25.85 | [vaogzbsm](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/vaogzbsm) | 5.00e-06 | +0.44 | 116.7 | 1.70 | 1.75 |
| 15,000 | 25.99 | [b6xvfreh](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/b6xvfreh) | 26.42 | [nxrfkkdz](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/nxrfkkdz) | 3.33e-06 | +0.43 | 235.5 | 5.39 | 3.74 |
| 20,000 | 26.11 | [h42hw36i](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/h42hw36i) | 27.30 | [041twr6f](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/041twr6f) | 2.48e-06 | +1.19 | 393.5 | 12.34 | 6.47 |
| 25,000 | 25.94 | [8ditr4oo](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/8ditr4oo) | 27.26 | [430bal47](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/430bal47) | 2.00e-06 | +1.32 | 597.6 | 23.86 | 9.95 |

Thời gian và VRAM là của một lần tích lũy dùng chung cho cả hai cách đặt λ, nên cột lấy theo run λ cố định.

- Tăng từ D = 1.000 lên 25.000 (λ cố định): +4.55 điểm
- Tăng từ D = 1.000 lên 25.000 (λ tương đối): +6.08 điểm
- Độ dốc log-log `time_accumulate_s` từ D = 5.000 đến 25.000: 1.71 (lý thuyết 2 khi phần N·D² chiếm ưu thế; phần tạo đặc trưng N·d·D chỉ tăng bậc 1 nên kéo độ dốc xuống)
- Độ dốc log-log `time_solve_s` từ D = 5.000 đến 25.000: 2.65 (lý thuyết 3)
- Độ dốc log-log `peak_vram_gb` từ D = 5.000 đến 25.000: 1.85 (lý thuyết 2)

### Kiểm tra code với E8-B (seed 0, shrink = oas)

| D | cách đặt λ | E8-B | run E8-B | 07 | lệch |
|---|---|---|---|---|---|
| 5,000 | fixed | 24.47 | [xapu5k41](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/xapu5k41) | 24.47 | +0.00 |
| 5,000 | relative | 24.47 | [wfrrmhd0](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/wfrrmhd0) | 24.47 | +0.00 |
| 25,000 | fixed | 25.94 | [wxp5zmpn](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/wxp5zmpn) | 25.94 | +0.00 |
| 25,000 | relative | 27.26 | [o4ra6gkm](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/o4ra6gkm) | 27.26 | +0.00 |

### Nhận xét sơ bộ (1 seed)

- **Chênh lệch λ tương đối − λ cố định lớn dần theo D:** +0.44 ở D = 10.000, +1.32 ở D = 25.000. Cả hai cách đều đạt đỉnh ở D = 20.000 rồi giảm nhẹ ở D = 25.000 (λ cố định 26.11 → 25.94, λ tương đối 27.30 → 27.26), nên điểm đứng được là khoảng cách tăng theo D, không phải "chỉ λ cố định bão hòa". Kết quả này khớp lập luận rằng phương sai mỗi chiều RFF tỉ lệ 1/D, nên λ cố định thành điều chuẩn ngày càng mạnh khi D tăng.
- **Ở D nhỏ, λ tương đối kém hơn một chút** (−0.21 ở D = 1.000), vì α được hiệu chỉnh tại D = 5.000 nên ở D = 1.000 nó cho λ ≈ 4.9e-5, lớn hơn λ của bài. Khi đưa lên poster cần nói rõ điểm này, không viết "λ tương đối luôn tốt hơn".
- **So với Hình 3 của bài:** bài ghi CIFAR-100 tăng 7.0 điểm từ 1K lên 25K; λ cố định của nhóm tăng 4.55. Hai số khác cấu hình (E1 của nhóm ở D = 25.000 là 25.94 so với 28.6 của bài), nên chỉ so xu hướng, không so tuyệt đối.
- **Chi phí:** thời gian giải tăng theo bậc ≈ 2.65 và VRAM theo bậc ≈ 1.85, gần cận D³ và D². Dữ liệu này dùng được cho hạn chế về chi phí.

## 3. Phiên 1: notebook 07, CIFAR-10

- Số run: 14, trạng thái: `finished`
- Commit code: `24853a2`, `git_dirty = False`, GPU: Tesla T4
- Kaggle: [07-dang](https://www.kaggle.com/code/bokinnguyn/07-dang)
- Thời gian (giờ VN, theo W&B): 05/12 07:55 → 05/12 08:21, khoảng 26 phút cho cả phiên.

### Kết quả

| D | λ cố định: acc (%) | run | λ tương đối: acc (%) | run | λ tương đối | tương đối − cố định | t tích lũy (s) | t giải (s) | VRAM đỉnh (GiB) |
|---|---|---|---|---|---|---|---|---|---|
| 1,000 | 45.51 | [l1jfqr1x](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/l1jfqr1x) | 44.88 | [yoec1p2b](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/yoec1p2b) | 4.88e-05 | -0.63 | 5.5 | 0.01 | 0.07 |
| 2,000 | 48.05 | [quxks4f9](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/quxks4f9) | 47.36 | [8c6w36i6](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/8c6w36i6) | 2.51e-05 | -0.69 | 11.1 | 0.02 | 0.13 |
| 5,000 | 50.04 | [coao1z46](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/coao1z46) | 50.04 | [ld236qyt](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/ld236qyt) | 1.00e-05 | +0.00 | 34.8 | 0.33 | 0.50 |
| 10,000 | 51.39 | [3zzyfazo](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/3zzyfazo) | 52.08 | [seuv1qgo](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/seuv1qgo) | 5.00e-06 | +0.69 | 113.6 | 1.62 | 1.73 |
| 15,000 | 51.78 | [grgonl4y](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/grgonl4y) | 53.08 | [qnmn9468](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/qnmn9468) | 3.34e-06 | +1.30 | 232.4 | 5.17 | 3.71 |
| 20,000 | 52.24 | [nqw7qc6x](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/nqw7qc6x) | 54.77 | [vj1iocqs](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/vj1iocqs) | 2.48e-06 | +2.53 | 391.1 | 11.95 | 6.43 |
| 25,000 | 52.18 | [4p7e6hh2](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/4p7e6hh2) | 54.36 | [hmxqcq9h](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/hmxqcq9h) | 2.00e-06 | +2.18 | 594.1 | 23.21 | 9.90 |

- Tăng từ D = 1.000 lên 25.000 (λ cố định): +6.67 điểm
- Tăng từ D = 1.000 lên 25.000 (λ tương đối): +9.48 điểm
- Độ dốc log-log `time_accumulate_s` từ D = 5.000 đến 25.000: 1.76 (lý thuyết 2 khi phần N·D² chiếm ưu thế)
- Độ dốc log-log `time_solve_s` từ D = 5.000 đến 25.000: 2.64 (lý thuyết 3)
- Độ dốc log-log `peak_vram_gb` từ D = 5.000 đến 25.000: 1.86 (lý thuyết 2)

### Kiểm tra code với E8-B (seed 0, shrink = oas)

| D | cách đặt λ | E8-B | run E8-B | 07 | lệch |
|---|---|---|---|---|---|
| 5,000 | fixed | 50.04 | [fko9ubv1](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/fko9ubv1) | 50.04 | +0.00 |
| 5,000 | relative | 50.04 | [l7oqvqvv](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/l7oqvqvv) | 50.04 | +0.00 |
| 25,000 | fixed | 52.18 | [t2wnwvb4](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/t2wnwvb4) | 52.18 | +0.00 |
| 25,000 | relative | 54.36 | [mkmovd2g](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/mkmovd2g) | 54.36 | +0.00 |

### Nhận xét sơ bộ (1 seed)

- **Chênh lệch λ tương đối − λ cố định tăng theo D, giống CIFAR-100:** −0.63 ở D = 1.000, +0.69 ở D = 10.000, +2.53 ở D = 20.000, +2.18 ở D = 25.000 (điểm cuối giảm nhẹ, nên là xu hướng tăng chứ không tăng đều). Mức chênh trên CIFAR-10 lớn hơn CIFAR-100 (+1.32 ở D = 25.000).
- **Cả hai cách đặt λ đều đạt đỉnh ở D = 20.000** rồi giảm nhẹ ở D = 25.000 (λ cố định 52.24 → 52.18, λ tương đối 54.77 → 54.36). Vì vậy không nên viết "λ cố định bão hòa còn λ tương đối thì không"; bằng chứng đứng được là **khoảng cách giữa hai cách tăng theo D**.
- **So với Hình 3 của bài:** bài ghi CIFAR-10 tăng 10.4 điểm từ 1K lên 25K; λ cố định của nhóm tăng 6.67, λ tương đối tăng 9.48. Chỉ so xu hướng (cấu hình khác bài, E1 của nhóm 52.18 so với 55.6).
- **Chi phí:** độ dốc thời gian giải 2.64, VRAM 1.86, gần như trùng CIFAR-100 (2.65, 1.85), đúng vì chi phí phụ thuộc D chứ không phụ thuộc số lớp.

## 4. Phiên 4: notebook 05, drift, CIFAR-10 seed 0

- Số run: 10, trạng thái: `finished`
- Commit code: `24853a2`, `git_dirty = False`, GPU: Tesla T4
- Thời gian (giờ VN, theo W&B): 05/12 07:11 → 05/12 07:25, khoảng 14 phút cho cả phiên
- Cấu hình: D = 5.000, λ = 1e-5, OAS, flip, 10 giai đoạn, drift tăng tuyến tính tới mức cuối
- **Kiểm tra code:** mốc `none` của RanDumb gốc là 50.04, bằng E8-B CIFAR-10 D = 5.000 λ cố định ([fko9ubv1](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/fko9ubv1), 50.04). Đúng như mong đợi: không có drift thì luồng 10 giai đoạn cho cùng thống kê với chạy một lần.

"Cuối" là độ chính xác trên tập test theo phân bố cuối luồng; "cũ" là trên tập test theo phân bố ban đầu.

| Drift | Mức | RanDumb gốc: cuối / cũ | β = 0.5: cuối / cũ | β = 0.8: cuối / cũ | run |
|---|---|---|---|---|---|
| none | – | 50.04 / 50.04 | 48.16 / 48.16 | 49.83 / 49.83 | [eet90gou](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/eet90gou) |
| concept | 1 | 45.76 / 46.47 | 47.96 / 39.89 | 49.26 / 42.17 | [rihcbxuc](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/rihcbxuc) |
| concept | 2 | 39.94 / 39.94 | 47.64 / 28.78 | 48.67 / 31.07 | [gwdl0igk](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/gwdl0igk) |
| concept | 3 | 35.63 / 35.91 | 47.27 / 21.24 | 47.74 / 23.88 | [9qd0qyzo](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/9qd0qyzo) |
| concept | 4 | 31.93 / 31.05 | 47.11 / 13.92 | 46.83 / 16.25 | [q24z82ho](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/q24z82ho) |
| concept | 5 | 28.81 / 27.80 | 47.25 / 8.35 | 46.74 / 10.32 | [izpdataw](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/izpdataw) |
| covariate | 30 | 44.52 / 47.70 | 45.43 / 39.71 | 45.33 / 45.48 | [oykvajg4](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/oykvajg4) |
| covariate | 60 | 39.90 / 45.54 | 44.25 / 32.37 | 42.67 / 42.20 | [majyjoar](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/majyjoar) |
| covariate | 90 | 36.91 / 42.77 | 41.26 / 22.63 | 40.17 / 36.39 | [cgya0jnz](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/cgya0jnz) |
| covariate | 180 | 40.21 / 39.86 | 46.17 / 22.22 | 45.04 / 27.88 | [aakdxs4x](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/aakdxs4x) |

Lớp bị đổi nhãn và lớp giữ nguyên (drift concept, độ chính xác trên phân bố cuối, đổi / giữ). Ở mức 5 mọi lớp đều bị đổi nên không có cột "giữ":

| Mức | RanDumb gốc | β = 0.5 | β = 0.8 |
|---|---|---|---|
| 1 | 18.05 / 52.69 | 43.65 / 49.04 | 39.60 / 51.67 |
| 2 | 23.88 / 50.65 | 49.92 / 46.12 | 47.48 / 49.47 |
| 3 | 24.33 / 52.57 | 48.22 / 45.85 | 46.05 / 50.27 |
| 4 | 28.45 / 45.85 | 49.47 / 37.65 | 47.89 / 42.60 |
| 5 | 28.81 / – | 47.25 / – | 46.74 / – |

- Thời gian mỗi run (luồng 10 giai đoạn, cả 3 phương pháp): 77–83 s

### Nhận xét sơ bộ (1 seed)

- **Drift concept là bằng chứng mạnh nhất:** RanDumb gốc giảm từ 50.04 xuống 28.81 khi đổi nhãn đủ 5 cặp lớp, còn bản có hệ số quên β = 0.5 gần như giữ nguyên (47.25). Bảng đổi / giữ cho thấy nguyên nhân: ở mức 1, các lớp bị đổi nhãn chỉ đạt 18.05 với RanDumb gốc, so với 43.65 khi có hệ số quên. Thống kê tích lũy vẫn giữ trung bình lớp của dữ liệu cũ.
- **Cái giá của hệ số quên:** độ chính xác trên phân bố cũ giảm mạnh (β = 0.5: 8.35 ở mức 5), và khi không có drift thì thấp hơn RanDumb gốc (48.16 so với 50.04). Đây là đánh đổi giữa thích nghi và nhớ, cần nói rõ trên poster.
- **Drift covariate cùng xu hướng nhưng yếu hơn**, và **không đơn điệu**: RanDumb gốc ở 180° (40.21) cao hơn ở 90° (36.91). Chưa có giải thích kiểm chứng được, và với 1 seed cũng chưa biết đây là xu hướng thật hay nhiễu. Một giả thuyết cần kiểm tra: ảnh xoay 180° chỉ đảo vị trí theo cả hai trục, nên bố cục màu (trời, nền) gần ảnh gốc hơn ảnh xoay 90°. Tạm thời nên dùng drift concept làm hình chính, đợi seed 1, 2 rồi mới kết luận phần covariate. **Cập nhật:** seed 1, 2 cho cùng hiện tượng, xem mục 5.

## 5. Phiên 6: notebook 05, drift, CIFAR-10 seed 1, 2 và tổng hợp 3 seed

- Số run: 20, trạng thái: `finished`, không có tên run trùng trên W&B
- Commit code: `24853a2`, `git_dirty = False`, GPU: Tesla T4
- Kaggle: [notebook05-dang](https://www.kaggle.com/code/phmhonghing/notebook05-dang) (tài khoản Kaggle khác, cùng W&B project)
- Thời gian (giờ VN, theo W&B): 05/12 08:14 → 05/12 08:44, khoảng 29 phút cho 2 seed
- `drift_runs.csv` của phiên khớp W&B 294/294 giá trị metric. Danh sách run từng seed nằm trong [empirics/drift-seed12/run_ids.csv](empirics/drift-seed12/run_ids.csv).
- **Kiểm tra code:** seed 1, 2 không có số đối chiếu (E8-B chỉ chạy seed 0). Mốc `none` của RanDumb gốc theo seed: seed 0 là 50.04, seed 1 là 50.32, seed 2 là 50.16, chênh nhau dưới 0,3 điểm, hợp lý cho dao động do seed.

Bảng dưới gộp `drift-seed0/drift_runs.csv` và `drift-seed12/drift_runs.csv` bằng script, độ lệch chuẩn tính với ddof = 1.

Độ chính xác trên phân bố cuối (%, trung bình ± độ lệch chuẩn qua 3 seed):

| Drift | Mức | RanDumb gốc | β = 0.5 | β = 0.8 |
|---|---|---|---|---|
| none | – | 50.17 ± 0.14 | 48.35 ± 0.17 | 50.02 ± 0.17 |
| concept | 1 | 45.83 ± 1.25 | 48.14 ± 0.16 | 49.08 ± 0.30 |
| concept | 2 | 40.70 ± 1.18 | 47.93 ± 0.25 | 48.21 ± 0.48 |
| concept | 3 | 36.34 ± 0.86 | 47.72 ± 0.39 | 47.32 ± 0.39 |
| concept | 4 | 32.47 ± 0.75 | 47.47 ± 0.36 | 46.84 ± 0.44 |
| concept | 5 | 27.81 ± 0.86 | 47.45 ± 0.20 | 46.50 ± 0.62 |
| covariate | 30 | 44.49 ± 0.07 | 45.19 ± 0.24 | 45.50 ± 0.15 |
| covariate | 60 | 39.74 ± 0.24 | 43.82 ± 0.44 | 42.66 ± 0.37 |
| covariate | 90 | 36.73 ± 0.30 | 41.17 ± 0.20 | 40.45 ± 0.48 |
| covariate | 180 | 39.64 ± 0.66 | 45.69 ± 0.45 | 44.46 ± 0.57 |

Độ chính xác trên phân bố cũ (%, trung bình ± độ lệch chuẩn qua 3 seed):

| Drift | Mức | RanDumb gốc | β = 0.5 | β = 0.8 |
|---|---|---|---|---|
| none | – | 50.17 ± 0.14 | 48.35 ± 0.17 | 50.02 ± 0.17 |
| concept | 1 | 46.02 ± 1.63 | 40.23 ± 2.37 | 42.22 ± 2.63 |
| concept | 2 | 40.28 ± 0.32 | 30.45 ± 1.52 | 32.53 ± 1.32 |
| concept | 3 | 35.98 ± 1.53 | 22.86 ± 2.47 | 25.00 ± 2.34 |
| concept | 4 | 31.82 ± 1.01 | 15.42 ± 1.45 | 17.53 ± 1.39 |
| concept | 5 | 27.20 ± 1.68 | 7.43 ± 1.66 | 9.16 ± 2.00 |
| covariate | 30 | 47.18 ± 0.49 | 39.20 ± 0.69 | 44.94 ± 0.75 |
| covariate | 60 | 45.37 ± 0.32 | 32.52 ± 0.27 | 42.20 ± 0.25 |
| covariate | 90 | 42.84 ± 0.29 | 23.16 ± 0.46 | 35.95 ± 0.39 |
| covariate | 180 | 39.94 ± 0.08 | 22.47 ± 0.22 | 28.18 ± 0.26 |

RanDumb gốc, drift covariate, phân bố cuối, theo từng seed:

```
level    30     60     90     180
seed                             
0      44.52  39.90  36.91  40.21
1      44.55  39.46  36.39  38.92
2      44.41  39.86  36.90  39.78

```

### Nhận xét (3 seed)

- **Drift concept đứng vững qua 3 seed:** RanDumb gốc giảm từ 50.17 ± 0.14 xuống 27.81 ± 0.86 ở mức 5; β = 0.5 giữ 47.45 ± 0.20. Khoảng cách lớn hơn nhiều so với độ lệch chuẩn, nên dùng được làm hình chính trên poster.
- **Đánh đổi của hệ số quên cũng ổn định:** trên phân bố cũ, β = 0.5 còn 7.43 ± 1.66 ở mức 5 (RanDumb gốc 27.20 ± 1.68); khi không có drift, β = 0.5 thấp hơn RanDumb gốc 1.82 điểm (48.35 so với 50.17).
- **Hiện tượng 180° cao hơn 90° lặp lại ở cả 3 seed** (bảng theo seed ở trên), nên không phải nhiễu. Vẫn chưa có giải thích kiểm chứng được; nếu đưa covariate lên poster thì chỉ nên nói xu hướng ở 30°–90° và ghi rõ điểm 180° là quan sát chưa giải thích.

## 6. Phiên 3: notebook 06, biến đổi ảnh test, CIFAR-10 seed 0

- Run: [jk3u75x7](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/jk3u75x7) (`Emp-shift-cifar10-D25000-seed0`), trạng thái `finished`. Mọi mức biến đổi nằm trong một run, mỗi mức là một metric `randumb/<biến đổi>/<mức>` hoặc `ncm_pixel/<biến đổi>/<mức>`.
- Commit code: `24853a2`, `git_dirty = False`, GPU: Tesla T4
- Kaggle: [randumb-reproduction-notebook06](https://www.kaggle.com/code/phannguyngiahuy/randumb-reproduction-notebook06)
- Thời gian: phần học 602 s (theo log Kaggle); run W&B được ghi lúc 05/12 08:46 giờ VN, sau khi tính xong.
- `shift_runs.csv` của phiên khớp W&B 66/66 giá trị.
- **Kiểm tra code:** log Kaggle in `ảnh sạch 52.18% (E1 52.18, x3s3o6nj, lệch -0.00)`. Ảnh sạch khớp E1 seed 0 ([x3s3o6nj](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/x3s3o6nj)).
- Cấu hình: D = 25.000, λ = 1e-5, OAS, flip, giống E1. Đường so sánh là NCM trên pixel (không có RFF, không khử tương quan).

Seed: [0]. Mỗi ô: độ chính xác % (giữ lại % so với ảnh sạch cùng phương pháp).

**Dịch (k, k) px, điền đen**

| Mức | RanDumb | NCM trên pixel |
|---|---|---|
| 0 | 52.18 (100.0%) | 30.22 (100.0%) |
| 1 | 42.25 (81.0%) | 27.56 (91.2%) |
| 2 | 28.77 (55.1%) | 20.48 (67.8%) |
| 3 | 21.65 (41.5%) | 14.57 (48.2%) |
| 4 | 18.08 (34.6%) | 11.48 (38.0%) |
| 6 | 13.87 (26.6%) | 10.24 (33.9%) |
| 8 | 14.44 (27.7%) | 10.09 (33.4%) |

**Dịch (k, k) px, lặp biên**

| Mức | RanDumb | NCM trên pixel |
|---|---|---|
| 0 | 52.18 (100.0%) | 30.22 (100.0%) |
| 1 | 50.55 (96.9%) | 29.91 (99.0%) |
| 2 | 46.51 (89.1%) | 29.04 (96.1%) |
| 3 | 41.41 (79.4%) | 28.08 (92.9%) |
| 4 | 36.12 (69.2%) | 26.95 (89.2%) |
| 6 | 28.08 (53.8%) | 24.44 (80.9%) |
| 8 | 23.62 (45.3%) | 22.19 (73.4%) |

**Xoay (độ)**

| Mức | RanDumb | NCM trên pixel |
|---|---|---|
| 0 | 52.18 (100.0%) | 30.22 (100.0%) |
| 5 | 45.74 (87.7%) | 29.48 (97.6%) |
| 10 | 39.13 (75.0%) | 26.75 (88.5%) |
| 15 | 32.56 (62.4%) | 23.84 (78.9%) |
| 30 | 20.64 (39.6%) | 18.45 (61.1%) |
| 45 | 17.06 (32.7%) | 16.83 (55.7%) |
| 90 | 21.64 (41.5%) | 21.77 (72.0%) |

**Cộng độ sáng (thang 0–1)**

| Mức | RanDumb | NCM trên pixel |
|---|---|---|
| -0.3 | 46.34 (88.8%) | 28.09 (93.0%) |
| -0.2 | 50.55 (96.9%) | 29.21 (96.7%) |
| -0.1 | 52.79 (101.2%) | 29.89 (98.9%) |
| 0 | 52.18 (100.0%) | 30.22 (100.0%) |
| 0.1 | 49.39 (94.7%) | 30.38 (100.5%) |
| 0.2 | 43.92 (84.2%) | 29.86 (98.8%) |
| 0.3 | 37.34 (71.6%) | 27.52 (91.1%) |

**Nhân hệ số**

| Mức | RanDumb | NCM trên pixel |
|---|---|---|
| 0.5 | 52.30 (100.2%) | 30.19 (99.9%) |
| 0.75 | 52.23 (100.1%) | 30.24 (100.1%) |
| 1 | 52.18 (100.0%) | 30.22 (100.0%) |
| 1.25 | 51.49 (98.7%) | 30.58 (101.2%) |
| 1.5 | 49.30 (94.5%) | 30.89 (102.2%) |

### Nhận xét sơ bộ (1 seed)

- **RFF trên pixel nhạy với dịch ảnh hơn chính pixel thô.** Dùng bản lặp biên để tách hiệu ứng dịch khỏi hiệu ứng viền đen: dịch 4 px, RanDumb giữ 69.2% độ chính xác, NCM trên pixel giữ 89.2%; dịch 8 px là 45.3% so với 73.4%. RanDumb vẫn cao hơn về số tuyệt đối ở mọi mức, nhưng lợi thế co lại từ 21.96 điểm (ảnh sạch) xuống 1.43 điểm (dịch 8 px).
- **Xoay cũng cho cùng xu hướng:** xoay 15°, RanDumb giữ 62.4%, NCM giữ 78.9%. Ở 45° hai phương pháp gần bằng nhau (17.06 và 16.83). Xoay 90° cao hơn xoay 45° ở cả hai phương pháp, có thể vì xoay 90° không tạo góc đen; điều này giống hiện tượng 180° cao hơn 90° ở notebook 05, nhưng mình chưa kiểm chứng.
- **Bản điền đen giảm mạnh hơn bản lặp biên** (dịch 1 px: 81.0% so với 96.9% với RanDumb), cho thấy viền đen tự nó gây hại thêm vì làm đổi chuẩn L2 của ảnh. Khi đưa lên poster nên dùng bản lặp biên để nói về tính không bất biến với dịch chuyển, tránh lẫn hai hiệu ứng.
- **Nhân hệ số ≤ 1 không đổi độ chính xác** (100.2%, 100.1%), đúng như dự đoán vì chuẩn hóa L2 khử phép nhân. Chỉ giảm khi hệ số > 1, do pixel bị cắt ở 1. Đây là kiểm tra tính chất của chuẩn hóa, không phải hạn chế.
- **Cộng độ sáng làm RanDumb giảm nhiều hơn NCM**, nhất là chiều sáng lên (+0.3: 71.6% so với 91.1%), vì phép cộng không bị chuẩn hóa L2 khử.

## 7. Phiên 5: notebook 06, seed 1, 2 và tổng hợp 3 seed

- Run dùng: seed 1 [qf8vbgw5](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/qf8vbgw5), seed 2 [zt3o823e](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/zt3o823e), đều `finished`, commit `24853a2`, `git_dirty = False`, Tesla T4.
- Kaggle: cùng notebook [randumb-reproduction-notebook06](https://www.kaggle.com/code/phannguyngiahuy/randumb-reproduction-notebook06), phiên bản chạy seed 1, 2.
- **Run trùng tên:** seed 1 được log hai lần, [gk20g6c8](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/gk20g6c8) (05/12 09:54 giờ VN) và [qf8vbgw5](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/qf8vbgw5) (10:17). Hai run có 67/67 metric giống hệt nhau (lệch 0). Theo hướng dẫn, dùng run mới nhất `qf8vbgw5` (cũng là run trong `run_ids.csv` của Kaggle); `gk20g6c8` để nguyên, không xóa.
- `shift_runs.csv` của phiên khớp W&B 132/132 giá trị.
- **Kiểm tra code:** log Kaggle in `ảnh sạch 52.52% (E1 52.52, ffpn5wnz, lệch +0.00)` và `ảnh sạch 52.38% (E1 52.38, qq04qkbw, lệch +0.00)`. Trung bình ảnh sạch 3 seed là 52.36 ± 0.17, đúng bằng E1 CIFAR-10.
- NCM trên pixel có độ lệch chuẩn 0 vì không có thành phần ngẫu nhiên (không RFF, dùng toàn bộ tập huấn luyện).

Bảng dưới gộp `shift-seed0/shift_runs.csv` và `shift-seed12/shift_runs.csv` bằng script.

Seed: [0, 1, 2]. Mỗi ô: độ chính xác % (trung bình ± độ lệch chuẩn qua seed khi có nhiều seed; giữ lại % so với ảnh sạch cùng phương pháp).

**Dịch (k, k) px, điền đen**

| Mức | RanDumb | NCM trên pixel |
|---|---|---|
| 0 | 52.36 ± 0.17 (100.0%) | 30.22 ± 0.00 (100.0%) |
| 1 | 42.57 ± 0.30 (81.3%) | 27.56 ± 0.00 (91.2%) |
| 2 | 28.92 ± 0.68 (55.2%) | 20.48 ± 0.00 (67.8%) |
| 3 | 21.23 ± 0.37 (40.5%) | 14.57 ± 0.00 (48.2%) |
| 4 | 18.10 ± 0.07 (34.6%) | 11.48 ± 0.00 (38.0%) |
| 6 | 14.02 ± 0.37 (26.8%) | 10.24 ± 0.00 (33.9%) |
| 8 | 14.42 ± 0.20 (27.5%) | 10.09 ± 0.00 (33.4%) |

**Dịch (k, k) px, lặp biên**

| Mức | RanDumb | NCM trên pixel |
|---|---|---|
| 0 | 52.36 ± 0.17 (100.0%) | 30.22 ± 0.00 (100.0%) |
| 1 | 50.55 ± 0.02 (96.6%) | 29.91 ± 0.00 (99.0%) |
| 2 | 46.40 ± 0.11 (88.6%) | 29.04 ± 0.00 (96.1%) |
| 3 | 41.42 ± 0.08 (79.1%) | 28.08 ± 0.00 (92.9%) |
| 4 | 36.11 ± 0.16 (69.0%) | 26.95 ± 0.00 (89.2%) |
| 6 | 28.06 ± 0.13 (53.6%) | 24.44 ± 0.00 (80.9%) |
| 8 | 23.56 ± 0.14 (45.0%) | 22.19 ± 0.00 (73.4%) |

**Xoay (độ)**

| Mức | RanDumb | NCM trên pixel |
|---|---|---|
| 0 | 52.36 ± 0.17 (100.0%) | 30.22 ± 0.00 (100.0%) |
| 5 | 45.89 ± 0.27 (87.7%) | 29.48 ± 0.00 (97.6%) |
| 10 | 39.70 ± 0.79 (75.8%) | 26.75 ± 0.00 (88.5%) |
| 15 | 32.85 ± 0.63 (62.7%) | 23.84 ± 0.00 (78.9%) |
| 30 | 22.20 ± 1.45 (42.4%) | 18.45 ± 0.00 (61.1%) |
| 45 | 17.88 ± 0.84 (34.2%) | 16.83 ± 0.00 (55.7%) |
| 90 | 21.63 ± 0.02 (41.3%) | 21.77 ± 0.00 (72.0%) |

**Cộng độ sáng (thang 0–1)**

| Mức | RanDumb | NCM trên pixel |
|---|---|---|
| -0.3 | 46.48 ± 0.19 (88.8%) | 28.09 ± 0.00 (93.0%) |
| -0.2 | 50.89 ± 0.34 (97.2%) | 29.21 ± 0.00 (96.7%) |
| -0.1 | 52.91 ± 0.18 (101.1%) | 29.89 ± 0.00 (98.9%) |
| 0 | 52.36 ± 0.17 (100.0%) | 30.22 ± 0.00 (100.0%) |
| 0.1 | 49.47 ± 0.16 (94.5%) | 30.38 ± 0.00 (100.5%) |
| 0.2 | 44.05 ± 0.17 (84.1%) | 29.86 ± 0.00 (98.8%) |
| 0.3 | 37.35 ± 0.10 (71.3%) | 27.52 ± 0.00 (91.1%) |

**Nhân hệ số**

| Mức | RanDumb | NCM trên pixel |
|---|---|---|
| 0.5 | 52.35 ± 0.06 (100.0%) | 30.19 ± 0.00 (99.9%) |
| 0.75 | 52.36 ± 0.12 (100.0%) | 30.24 ± 0.00 (100.1%) |
| 1 | 52.36 ± 0.17 (100.0%) | 30.22 ± 0.00 (100.0%) |
| 1.25 | 51.53 ± 0.16 (98.4%) | 30.58 ± 0.00 (101.2%) |
| 1.5 | 49.24 ± 0.10 (94.0%) | 30.89 ± 0.00 (102.2%) |

### Nhận xét (3 seed)

- Mọi kết luận ở mục 6 giữ nguyên với 3 seed. Độ lệch chuẩn của RanDumb nhỏ (tối đa 1.45 điểm, ở xoay 30°), nhỏ hơn nhiều so với khoảng cách giữa hai phương pháp.
- Dịch lặp biên 8 px: RanDumb giữ 45.0%, NCM trên pixel giữ 73.4%; khoảng cách tuyệt đối co từ 22.14 điểm (ảnh sạch) xuống 1.37 điểm.

## 8. Phiên 7, 8, 9: notebook 08, tăng cường dịch/xoay, CIFAR-10 seed 0, 1, 2

- Run dùng: seed 0 [car4s7in](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/car4s7in), seed 1 [j8ndg8kr](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/j8ndg8kr), seed 2 [a2kkhoav](https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/a2kkhoav), nhóm W&B `Emp-shiftaug`. Cả ba `finished`, commit `7dff32f`, `git_dirty = False`, Tesla T4, 78/78 test pass trên Kaggle.
- Cấu hình: D = 25.000, `AUG_COPIES = 2` (mỗi ảnh học thêm 2 bản xoay U[−15°, 15°] rồi dịch nguyên pixel trong [−4, 4]², lặp biên), tổng 300.000 mẫu mỗi run, học 1750–1860 s.
- **Kiểm tra:** `shiftaug_runs.csv` của mỗi phiên khớp summary trên W&B 42/42 giá trị (126/126 cho cả ba). Mốc 06 notebook dùng trên Kaggle trùng `Docs/empirics/shift-seed*/shift_runs.csv` trong repo; `shiftaug_effect.csv` khớp phép trừ tính lại từ hai file CSV.

Bảng dưới ghép `shiftaug-seed*/shiftaug_runs.csv` với `shift-seed*/shift_runs.csv` theo seed bằng script. Mỗi ô: trung bình ± độ lệch chuẩn qua 3 seed; "Chênh" là (08 − 06) tính theo từng seed rồi lấy trung bình.

**Dịch (k, k) px, lặp biên**

| Mức | RanDumb 06 | RanDumb + tăng cường | Chênh | NCM pixel + tăng cường | Chênh |
|---|---|---|---|---|---|
| 0 | 52.36 ± 0.17 | 51.25 ± 0.17 | -1.11 ± 0.26 | 29.40 ± 0.06 | -0.82 ± 0.06 |
| 1 | 50.55 ± 0.02 | 49.89 ± 0.21 | -0.66 ± 0.22 | 28.69 ± 0.13 | -1.22 ± 0.13 |
| 2 | 46.40 ± 0.11 | 46.99 ± 0.37 | +0.60 ± 0.44 | 28.26 ± 0.09 | -0.78 ± 0.09 |
| 3 | 41.42 ± 0.08 | 42.92 ± 0.28 | +1.50 ± 0.36 | 27.62 ± 0.07 | -0.46 ± 0.07 |
| 4 | 36.11 ± 0.16 | 38.18 ± 0.23 | +2.07 ± 0.24 | 26.42 ± 0.11 | -0.53 ± 0.11 |
| 6 | 28.06 ± 0.13 | 30.29 ± 0.15 | +2.23 ± 0.28 | 24.15 ± 0.05 | -0.29 ± 0.05 |
| 8 | 23.56 ± 0.14 | 24.97 ± 0.12 | +1.41 ± 0.04 | 22.67 ± 0.02 | +0.48 ± 0.02 |

**Dịch (k, k) px, điền đen**

| Mức | RanDumb 06 | RanDumb + tăng cường | Chênh | NCM pixel + tăng cường | Chênh |
|---|---|---|---|---|---|
| 0 | 52.36 ± 0.17 | 51.25 ± 0.17 | -1.11 ± 0.26 | 29.40 ± 0.06 | -0.82 ± 0.06 |
| 1 | 42.57 ± 0.30 | 43.44 ± 0.92 | +0.86 ± 0.74 | 29.81 ± 0.09 | +2.25 ± 0.09 |
| 2 | 28.92 ± 0.68 | 37.99 ± 0.46 | +9.07 ± 0.24 | 25.20 ± 0.20 | +4.72 ± 0.20 |
| 3 | 21.23 ± 0.37 | 31.03 ± 1.16 | +9.80 ± 1.16 | 18.67 ± 0.21 | +4.10 ± 0.21 |
| 4 | 18.10 ± 0.07 | 28.29 ± 0.83 | +10.20 ± 0.76 | 13.91 ± 0.11 | +2.43 ± 0.11 |
| 6 | 14.02 ± 0.37 | 19.57 ± 0.94 | +5.55 ± 0.59 | 10.73 ± 0.04 | +0.49 ± 0.04 |
| 8 | 14.42 ± 0.20 | 15.60 ± 0.28 | +1.19 ± 0.32 | 10.38 ± 0.05 | +0.29 ± 0.05 |

**Xoay (độ)**

| Mức | RanDumb 06 | RanDumb + tăng cường | Chênh | NCM pixel + tăng cường | Chênh |
|---|---|---|---|---|---|
| 0 | 52.36 ± 0.17 | 51.25 ± 0.17 | -1.11 ± 0.26 | 29.40 ± 0.06 | -0.82 ± 0.06 |
| 5 | 45.89 ± 0.27 | 50.12 ± 0.40 | +4.22 ± 0.27 | 29.78 ± 0.05 | +0.30 ± 0.05 |
| 10 | 39.70 ± 0.79 | 49.09 ± 0.13 | +9.39 ± 0.70 | 29.62 ± 0.06 | +2.87 ± 0.06 |
| 15 | 32.85 ± 0.63 | 47.43 ± 0.27 | +14.58 ± 0.69 | 28.43 ± 0.02 | +4.59 ± 0.02 |
| 30 | 22.20 ± 1.45 | 39.46 ± 0.68 | +17.26 ± 0.89 | 23.45 ± 0.07 | +5.00 ± 0.07 |
| 45 | 17.88 ± 0.84 | 29.26 ± 0.57 | +11.38 ± 1.40 | 20.94 ± 0.01 | +4.11 ± 0.01 |
| 90 | 21.63 ± 0.02 | 22.27 ± 0.08 | +0.64 ± 0.08 | 22.10 ± 0.03 | +0.33 ± 0.03 |

### Nhận xét (3 seed)

- **Xoay:** tăng cường sửa được phần lớn. Xoay 15° từ 32.85 lên 47.43 (+14.58 ± 0.69); ngoài khoảng đã học, xoay 30° vẫn +17.26. Xoay 90° gần như không đổi.
- **Dịch lặp biên (phép dịch dùng trên poster):** chỉ cải thiện ít, 4 px +2.07 ± 0.24. RanDumb + tăng cường giữ 74.5% độ chính xác ảnh sạch ở 4 px (06: 69.0%). Hạn chế 2 vẫn đứng.
- **Dịch điền đen:** cải thiện +9 đến +10 điểm ở 2–4 px, dù lúc học chỉ dịch lặp biên. Có thể do ảnh xoay khi học có góc điền đen; chưa kiểm chứng riêng.
- **Cái giá:** ảnh sạch giảm 1.11 ± 0.26 điểm. NCM trên pixel cũng giảm 0.82 trên ảnh sạch.

## 9. Việc tiếp theo

- [x] Phiên 1 (Đăng): 07 CIFAR-10.
- [x] Phiên 3 (Huy): 06 seed 0.
- [x] Phiên 4 (Kiên): 05 seed 0.
- [x] Phiên 6 (Đăng): 05 seed 1, 2.
- [x] Phiên 5 (Huy): 06 seed 1, 2.
- [x] Vẽ hình gộp từ CSV và chọn 2 hạn chế cho poster (drift, dịch chuyển ảnh). λ × D ghi trong README, mục "Phản biện và Empirics".
- [x] Phiên 7, 8, 9 (Kiên, Đăng, Huy): 08 seed 0, 1, 2. Poster đã thêm đường "RanDumb + tăng cường" và khung Hướng 2.
