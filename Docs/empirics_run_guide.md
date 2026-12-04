# Chạy notebook Empirics và lấy ID run W&B

Hướng dẫn cho người chạy `notebooks/05_empirics_drift.ipynb`, `06_empirics_shift.ipynb`, `07_empirics_lambda_d.ipynb` trên Kaggle, và cách gửi ID run để tổng hợp số liệu cho poster và README.

## 1. ID run là gì

Mỗi run W&B có một link dạng:

```
https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT/runs/x3s3o6nj
                                                                                                  ^^^^^^^^
                                                                                                  ID run
```

**ID run** là đoạn 8 ký tự cuối, sau `/runs/`. Tên run (ví dụ `Emp-drift-cifar10-concept3-seed1`) là tên dễ đọc do notebook đặt. Hai run có thể trùng tên nếu chạy lại, nhưng ID thì không bao giờ trùng. Vì vậy poster và README dẫn link theo **ID**.

## 2. Mỗi notebook tạo ra những run nào

| Notebook | Nhóm W&B (Group) | Số run | Mẫu tên run |
|---|---|---|---|
| 05 drift | `Emp-drift` | 30 (10 mức × 3 seed) | `Emp-drift-cifar10-none-seed0`, `...-concept1-seed0` … `concept5`, `...-covariate30-seed0` … `covariate180` |
| 06 biến đổi ảnh | `Emp-shift` | 1 mỗi seed (mặc định chỉ seed 0) | `Emp-shift-cifar10-D25000-seed0` |
| 07 λ × D | `Emp-lambdaD` | 28 (2 dataset × 7 D × 2 cách đặt λ) | `Emp-lamD-cifar10-D1000-fixed-seed0`, `...-relative-seed0` |

Mọi run đều có thẻ `lab:empirics`. Chế độ chạy thử (`SMOKE = True`) **không** tạo run W&B nào.

## 2b. Chia phiên Kaggle cho 3 người

Mỗi người chạy trên tài khoản Kaggle của mình, các phiên chạy song song được. Mọi tài khoản dùng chung một W&B project (Secret `WANDB_API_KEY` phải có quyền ghi project của nhóm, như lần chia notebook 03). Chỉ sửa đúng một dòng ở ô 1 theo bảng, giữ nguyên mọi dòng khác.

| Phiên | Người | Notebook | Sửa ở ô 1 | Số run | Ghi chú |
|---|---|---|---|---|---|
| 1 | Đăng | 07 λ × D | `DATASETS = ["cifar10"]` | 14 | Có 4 dòng tự kiểm với E8-B |
| 2 | Kiên | 07 λ × D | `DATASETS = ["cifar100"]` | 14 | Có 4 dòng tự kiểm với E8-B |
| 3 | Huy | 06 biến đổi ảnh | `SEEDS = [0]` (mặc định) | 1 | Có dòng tự kiểm với E1 seed 0 |
| 4 | Kiên | 05 drift | `SEEDS = [0]` | 10 | Chạy sau phiên 2, hoặc song song nếu tài khoản còn phiên GPU |
| 5 | Huy | 06 biến đổi ảnh | `SEEDS = [1, 2]` | 2 | Sau khi phiên 3 khớp E1 |
| 6 | Đăng | 05 drift | `SEEDS = [1, 2]` | 20 | Sau phiên 1 |

- Thứ tự ưu tiên khi thiếu giờ GPU: phiên 1, 2, 3 (đủ bằng chứng cho hai hạn chế và chi phí D²/D³) → 4 → 5, 6 (thêm seed để có độ lệch chuẩn).
- **07 không được chia theo D**: λ tương đối cần α hiệu chỉnh tại D = 5.000 trong cùng phiên (notebook tự báo lỗi nếu thiếu).
- Thời gian mỗi phiên **chưa đo**. Ước lượng thô: phiên 07 cỡ 20–30 phút, phiên 06 một seed cỡ 15 phút, phiên 05 một seed cỡ 10–15 phút. Phiên đầu tiên chạy xong thì báo giờ thật để chỉnh lại kế hoạch.
- Mỗi phiên chạy thử `SMOKE = True` trước (vài phút), thấy chạy hết mới đặt `SMOKE = False`.

**Hình và bảng chỉ vẽ từ CSV.** Ô vẽ của mỗi notebook đọc lại `*_runs.csv` vừa ghi, không dùng số gõ tay. Số đối chiếu E1/E8-B cũng đọc từ `Docs/e1-e8-B/*.csv`. Hình trong mỗi phiên chỉ có phần dữ liệu của phiên đó; hình gộp cho poster được vẽ lại từ các file `*_runs.csv` của mọi phiên (gửi file, hoặc **Add Input** output của phiên khác vào một notebook rồi chạy lại ô vẽ: ô vẽ tự đọc mọi CSV cùng tên trong `/kaggle/input`).

## 3. Bốn cách lấy ID, từ dễ nhất

### Cách A: chỉ cần báo "xong notebook nào" (dễ nhất)

Project W&B để Public, nên Claude tự đọc được mọi run có thẻ `lab:empirics` qua API công khai, theo Group ở bảng trên. Chỉ cần nhắn, ví dụ:

> Đã chạy xong 05 (đủ 3 seed) và 07. 06 mới chạy seed 0.

Claude sẽ tự kéo số liệu, tự kiểm đủ số run và báo lại run nào thiếu hoặc bị lỗi.

### Cách B: copy output của ô 4b trong notebook

Ngay sau ô chạy chính, ô **4b. Bàn giao** in ra danh sách:

```
Nhóm W&B Emp-drift: 30 run, 30 có link
  a1b2c3d4  Emp-drift-cifar10-none-seed0
  e5f6g7h8  Emp-drift-cifar10-concept1-seed0
  ...
Đã lưu /kaggle/working/empirics-drift/run_ids.csv
```

Copy nguyên khối này dán vào tin nhắn. Nếu có dòng `(chưa log W&B)`, run đó chưa có link (xem mục 5).

### Cách C: tải file từ tab Output của Kaggle

1. Chạy xong, bấm **Save Version** (chọn *Save & Run All* hoặc *Quick Save* đều giữ lại `/kaggle/working`).
2. Mở trang notebook, tab **Output**. Mở thư mục `empirics-drift/`, `empirics-shift/` hoặc `empirics-lambda-d/`.
3. Tải các file:
   - `run_ids.csv`: tên run, ID, link (dùng để gửi).
   - `*_runs.csv`, `*_summary.csv`, `fig_*.png`: bảng số và hình cho poster.
   - `*.json`: mỗi run một file, chứa cấu hình, metric và `wandb_url`.

Gửi `run_ids.csv` cùng các file `*_runs.csv` là đủ.

### Cách D: tra trên web W&B

1. Mở project: <https://wandb.ai/24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/randumb-reproduction-24TNT> (Public, không cần đăng nhập).
2. Mở tab **Runs** (biểu tượng bảng).
3. Lọc: **Filter → Group → is → `Emp-drift`** (hoặc `Emp-shift`, `Emp-lambdaD`). Lọc theo thẻ cũng được: **Filter → Tags → `lab:empirics`**.
4. Bấm vào một run. ID nằm ở cuối link trên thanh địa chỉ, và ở dòng **Run path** trong tab **Overview** (dạng `.../randumb-reproduction-24TNT/<ID>`).
5. Cột **State** phải là `finished`. Run `crashed` hoặc `failed` không dùng được.

## 4. Mẫu tin nhắn gửi Claude

```
Notebook: 05 drift
Seed đã chạy: 0, 1, 2
Run lỗi hoặc chạy lại: không (hoặc: concept3-seed1 bị ngắt, đã chạy lại)
Kiểm tra trong notebook: (dán dòng "lệch ..." nếu notebook có in)
ID: (dán output ô 4b, hoặc đính kèm run_ids.csv)
```

Các dòng kiểm tra code mà notebook tự in, nên dán kèm:
- **06:** dòng `ảnh sạch xx.xx% (E1 52.18, x3s3o6nj, lệch +0.00)`. Lệch phải dưới cỡ 0,1 điểm.
- **07:** khối `Kiểm tra code với E8-B (seed 0)`. Lệch phải dưới cỡ 0,1 điểm ở cả 8 dòng.

## 5. Khi có sự cố

| Tình huống | Cách xử lý |
|---|---|
| Kaggle ngắt phiên giữa chừng | Bấm **Save Version** nếu còn kịp. Phiên sau, đưa các file `*.json` cũ vào lại đúng thư mục `OUTPUT_DIR` rồi **Run All**: run đã có link W&B tự được bỏ qua. |
| Một tên run xuất hiện hai lần trên W&B | Run bị chạy lại. Dùng run `finished` **mới nhất** và ghi rõ ID nào là bản dùng. Run `crashed` cũ để nguyên, không xóa. |
| Ô 4b in `(chưa log W&B)` | Đang để `SMOKE = True`, hoặc thiếu Secret `WANDB_API_KEY`. Sửa rồi chạy lại; số chạy thử không dùng cho poster. |
| Lỗi `cấu hình khác lần chạy trước` | Thư mục output có JSON của cấu hình cũ. Đổi `OUTPUT_NAME` ở ô 1, hoặc xóa JSON cũ (sau khi đã chắc có link W&B của nó). |
| Lệch so với E1 / E8-B lớn hơn 0,1 điểm | Dừng, chưa dùng số. Gửi Claude output của ô chạy và dòng kiểm tra. |
| Hết giờ GPU | Ưu tiên: 07 (bằng chứng có sẵn số đối chiếu) → 06 seed 0 → 05 seed 0. Seed 1, 2 chạy sau. |

## 6. Vì sao cần ID chứ không chỉ con số

Môn yêu cầu mọi con số thực nghiệm trên poster và README dẫn tới đúng W&B run (`Docs/Instruction.md`, mục "Poster"). Số không có link bị xem là không có bằng chứng. Có ID thì mỗi con số trên poster đều mở ra được đúng run, kèm cấu hình, commit code và môi trường đã chạy.
