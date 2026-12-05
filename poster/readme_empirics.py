"""Sinh mục "Phản biện và Empirics" cho README của repo từ CSV (qua data.py), rồi chèn/thay vào README.

python -I readme_empirics.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
README = os.path.join(data.REPO, "README.md")
START, END = "<!-- empirics:start -->", "<!-- empirics:end -->"


def vn(x, nd=2):
    s = f"{x:,.{nd}f}"
    return s.replace(",", "\0").replace(".", ",").replace("\0", ".")


def aug_section():
    """Tiểu mục notebook 08: tăng cường dịch/xoay khi học, so với 06 cùng seed."""
    aug = data.shiftaug_runs()
    if aug is None:
        return []
    ids = aug.groupby("seed")["wandb_url"].first().to_dict()
    k = int(aug["aug_copies"].iloc[0])
    eff = lambda t, lv: data.shiftaug_effect(t, lv)  # noqa: E731
    pm = lambda e: f"{'+' if e['mean'] >= 0 else '−'}{vn(abs(e['mean']))} ± {vn(e['std'])}"  # noqa: E731
    cur = {t: data.shiftaug_curve(t).set_index(["method", "level"])["mean"] for t in ("translate_edge", "rotate")}
    te = data.shift_curve("translate_edge").set_index(["method", "level"])["mean"]
    r_aug = 100 * cur["translate_edge"][("randumb_aug", 4.0)] / cur["translate_edge"][("randumb_aug", 0.0)]
    r_06 = 100 * te[("randumb", 4.0)] / te[("randumb", 0.0)]
    e0, e4, r15, r30 = eff("translate_edge", 0.0), eff("translate_edge", 4.0), eff("rotate", 15.0), eff("rotate", 30.0)
    return ["### Thử khắc phục hạn chế 2: tăng cường khi học", "",
            f"[08_empirics_shift_aug.ipynb](notebooks/08_empirics_shift_aug.ipynb): mỗi ảnh huấn luyện học thêm {k} bản xoay ngẫu nhiên "
            f"±15° rồi dịch ngẫu nhiên ±4 px (lặp biên); RanDumb vẫn một lượt, chỉ cộng thêm mẫu vào μ_c và A. Cùng CIFAR-10, "
            f"D = 25.000, so với 06 cùng seed; {len(ids)} seed, [nhóm Emp-shiftaug]({data.group_url('Emp-shiftaug')}): "
            + ", ".join(f"[{u.rsplit('/', 1)[-1]}]({u})" for _, u in sorted(ids.items())) + ".", "",
            f"- Xoay 15°: {pm(r15)} điểm; xoay 30° (ngoài khoảng đã học): {pm(r30)} điểm.",
            f"- Dịch 4 px lặp biên: chỉ {pm(e4)} điểm; độ chính xác giữ lại ở 4 px là {vn(r_aug, 1)}% (không tăng cường: {vn(r_06, 1)}%).",
            f"- Ảnh sạch: {pm(e0)} điểm.",
            f"- Kết luận: với {k} bản tăng cường mỗi ảnh, cách này bù được phép xoay nhưng gần như không bù được phép dịch, "
            "nên hạn chế 2 vẫn đứng. Chưa thử nhiều bản hơn hay lưới dịch đều.",
            ""]


def section():
    d = data.drift_curve("concept").set_index("level")
    lv = d.index.max()
    te = data.shift_curve("translate_edge").set_index(["method", "level"])["mean"]
    k = max(l for _, l in te.index)
    ret = lambda m, x: 100 * te[(m, x)] / te[(m, 0.0)]  # noqa: E731
    ld = data.lambda_d()
    piv = ld.pivot_table(index=["dataset", "dim"], columns="lam_mode", values="final_accuracy")
    f = ld[ld.lam_mode == "fixed"].set_index(["dataset", "dim"])
    slope = lambda ds, col: math.log(f.loc[(ds, 25000), col] / f.loc[(ds, 5000), col]) / math.log(5)  # noqa: E731
    ids = data.shift_run_ids()

    L = [START, "## Phản biện và Empirics", "",
         "Phần poster. Ba hạn chế được kiểm chứng bằng thí nghiệm riêng (thẻ `lab:empirics`); hai hạn chế rõ nhất lên poster, "
         "hạn chế thứ ba ghi ở đây kèm bằng chứng. Mọi số trong mục này được sinh bằng script từ các CSV trong "
         "[Docs/empirics/](Docs/empirics/); trạng thái từng phiên Kaggle, kiểm tra với E1/E8-B và ID từng run nằm trong "
         "[Docs/empirics_tracking.md](Docs/empirics_tracking.md).", "",
         "| Hạn chế | Lập luận | Thí nghiệm | W&B | Kết quả | Trên poster |", "|---|---|---|---|---|---|",
         f"| Thống kê tích lũy không biết quên | μ_c và A cộng mọi mẫu với trọng số 1 mãi mãi; khi nhãn một lớp đổi giữa luồng, phần cũ chỉ loãng theo 1/n "
         f"| [05_empirics_drift.ipynb](notebooks/05_empirics_drift.ipynb): CIFAR-10, D = 5.000, luồng 10 giai đoạn, k cặp lớp đổi nhãn, 3 seed "
         f"| [nhóm Emp-drift]({data.group_url('Emp-drift')}), {len(data.drift_runs())} run "
         f"| Đổi {lv} cặp: RanDumb gốc {vn(d.loc[0, 'cumulative/acc_final/mean'])} → {vn(d.loc[lv, 'cumulative/acc_final/mean'])} ± "
         f"{vn(d.loc[lv, 'cumulative/acc_final/std'])}; hệ số quên β = 0,5 giữ {vn(d.loc[lv, 'decay0.5/acc_final/mean'])} ± "
         f"{vn(d.loc[lv, 'decay0.5/acc_final/std'])}, đổi lại còn {vn(d.loc[lv, 'decay0.5/acc_old/mean'])} trên phân bố ban đầu | Có |",
         f"| RFF trên pixel không bất biến với dịch chuyển | W dày đặc nhân vào vector pixel; kernel exp(−γ‖x − x′‖²) chỉ nhìn khoảng cách từng pixel, không có chia sẻ trọng số hay pooling "
         f"| [06_empirics_shift.ipynb](notebooks/06_empirics_shift.ipynb): học trên CIFAR-10 sạch (như E1), biến đổi ảnh test, so với NCM trên pixel, 3 seed "
         f"| {', '.join(f'[{ids[s]}]({data.run_url(ids[s])})' for s in sorted(ids))} "
         f"| Dịch 4 px (lặp biên): RanDumb giữ {vn(ret('randumb', 4.0), 1)}%, NCM giữ {vn(ret('ncm_pixel', 4.0), 1)}%; "
         f"khoảng cách {vn(te[('randumb', 0.0)] - te[('ncm_pixel', 0.0)], 1)} → {vn(te[('randumb', k)] - te[('ncm_pixel', k)], 1)} điểm khi dịch {k:g} px | Có |",
         f"| λ cố định tương tác với D | Phương sai mỗi chiều RFF tỉ lệ 1/D, nên cùng một λ là điều chuẩn mạnh dần khi D tăng "
         f"| [07_empirics_lambda_d.ipynb](notebooks/07_empirics_lambda_d.ipynb): CIFAR-10/100, D từ 1.000 đến 25.000, λ cố định so với λ = α·trace(S)/D (α chỉnh tại D = 5.000), seed 0 "
         f"| [nhóm Emp-lambdaD]({data.group_url('Emp-lambdaD')}), {len(ld)} run "
         f"| Ở D = 25.000, λ tương đối hơn λ cố định {vn(piv.loc[('cifar10', 25000), 'relative'] - piv.loc[('cifar10', 25000), 'fixed'])} (CIFAR-10) và "
         f"{vn(piv.loc[('cifar100', 25000), 'relative'] - piv.loc[('cifar100', 25000), 'fixed'])} (CIFAR-100) | Không, chi tiết bên dưới |",
         ""] + aug_section() + ["### Hạn chế 3: λ cố định và số chiều D", "",
         "Chênh lệch độ chính xác (điểm %) của λ tương đối so với λ cố định theo D, seed 0. Ở D = 5.000 hai cách trùng nhau do cách hiệu chỉnh α:", "",
         "| D | CIFAR-10 | CIFAR-100 |", "|---|---|---|"]
    for dim in sorted(ld.dim.unique()):
        g = [piv.loc[(ds, dim), "relative"] - piv.loc[(ds, dim), "fixed"] for ds in ("cifar10", "cifar100")]
        L.append(f"| {dim:,}".replace(",", ".") + f" | {'+' if g[0] >= 0 else ''}{vn(g[0])} | {'+' if g[1] >= 0 else ''}{vn(g[1])} |")
    L += ["",
          "- Khoảng cách tăng theo D trên cả hai dataset (không đều ở điểm cuối), khớp lập luận phương sai ∝ 1/D. "
          "Ở D nhỏ, λ tương đối lại kém hơn một chút vì α chỉnh tại D = 5.000 cho λ lớn hơn λ của bài. "
          "Cả hai cách đều đạt đỉnh ở D = 20.000 rồi giảm nhẹ ở D = 25.000, nên không kết luận \"chỉ λ cố định bão hòa\".",
          f"- Chi phí đo trên T4 (độ dốc log-log từ D = 5.000 đến 25.000, CIFAR-10 / CIFAR-100): thời gian giải "
          f"{vn(slope('cifar10', 'time_solve_s'))} / {vn(slope('cifar100', 'time_solve_s'))} (cận lý thuyết 3), "
          f"VRAM đỉnh {vn(slope('cifar10', 'peak_vram_gb'))} / {vn(slope('cifar100', 'peak_vram_gb'))} (cận lý thuyết 2).",
          "- Mới có 1 seed; hướng tiếp theo là thêm seed và chọn λ theo trace(S)/D thay vì một hằng số theo dataset.",
          "", "Bảng số chi tiết của cả ba thí nghiệm và các kiểm tra code (khớp E1, E8-B) nằm trong "
          "[Docs/empirics_tracking.md](Docs/empirics_tracking.md).", END]
    return "\n".join(L)


if __name__ == "__main__":
    text = open(README, encoding="utf-8").read()
    sec = section()
    if START in text:
        a, b = text.index(START), text.index(END) + len(END)
        text = text[:a] + sec + text[b:]
    else:
        anchor = "## Tính toàn vẹn học thuật"
        assert anchor in text
        text = text.replace(anchor, sec + "\n\n" + anchor)
    open(README, "w", encoding="utf-8", newline="\n").write(text)
    print(sec)
