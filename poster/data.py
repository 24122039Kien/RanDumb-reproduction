"""Đọc mọi số liệu cho poster từ CSV: Docs/ của repo (E1, Empirics) và data/ (E2, E9 chụp từ W&B).

Cả hình (make_figures.py) lẫn chữ trên poster (build_poster.py) đều lấy số từ đây, không gõ tay.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# poster/ nằm trong repo (bản đã commit) hoặc cạnh repo (bản làm việc cũ)
_PARENT = os.path.dirname(HERE)
REPO = (_PARENT if os.path.isdir(os.path.join(_PARENT, "src", "randumb"))
        else os.path.normpath(os.path.join(HERE, "..", "RanDumb-reproduction")))
EMP = os.path.join(REPO, "Docs", "empirics")
ENTITY = "24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm"
PROJECT = "randumb-reproduction-24TNT"
WANDB = f"https://wandb.ai/{ENTITY}/{PROJECT}"
REPO_URL = "https://github.com/24122039Kien/RanDumb-reproduction"


def group_url(group):
    """Link trang nhóm run trên W&B."""
    return f"{WANDB}/groups/{group}"


def run_url(run_id):
    """Link một run trên W&B."""
    return f"{WANDB}/runs/{run_id}"


def e1():
    """E1: 5 dataset × 3 seed, cột mean, std, paper, runs (3 ID cách nhau bởi khoảng trắng)."""
    df = pd.read_csv(os.path.join(REPO, "Docs", "e1-e8-B", "e1_summary.csv"))
    df["run_ids"] = df["runs"].str.split()
    return df


def e2():
    """E2: 16 run chính (4 dataset × 2 backbone × RanDumb/NCM), đọc từ data/e2_main.csv."""
    return pd.read_csv(os.path.join(HERE, "data", "e2_main.csv"))


def e2_margins():
    """Chênh RanDumb − NCM cho 8 cặp (dataset, backbone)."""
    df = e2()
    wide = df.pivot_table(index=["dataset", "backbone"], columns="method", values="final_accuracy")
    wide["margin"] = wide["randumb"] - wide["ncm"]
    return wide.reset_index()


def e9():
    """E9: một run so sánh từng tầng với code tác giả."""
    return pd.read_csv(os.path.join(HERE, "data", "e9.csv")).iloc[0]


def e8b():
    """E8-B (Docs/e1-e8-B/e8b_summary.csv)."""
    return pd.read_csv(os.path.join(REPO, "Docs", "e1-e8-B", "e8b_summary.csv"))


def drift_runs():
    """Mọi run drift của 3 seed (gộp hai phiên), mỗi dòng một run."""
    df = pd.concat([pd.read_csv(os.path.join(EMP, d, "drift_runs.csv")) for d in ("drift-seed0", "drift-seed12")],
                   ignore_index=True)
    assert df["name"].is_unique and len(df) == 30, "cần đủ 30 run drift"
    return df


def drift_curve(drift="concept"):
    """Mean và std theo mức drift (mức 0 = luồng không drift) cho 3 phương pháp, trên phân bố cuối và cũ."""
    df = drift_runs()
    df = df[(df["drift"] == drift) | (df["drift"] == "none")].copy()
    df.loc[df["drift"] == "none", "level"] = 0
    cols = [c for c in df.columns if c.endswith("/acc_final") or c.endswith("/acc_old")]
    g = df.groupby("level")[cols]
    out = g.mean().add_suffix("/mean").join(g.std(ddof=1).add_suffix("/std")).join(g.size().rename("n_seeds"))
    return out.reset_index()


def shift_runs():
    """Kết quả biến đổi ảnh test của 3 seed, dạng dài (method, transform, level, accuracy)."""
    df = pd.concat([pd.read_csv(os.path.join(EMP, d, "shift_runs.csv")) for d in ("shift-seed0", "shift-seed12")],
                   ignore_index=True)
    df = df.drop_duplicates(["name", "method", "transform", "level"])
    assert sorted(df["seed"].unique()) == [0, 1, 2], "cần đủ 3 seed"
    return df


def shift_curve(transform):
    """Mean và std độ chính xác theo mức biến đổi cho RanDumb và NCM trên pixel."""
    df = shift_runs()
    df = df[df["transform"] == transform]
    g = df.groupby(["method", "level"])["accuracy"]
    return g.agg(["mean", "std", "count"]).reset_index()


def shift_run_ids():
    """ID run W&B của notebook 06 theo seed (run dùng, không tính run trùng)."""
    df = shift_runs()
    return df.groupby("seed")["wandb_url"].first().str.rsplit("/", n=1).str[-1].to_dict()


def lambda_d():
    """Notebook 07: λ cố định và λ tương đối theo D trên CIFAR-10 và CIFAR-100 (seed 0)."""
    return pd.concat([pd.read_csv(os.path.join(EMP, d, "lambda_d_runs.csv"))
                      for d in ("lambda-d-cifar10", "lambda-d-cifar100")], ignore_index=True)


def shiftaug_runs():
    """Notebook 08 (tăng cường dịch/xoay khi học), gộp mọi thư mục Docs/empirics/shiftaug-*; None nếu chưa có."""
    import glob

    paths = sorted(glob.glob(os.path.join(EMP, "shiftaug-*", "shiftaug_runs.csv")))
    if not paths:
        return None
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df.drop_duplicates(["name", "method", "transform", "level"])
    assert df["aug_copies"].nunique() == 1, "mọi seed phải cùng AUG_COPIES"
    return df


def shiftaug_curve(transform):
    """Mean, std, count theo mức cho RanDumb và NCM có tăng cường; None nếu chưa có kết quả 08."""
    df = shiftaug_runs()
    if df is None:
        return None
    g = df[df["transform"] == transform].groupby(["method", "level"])["accuracy"]
    return g.agg(["mean", "std", "count"]).reset_index()


def shiftaug_effect(transform, level, method="randumb"):
    """Hiệu (có tăng cường − 06) theo từng seed tại một mức, rồi mean/std/count; None nếu chưa có."""
    df = shiftaug_runs()
    if df is None:
        return None
    a = df[(df["transform"] == transform) & (df["level"] == level) & (df["method"] == f"{method}_aug")]
    b = shift_runs()
    b = b[(b["transform"] == transform) & (b["level"] == level) & (b["method"] == method)]
    d = a.set_index("seed")["accuracy"] - b.set_index("seed")["accuracy"]
    d = d.dropna()
    return {"mean": d.mean(), "std": d.std(ddof=1) if len(d) > 1 else float("nan"), "count": len(d)}
