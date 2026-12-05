"""Ảnh minh họa cho poster, cắt từ tập test CIFAR-10 (data/cifar10-test.npz, bản cache notebook tải từ Hugging Face).

Phép dịch và xoay dùng đúng hàm của notebook 06/08 (dịch lặp biên, xoay bilinear điền đen), nên ảnh trên poster
là đúng ảnh mô hình nhận ở từng mức của biểu đồ.
python -I illustrations.py  ->  img/*.png
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "img")
PX = 192  # cạnh ảnh xuất (phóng từ 32 px)

# chỉ số ảnh trong tập test CIFAR-10 (chọn bằng mắt cho dễ nhận ra)
CAT, DOG = 91, 16
STREAM = [10, 81, 91, 16, 109]       # máy bay, ô tô, mèo, chó, ngựa: luồng ảnh vào RanDumb
DRIFT_CATS = [0, 8, 46, 106, 78]      # năm ảnh mèo cho năm giai đoạn của luồng đổi nhãn
SHIFTS = [0, 2, 4, 6, 8]
ANGLES = [0, 15, 30, 45, 90]


# ---- hai hàm dưới giống hệt notebook 06/08 (nb_common): ảnh uint8 (N, H, W, C)
def _to_float(images):
    return images.permute(0, 3, 1, 2).float().div(255.0)


def _to_uint8(x):
    return x.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def rotate(images, degrees):
    """Xoay quanh tâm ``degrees`` độ (bilinear), phần trống điền đen."""
    if degrees == 0:
        return images
    t = math.radians(degrees)
    x = _to_float(images)
    theta = torch.tensor([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0]]).expand(len(x), 2, 3)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return _to_uint8(F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False))


def translate_edge(images, pixels):
    """Dịch sang phải và xuống dưới ``pixels`` điểm ảnh, lặp hàng/cột biên."""
    if pixels == 0:
        return images
    rows = (torch.arange(images.shape[1]) - pixels).clamp_min(0)
    cols = (torch.arange(images.shape[2]) - pixels).clamp_min(0)
    return images[:, rows][:, :, cols].contiguous()


def load():
    z = np.load(os.path.join(HERE, "data", "cifar10-test.npz"), allow_pickle=False)
    return torch.from_numpy(z["images"]), z["labels"]


def save(arr, name):
    """Ghi ảnh uint8 (H, W, C), phóng lên PX×PX."""
    Image.fromarray(np.asarray(arr)).resize((PX, PX), Image.BICUBIC).save(os.path.join(OUT, name))


def main():
    os.makedirs(OUT, exist_ok=True)
    X, y = load()
    assert y[CAT] == 3 and y[DOG] == 5 and all(y[i] == 3 for i in DRIFT_CATS)
    for i in STREAM:
        save(X[i], f"stream_{i}.png")
    for j, i in enumerate(DRIFT_CATS):
        save(X[i], f"drift_{j}.png")
    save(X[DOG], "dog.png")
    cat = X[CAT:CAT + 1]
    for k in SHIFTS:
        save(translate_edge(cat, k)[0], f"shift_{k}.png")
    for a in ANGLES:
        save(rotate(cat, a)[0], f"rot_{a}.png")
    # chênh lệch từng pixel giữa ảnh gốc và ảnh dịch 4 px (trung bình 3 kênh), tô xám: càng đậm càng lệch nhiều
    diff = (translate_edge(cat, 4)[0].float() - cat[0].float()).abs().mean(-1) / 255.0
    rgb = (colormaps["Greys"](diff.numpy() / max(float(diff.max()), 1e-6))[..., :3] * 255).astype(np.uint8)
    save(rgb, "shift_diff4.png")
    print("đã ghi", len(os.listdir(OUT)), "ảnh vào", OUT)


if __name__ == "__main__":
    main()
