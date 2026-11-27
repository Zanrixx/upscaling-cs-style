import numpy as np
from dataset import SRdataset

ds = SRdataset("data/SRGD/VAL/val-1080p", "data/SRGD/VAL/val-270p", train=False)
print("Всего картинок в ds:", len(ds))

idx = np.linspace(0, len(ds) - 1, 100).round().astype(int).tolist()

for k in range(0, 100, 16):
    orig_idx = idx[k]
    print(f"frame_{k}.png -> индекс {orig_idx} -> {ds.hr_images[orig_idx]}")
