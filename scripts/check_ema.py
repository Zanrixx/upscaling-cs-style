import os
import numpy as np
import torch
import lpips
from torch.utils.data import DataLoader, Subset
from dataset import SRdataset
from generator import RRDBNet
from metrics import evaluate_gan

device = "cuda" if torch.cuda.is_available() else "cpu"
val_ds = SRdataset("data/SRGD/VAL/val-1080p", "data/SRGD/VAL/val-270p", train=False)
idx = np.linspace(0, len(val_ds) - 1, 100).round().astype(int).tolist()
val_loader = DataLoader(Subset(val_ds, idx), batch_size=1)
gen = RRDBNet(num_block=23).to(device)
lpips_fn = lpips.LPIPS(net="alex").to(device)

paths = {
    "S1": "checkpoints/stage1_run1/best.pth",
    "S2 best": "checkpoints/stage2_run1/best.pth",
    "raw 60000": "checkpoints/stage2_run1/gen_60000.pth",
}
for s in range(62500, 122501, 2500):
    paths[f"EMA {s}"] = f"checkpoints/stage2_run1/gen_{s}.pth"

for name, path in paths.items():
    if not os.path.exists(path):
        continue
    w = torch.load(path, map_location=device, weights_only=True)["model"]
    gen.load_state_dict(w)
    psnr, lp = evaluate_gan(gen, val_loader, device, lpips_fn)
    print(f"{name:<12} psnr {psnr:.2f}  lpips {lp:.4f}")