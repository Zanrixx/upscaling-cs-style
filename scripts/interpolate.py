import os
import numpy as np
import torch
import lpips
from torch.utils.data import DataLoader, Subset
from dataset import SRdataset
from generator import RRDBNet
from metrics import evaluate_gan


def interpolate(w1, w2, alpha):
    return {k: (1 - alpha) * w1[k] + alpha * w2[k] for k in w1}


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w1 = torch.load("checkpoints/stage1_run1/best.pth", map_location=device, weights_only=True)["model"]
    w2 = torch.load("checkpoints/stage2_run1/gen_95000.pth", map_location=device, weights_only=True)["model"]

    val_ds = SRdataset("data/SRGD/VAL/val-1080p", "data/SRGD/VAL/val-270p", train=False)
    idx = np.linspace(0, len(val_ds) - 1, 100).round().astype(int).tolist()
    val_loader = DataLoader(Subset(val_ds, idx), batch_size=1)

    gen = RRDBNet(num_block=23).to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device)

    # for alpha in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
    #     gen.load_state_dict(interpolate(w1, w2, alpha))
    #     psnr, lp = evaluate_gan(gen, val_loader, device, lpips_fn)
    #     print(f"alpha={alpha}: psnr {psnr:.2f}  lpips {lp:.4f}")

    for ALPHA in [1.2, 1.4, 1.6]:
        torch.save({"model": interpolate(w1, w2, ALPHA), "step": 0},
                f"checkpoints/interp/alpha_{ALPHA}.pth")



    # ALPHA = 0.6
    # os.makedirs("checkpoints/interp", exist_ok=True)
    # torch.save({"model": interpolate(w1, w2, ALPHA), "step": 0}, "checkpoints/interp/final.pth")