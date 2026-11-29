import os
import math
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from PIL import Image
from torch.utils.data import DataLoader, Subset
from dataset import SRdataset
from generator import RRDBNet
from utils import convert_keys

device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("benchmark", exist_ok=True)

ds = SRdataset("data/SRGD/VAL/val-1080p", "data/SRGD/VAL/val-270p", train=False)
idx = np.linspace(0, len(ds) - 1, 100).round().astype(int).tolist()
loader = DataLoader(Subset(ds, idx), batch_size=1)

paths = {
    "Pretrained": "weights/RRDB_PSNR_x4.pth",
    "Stage1": "checkpoints/stage1_run1/best.pth",
    "P_l5e-3_e5e-3": "checkpoints/stage2_probe_lam5e-3_eta5e-3/best.pth",
    "P_l5e-3_e1e-2": "checkpoints/stage2_probe_lam5e-3_eta1e-2/best.pth",
    "P_l1e-2_e1e-2": "checkpoints/stage2_probe_lam1e-2_eta1e-2/best.pth",
    "P_l1e-3_e1e-2": "checkpoints/stage2_probe_lam1e-3_eta1e-2/best.pth",
    "P_l5e-3_e5e-2": "checkpoints/stage2_probe_lam5e-3_eta5e-2/best.pth",
}

nets = {"Bicubic": None}
for name, path in paths.items():
    net = RRDBNet(num_block=23).to(device)
    w = torch.load(path, map_location=device, weights_only=True)
    if name == "Pretrained":
        w = convert_keys(w)
    else:
        w = w["model"]
    net.load_state_dict(w)
    nets[name] = net.eval()

lp = lpips.LPIPS(net="alex").to(device)
psnr = {name: 0.0 for name in nets}
lpi = {name: 0.0 for name in nets}

with torch.no_grad():
    for k, (lr, hr) in enumerate(loader):
        lr, hr = lr.to(device), hr.to(device)
        row = []
        for name, net in nets.items():
            if net is None:
                sr = F.interpolate(lr, scale_factor=4, mode="bicubic")
            else:
                sr = net(lr)
            sr = sr.clamp(0, 1)
            psnr[name] += 10 * math.log10(1 / F.mse_loss(sr, hr).item())
            lpi[name] += lp(sr * 2 - 1, hr * 2 - 1).item()
            row.append(sr)
        if k % 16 == 0:
            row.append(hr)
            crops = [(t[0, :, 412:668, 832:1088].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for t in row]
            Image.fromarray(np.concatenate(crops, axis=1)).save(f"benchmark/frame_{k}.png")
        print(k + 1, "/ 100")

text = ""
for name in nets:
    text += f"{name}: PSNR {psnr[name] / 100:.2f}, LPIPS {lpi[name] / 100:.4f}\n"
print(text)
with open("benchmark/summary.txt", "w", encoding="utf-8") as f:
    f.write(text)
print("порядок на картинках:", list(nets) + ["HR"])