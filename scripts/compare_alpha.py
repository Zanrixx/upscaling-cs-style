import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset
from dataset import SRdataset
from generator import RRDBNet

device = "cuda" if torch.cuda.is_available() else "cpu"
val_ds = SRdataset("data/SRGD/VAL/val-1080p", "data/SRGD/VAL/val-270p", train=False)
idx = np.linspace(0, len(val_ds) - 1, 100).round().astype(int).tolist()[::16]   # те же 7 кадров
loader = DataLoader(Subset(val_ds, idx), batch_size=1)

paths = {
    "S1": "checkpoints/stage1_run1/best.pth",
    "a1.2": "checkpoints/interp/alpha_1.2.pth",
    "a1.4": "checkpoints/interp/alpha_1.4.pth",
    "a1.6": "checkpoints/interp/alpha_1.6.pth",
}

nets = {}
for name, p in paths.items():
    net = RRDBNet(num_block=23).to(device)
    net.load_state_dict(torch.load(p, map_location=device, weights_only=True)["model"])
    net.eval()
    nets[name] = net

CROP = 320   # размер фрагмента в пикселях HR


def to_img(t):
    a = (t.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(a)


os.makedirs("compare", exist_ok=True)
with torch.no_grad():
    for k, (lr, hr) in enumerate(loader):
        lr, hr = lr.to(device), hr.to(device)
        names = ["bicubic"] + list(nets.keys()) + ["HR"]
        outs = [F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False)]
        outs += [net(lr) for net in nets.values()]
        outs.append(hr)

        # центральный фрагмент кадра
        H, W = hr.shape[2], hr.shape[3]
        y, x = H // 2 - CROP // 2, W // 2 - CROP // 2
        crops = [to_img(o[:, :, y:y + CROP, x:x + CROP]) for o in outs]

        canvas = Image.new("RGB", (CROP * len(crops), CROP + 24), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for i, (c, n) in enumerate(zip(crops, names)):
            canvas.paste(c, (i * CROP, 24))
            draw.text((i * CROP + 4, 6), n, fill=(0, 0, 0))
        canvas.save(f"compare/frame_{k}.png")
        print("сохранён кадр", k)