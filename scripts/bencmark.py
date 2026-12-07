import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from generator import RRDBNet

LR_DIR = "data/SRGD/val/val-270p"
HR_DIR = "data/SRGD/val/val-1080p"
CKPT = "checkpoints/interp/final.pth"
OUT = "result"
N = 10

dev = "cuda" if torch.cuda.is_available() else "cpu"

model = RRDBNet().to(dev).eval()
sd = torch.load(CKPT, map_location=dev)
if isinstance(sd, dict) and "model" in sd:
    sd = sd["model"]
elif isinstance(sd, dict) and "state_dict" in sd:
    sd = sd["state_dict"]
model.load_state_dict(sd)

files = sorted(f for f in os.listdir(LR_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg")))
pick = [files[i] for i in np.linspace(0, len(files) - 1, N).astype(int)]

for sub in ("bicubic", "final", "hr"):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)

def to_t(img):
    a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(dev)

def to_img(t):
    a = t.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((a * 255.0 + 0.5).astype(np.uint8))

with torch.no_grad():
    for name in pick:
        lr = to_t(Image.open(os.path.join(LR_DIR, name)))
        bic = F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False)
        sr = model(lr)
        stem = os.path.splitext(name)[0] + ".png"
        to_img(bic).save(os.path.join(OUT, "bicubic", stem))
        to_img(sr).save(os.path.join(OUT, "final", stem))
        if HR_DIR and os.path.exists(os.path.join(HR_DIR, name)):
            Image.open(os.path.join(HR_DIR, name)).convert("RGB").save(os.path.join(OUT, "hr", stem))
        print("готово:", name)