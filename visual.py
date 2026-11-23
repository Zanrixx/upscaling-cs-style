import os
import torch
import torch.nn.functional as F
from torchvision.utils import save_image


def log_samples(writer, gen, val_loader, device, step, out_dir, n=3, crop=256):
    os.makedirs(out_dir, exist_ok=True)
    gen.eval()
    with torch.no_grad():
        for i, (lr_img, hr_img) in enumerate(val_loader):
            if i >= n:
                break
            lr_img, hr_img = lr_img.to(device), hr_img.to(device)
            sr = gen(lr_img).clamp(0, 1)
            bic = F.interpolate(lr_img, scale_factor=4, mode="bicubic").clamp(0, 1)
            _, _, h, w = hr_img.shape
            top, left = (h - crop) // 2, (w - crop) // 2      #центральный кусок
            row = torch.cat([t[:, :, top:top + crop, left:left + crop]
                             for t in (bic, sr, hr_img)], dim=3)
            writer.add_image(f"val/frame{i}_bicubic_net_HR", row[0], step)
            save_image(row, os.path.join(out_dir, f"step{step:06d}_frame{i}.png"))
    gen.train()