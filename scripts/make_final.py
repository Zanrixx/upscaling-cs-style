import os
import sys
import shutil
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from torch.utils.data import DataLoader, Subset

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import SRdataset
from generator import RRDBNet

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs("checkpoints/interp", exist_ok=True)
    src_path = "checkpoints/stage2_run1/gen_95000.pth"
    final_path = "checkpoints/interp/final.pth"
    shutil.copyfile(src_path, final_path)
    print(f"Финальный чекпоинт сохранён в {final_path}")

    ckpt = torch.load(final_path, map_location=device, weights_only=True)
    gen = RRDBNet(num_block=23).to(device)
    gen.load_state_dict(ckpt["model"])
    gen.eval()

    val_ds = SRdataset("data/SRGD/VAL/val-1080p", "data/SRGD/VAL/val-270p", train=False)
    idx = np.linspace(0, len(val_ds) - 1, 10).round().astype(int).tolist()
    val_loader = DataLoader(Subset(val_ds, idx), batch_size=1, shuffle=False)

    os.makedirs("results/bicubic_vs_model", exist_ok=True)

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if isinstance(batch, dict):
                lr, hr = batch["lr"].to(device), batch["hr"].to(device)
            else:
                lr, hr = batch[0].to(device), batch[1].to(device)

            sr = gen(lr).clamp(0, 1)

            bicubic = F.interpolate(
                lr, size=sr.shape[-2:], mode="bicubic", align_corners=False
            ).clamp(0, 1)

            comparison = torch.cat([bicubic, sr], dim=-1)
            save_image(comparison, f"results/bicubic_vs_model/compare_{i:02d}_idx{idx[i]}.png")

    print("Готово! Картинки лежат в папке results/bicubic_vs_model/")
