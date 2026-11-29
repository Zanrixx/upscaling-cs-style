import os
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from dataset import SRdataset
from discriminator import Discriminator
from generator import RRDBNet
from losses import VGGPerceptualLoss
from metrics import evaluate_gan
from utils import save_checkpoint_gan, load_checkpoint_gan
from visual import log_samples


def update_ema(model, decay=0.999):
    if not hasattr(update_ema, "shadow"):
        update_ema.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for k, v in model.state_dict().items():
            update_ema.shadow[k].lerp_(v, 1 - decay)


def bce(pred, target):
    return F.binary_cross_entropy_with_logits(pred, torch.full_like(pred, target))


def train_stage2(hr_dir="data/TEST/hr", lr_dir="data/TEST/lr",
                 val_hr_dir="data/TEST/hr", val_lr_dir="data/TEST/lr",
                 ckpt_dir="checkpoints/stage2_test",
                 stage1_ckpt="checkpoints/stage1_test/best.pth",
                 num_block=2, batch_size=2, total_steps=100, every=10,
                 lr=1e-4, lambda_gan=5e-3, eta=1e-2):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(ckpt_dir, exist_ok=True)
    latest = os.path.join(ckpt_dir, "latest.pth")
    best = os.path.join(ckpt_dir, "best.pth")

    loader = DataLoader(SRdataset(hr_dir, lr_dir), batch_size=batch_size, shuffle=True)
    val_ds = SRdataset(val_hr_dir, val_lr_dir, train=False)
    idx = np.linspace(0, len(val_ds) - 1, 100).round().astype(int).tolist()
    val_loader = DataLoader(Subset(val_ds, idx), batch_size=1)
    bench_idx = idx[::16]   # те же 7 кадров для картинок (k = 0, 16, ..., 96)
    vis_loader = DataLoader(Subset(val_ds, bench_idx), batch_size=1)

    writer = SummaryWriter(os.path.join(ckpt_dir, "logs"))
    samples_dir = os.path.join(ckpt_dir, "samples")

    gen = RRDBNet(num_block=num_block).to(device)
    disc = Discriminator().to(device)
    perceptual = VGGPerceptualLoss().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device)
    opt_g = torch.optim.Adam(gen.parameters(), lr=lr)
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr)

    step, best_lpips = 0, float("inf")
    if os.path.exists(best):
        best_lpips = torch.load(best, map_location="cpu", weights_only=True)["lpips"]
    if os.path.exists(latest):
        step = load_checkpoint_gan(latest, gen, disc, opt_g, opt_d, device)
        print("продолжаем с шага", step)
    else:
        gen.load_state_dict(torch.load(stage1_ckpt, map_location=device, weights_only=True)["model"])
        print("загружены веса стадии 1:", stage1_ckpt)

    log_samples(writer, gen, vis_loader, device, step, samples_dir, n=len(bench_idx))

    while step < total_steps:
        for lr_img, hr_img in loader:
            lr_img, hr_img = lr_img.to(device), hr_img.to(device)
            sr = gen(lr_img)

            # дискриминатор
            loss_d = (bce(disc(hr_img), 1) + bce(disc(sr.detach()), 0)) / 2
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            # генератор
            loss_per = perceptual(sr, hr_img)
            loss_g = loss_per + lambda_gan * bce(disc(sr), 1) + eta * F.l1_loss(sr, hr_img)
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()
            update_ema(gen)

            step += 1
            if step % 10 == 0:
                writer.add_scalar("train/D", loss_d.item(), step)
                writer.add_scalar("train/G", loss_g.item(), step)
                writer.add_scalar("train/perceptual", loss_per.item(), step)

            if step % every == 0:
                psnr, lp = evaluate_gan(gen, val_loader, device, lpips_fn)
                writer.add_scalar("val/lpips", lp, step)
                writer.add_scalar("val/psnr", psnr, step)
                log_samples(writer, gen, vis_loader, device, step, samples_dir, n=len(bench_idx))
                writer.flush()
                print(f"шаг:{step} D:{loss_d.item():.4f} G:{loss_g.item():.4f} "
                      f"(per {loss_per.item():.4f}) val psnr: {psnr:.2f} lpips: {lp:.4f}")

                save_checkpoint_gan(latest, gen, disc, opt_g, opt_d, step)
                if lp < best_lpips:
                    best_lpips = lp
                    torch.save({"model": gen.state_dict(), "lpips": lp, "psnr": psnr, "step": step}, best)
                    print("новый бест чекпоинт:", best)
                if step % 2500 == 0:
                    torch.save({"model": update_ema.shadow, "step": step},
                               os.path.join(ckpt_dir, f"gen_{step}.pth"))
            if step >= total_steps:
                break

    save_checkpoint_gan(latest, gen, disc, opt_g, opt_d, step)
    writer.close()


if __name__ == "__main__":
    train_stage2()