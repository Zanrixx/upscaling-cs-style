import gc
import traceback
import torch
from train_stage2 import train_stage2

def main():
    try:
        train_stage2(
            hr_dir="data/SRGD/TRAIN/train-1080p",
            lr_dir="data/SRGD/TRAIN/train-270p",
            val_hr_dir="data/SRGD/VAL/val-1080p",
            val_lr_dir="data/SRGD/VAL/val-270p",
            ckpt_dir="checkpoints/stage2_run1",
            stage1_ckpt="checkpoints/stage1_run1/best.pth",
            num_block=23,
            batch_size=4,
            total_steps=220000,
            every=1000,
            lr=1e-4,
            lambda_gan=1e-2,
            eta=1e-2,
        )
    except Exception:
        traceback.print_exc()
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
