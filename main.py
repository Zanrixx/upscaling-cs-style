import time
import shutil
import torch
from train_stage1 import train_stage1
from train_stage2 import train_stage2



def main():
    train_stage1(total_steps=10000)


if __name__ == "__main__":
    main()