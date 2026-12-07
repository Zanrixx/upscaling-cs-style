import sys
import time
import subprocess
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from generator import RRDBNet

INPUT_VIDEO = ROOT / "data" / "video" / "test-270" / "clip_1032.webm"
OUTPUT_VIDEO = ROOT / "data" / "video" / "result_compare_1080p.mp4"
CKPT_PATH = ROOT / "checkpoints" / "interp" / "final.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
print("Запуск на устройстве:", device)

model = RRDBNet(num_block=23).to(device)
ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=True)
state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
model.load_state_dict(state_dict)
model.eval()

cap = cv2.VideoCapture(str(INPUT_VIDEO))
orig_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
step = 2 if orig_fps > 60 else 1
total_out = total_raw_frames // step if total_raw_frames > 0 else "?"

in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out_w, out_h = in_w * 4, in_h * 4      # одна панель: 1920x1080
full_w = out_w * 2                      # итоговое видео: 3840x1080

cmd = [
    imageio_ffmpeg.get_ffmpeg_exe(), "-y",
    "-f", "rawvideo", "-vcodec", "rawvideo",
    "-s", f"{full_w}x{out_h}", "-pix_fmt", "rgb24", "-r", "60", "-i", "-",
    "-c:v", "libx264", "-preset", "faster", "-crf", "18", "-pix_fmt", "yuv420p",
    str(OUTPUT_VIDEO)
]
writer = subprocess.Popen(cmd, stdin=subprocess.PIPE)

BATCH_SIZE = 2          # если не хватает видеопамяти, поставьте 1
batch_frames = []
saved_idx = 0
raw_idx = 0
t0 = time.time()


def flush_batch(frames_list):
    global saved_idx
    if not frames_list:
        return

    np_batch = np.stack(frames_list, axis=0)
    lr_full = torch.from_numpy(np_batch).permute(0, 3, 1, 2).float().to(device, non_blocking=True) / 255.0

    left_panel = F.interpolate(lr_full, scale_factor=4, mode="bicubic", align_corners=False).clamp(0, 1)
    right_panel = model(lr_full).clamp(0, 1)

    combined = torch.cat([left_panel, right_panel], dim=3)
    combined[:, :, :, out_w - 2:out_w + 2] = 1.0   # белая линия по центру
    out_np = (combined.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()

    writer.stdin.write(out_np.tobytes())
    saved_idx += len(frames_list)
    elapsed = time.time() - t0
    fps_speed = saved_idx / elapsed if elapsed > 0 else 0
    print(f"\rКадр {saved_idx}/{total_out} | Скорость: {fps_speed:.1f} кадр/сек | Прошло: {elapsed:.1f} сек", end="", flush=True)


with torch.inference_mode():
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        raw_idx += 1
        if raw_idx % step != 0:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        batch_frames.append(rgb)

        if len(batch_frames) == BATCH_SIZE:
            flush_batch(batch_frames)
            batch_frames.clear()

    flush_batch(batch_frames)

cap.release()
writer.stdin.close()
writer.wait()
print(f"\nГотово за {time.time() - t0:.1f} сек! Файл: {OUTPUT_VIDEO}") 