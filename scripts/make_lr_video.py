import subprocess
from pathlib import Path
import imageio_ffmpeg  # Берём встроенный бинарник ffmpeg

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "data" / "video" / "test-1080"
OUTPUT_DIR = PROJECT_ROOT / "data" / "video" / "test-270"

def compress_to_270p(input_dir: Path, output_dir: Path):
    if not input_dir.exists():
        print(f"Ошибка: папка {input_dir} не найдена.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    
    video_files = [f for f in input_dir.iterdir() if f.suffix.lower() in ('.webm', '.mp4', '.mkv')]
    
    if not video_files:
        print(f"В папке {input_dir} не найдено видеофайлов.")
        return

    # Получаем прямой путь к встроенному ffmpeg.exe
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    for input_path in video_files:
        output_path = output_dir / f"{input_path.stem}.webm"
        
        print(f"Сжимаем {input_path.name} -> {output_path}...")
        
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i", str(input_path),
            "-vf", "scale=480:270:flags=bilinear",
            "-c:v", "libvpx-vp9",
            "-b:v", "250k",
            "-an",
            str(output_path)
        ]
        
        subprocess.run(cmd, check=True)
        print(f"Готово! Файл сохранён: {output_path}\n")

if __name__ == "__main__":
    compress_to_270p(INPUT_DIR, OUTPUT_DIR)
