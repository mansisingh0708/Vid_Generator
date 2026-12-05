"""Free stand-ins for generated media, for testing the renderer without any AI calls."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from core.media.audio_sync import write_wav
from core.render.subtitles import load_font

VOICE_RATE = 24000  # same as Gemini TTS


def placeholder_image(path: Path, label: str, size: tuple[int, int], seed: int) -> Path:
    """A coloured card with a grid (so motion is visible) and a label."""
    colour = tuple(int(c) for c in np.random.default_rng(seed).integers(40, 170, 3))
    image = Image.new("RGB", size, colour)
    draw = ImageDraw.Draw(image)
    step = max(8, size[0] // 8)
    for x in range(0, size[0], step):
        draw.line([(x, 0), (x, size[1])], fill=(210, 210, 210))
    for y in range(0, size[1], step):
        draw.line([(0, y), (size[0], y)], fill=(210, 210, 210))
    font = load_font(None, max(10, size[0] // 10))
    draw.text((size[0] / 2, size[1] / 3), label, font=font, fill="white", anchor="mm")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def placeholder_video(path: Path, seconds: float, size: tuple[int, int], fps: int = 24) -> Path:
    """A moving test pattern with its own beep, like a generated clip with unwanted audio."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is not installed")
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size={size[0]}x{size[1]}:rate={fps}:duration={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=880:duration={seconds}",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", "-shortest",
            str(path),
        ],
        check=True,
        stdin=subprocess.DEVNULL,  # otherwise FFmpeg reads the keyboard and can swallow what the user types
    )
    return path


def placeholder_voice(path: Path, slots: list[tuple[float, float]], total_seconds: float) -> Path:
    """A hum during each line, ending a little early so there are gaps to hear."""
    track = np.zeros(round(total_seconds * VOICE_RATE), dtype=np.int16)
    for start, end in slots:
        first, last = round(start * VOICE_RATE), round((start + (end - start) * 0.8) * VOICE_RATE)
        t = np.arange(last - first) / VOICE_RATE
        track[first:last] = (np.sin(2 * np.pi * 220 * t) * 6000).astype(np.int16)
    write_wav(path, track.tobytes(), VOICE_RATE)
    return path
