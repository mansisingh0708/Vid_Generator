"""Make every scene fit the job's frame and its planned length.

Scaling "covers" the frame (no black bars) and crops the excess from the
centre. Video clips lose their own audio, and a clip shorter than its scene
holds its last frame.
"""

from pathlib import Path

import numpy as np
from moviepy import VideoFileClip
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def cover(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Scale ``image`` to fill ``size`` completely, cropping the centre."""
    width, height = size
    scale = max(width / image.width, height / image.height)
    # min(): a rounding error (1920.0000000000002) must not make the crop bigger than the picture.
    crop_w, crop_h = min(image.width, width / scale), min(image.height, height / scale)
    left, top = (image.width - crop_w) / 2, (image.height - crop_h) / 2
    return image.resize(size, Image.Resampling.LANCZOS, box=(left, top, left + crop_w, top + crop_h))


class VideoScene:
    """Frames of a video file, resized to the frame and safe to read past the end."""

    def __init__(self, path: Path, size: tuple[int, int]):
        self.size = size
        self.clip = VideoFileClip(str(path), audio=False)
        # The very last timestamp often can't be decoded, so stop one frame early.
        self.last_time = max(0.0, self.clip.duration - 1 / self.clip.fps)

    def frame(self, t: float) -> np.ndarray:
        raw = self.clip.get_frame(min(t, self.last_time))
        if (raw.shape[1], raw.shape[0]) == self.size:
            return raw
        return np.asarray(cover(Image.fromarray(raw), self.size))

    def close(self) -> None:
        self.clip.close()
