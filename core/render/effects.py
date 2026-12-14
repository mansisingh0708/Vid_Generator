"""Pan and zoom ("Ken Burns") motion for still images: gentle, or punchy for a fast-paced advert."""

import random
from pathlib import Path

import numpy as np
from PIL import Image

from core.render.normalize import cover

MOTIONS = ("zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down")
PANS = MOTIONS[2:]
MIN_ZOOM = 1.1
MAX_ZOOM = 1.3
PUNCHY_MIN_ZOOM = 1.25  # fast-paced: a bigger zoom...
PUNCHY_MAX_ZOOM = 1.4   # ...that moves quickly at first, then settles


class StillScene:
    """A still image that moves for ``duration`` seconds.

    ``motion`` is one of MOTIONS, "none" (it stays still), "pan" (a pan, picked from ``seed``)
    or None / "mixed" (any motion, picked from ``seed``). Picking from the seed means that
    re-rendering a job (for example after "bigger subtitles") keeps the same movement.
    ``punchy``: a bigger, quicker zoom, for fast-paced videos.
    """

    def __init__(self, path: Path, size: tuple[int, int], duration: float, seed: int, motion: str | None = None,
                 punchy: bool = False):
        rng = random.Random(seed)
        self.size = size
        self.duration = duration
        if motion in (None, "mixed"):
            motion = rng.choice(MOTIONS)
        elif motion == "pan":
            motion = rng.choice(PANS)
        if motion not in (*MOTIONS, "none"):
            raise ValueError(f"Unknown motion {motion!r}; use one of {MOTIONS}, 'pan', 'mixed' or 'none'")
        self.motion = motion
        self.punchy = punchy
        smallest, largest = (PUNCHY_MIN_ZOOM, PUNCHY_MAX_ZOOM) if punchy else (MIN_ZOOM, MAX_ZOOM)
        self.zoom = 1.0 if motion == "none" else rng.uniform(smallest, largest)

        # Keep a picture large enough that zooming in never has to upscale it.
        large = (round(size[0] * largest), round(size[1] * largest))
        with Image.open(path) as image:
            self.image = cover(image.convert("RGB"), large)

    def window(self, t: float) -> tuple[float, float, float, float]:
        """The part of the picture visible at time ``t``: (left, top, right, bottom)."""
        progress = min(max(t / self.duration, 0.0), 1.0)
        if self.punchy:
            progress = 1 - (1 - progress) ** 3  # fast at first, then slowing down: a "punch" in
        width, height = self.image.size

        if self.motion == "zoom_in":
            zoom = 1 + (self.zoom - 1) * progress
        elif self.motion == "zoom_out":
            zoom = self.zoom - (self.zoom - 1) * progress
        else:
            zoom = self.zoom  # pans need spare picture around the window

        view_w, view_h = width / zoom, height / zoom
        spare_x, spare_y = width - view_w, height - view_h
        x, y = 0.5, 0.5  # position within the spare space: 0 = left/top, 1 = right/bottom
        if self.motion == "pan_left":
            x = 1 - progress
        elif self.motion == "pan_right":
            x = progress
        elif self.motion == "pan_up":
            y = 1 - progress
        elif self.motion == "pan_down":
            y = progress

        left, top = spare_x * x, spare_y * y
        return left, top, left + view_w, top + view_h

    def frame(self, t: float) -> np.ndarray:
        # A fractional crop box gives smooth, jitter-free motion.
        return np.asarray(self.image.resize(self.size, Image.Resampling.BILINEAR, box=self.window(t)))

    def close(self) -> None:
        self.image.close()
