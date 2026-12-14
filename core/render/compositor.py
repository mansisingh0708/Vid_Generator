"""Join the scenes end to end, with short crossfades (or white flashes).

Every scene starts exactly at its planned time, so later subtitles and voice
lines never drift. With a crossfade, a scene stays on screen a little longer
while the next one fades in over it; the total length does not change.
With ``flash``, each new scene starts bright white and clears in ``fade`` seconds,
a quick, punchy cut often seen in adverts.
"""

from typing import Protocol

import numpy as np


class Scene(Protocol):
    def frame(self, t: float) -> np.ndarray:
        """The picture ``t`` seconds after the scene started."""
        ...


class Timeline:
    def __init__(self, scenes: list[Scene], durations: list[float], fade: float, flash: bool = False):
        if not scenes or len(scenes) != len(durations):
            raise ValueError("Need exactly one duration per scene")
        self.scenes = scenes
        self.starts = [sum(durations[:i]) for i in range(len(durations))]
        self.duration = sum(durations)
        self.fade = min(fade, min(durations) / 2)
        self.flash = flash

    def frame(self, t: float) -> np.ndarray:
        # Find the last scene that has started by time t (the tiny 1e-9 hides rounding errors).
        index = 0
        for i, start in enumerate(self.starts):
            if start <= t + 1e-9:
                index = i
        since = t - self.starts[index]
        current = self.scenes[index].frame(since)
        if index == 0 or since >= self.fade:
            return current

        mix = since / self.fade
        if self.flash:  # white at the cut, clearing to the new scene
            return (255 * (1 - mix) + current * mix).astype(np.uint8)
        previous = self.scenes[index - 1].frame(t - self.starts[index - 1])
        return (previous * (1 - mix) + current * mix).astype(np.uint8)
