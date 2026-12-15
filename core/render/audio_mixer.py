"""Mix the narration with background music, lowering the music while the voice speaks."""

from pathlib import Path

import numpy as np
from moviepy import AudioFileClip

SAMPLE_RATE = 44100
WINDOW_SECONDS = 0.05
SPEECH_LEVEL = 0.01         # louder than this counts as speech
HOLD_SECONDS = 0.25         # stay lowered through short pauses between words
RAMP_SECONDS = 0.2          # how gradually the music moves between the two levels
MUSIC_FADE_OUT_SECONDS = 1.0


def load_audio(path: Path) -> np.ndarray:
    """The file as stereo samples (n, 2) at SAMPLE_RATE."""
    clip = AudioFileClip(str(path), fps=SAMPLE_RATE)
    try:
        # to_soundarray can ask for a sample just past the end, so read in one safe pass.
        samples = np.concatenate(list(clip.iter_chunks(chunksize=SAMPLE_RATE, fps=SAMPLE_RATE)))
    finally:
        clip.close()
    if samples.ndim == 1:
        samples = samples[:, None]
    return np.repeat(samples, 2, axis=1) if samples.shape[1] == 1 else samples[:, :2]


def fit_length(samples: np.ndarray, length: int) -> np.ndarray:
    """Trim, or pad with silence, to exactly ``length`` samples."""
    if len(samples) >= length:
        return samples[:length]
    return np.concatenate([samples, np.zeros((length - len(samples), 2))])


def music_gain(voice: np.ndarray, under_voice: float, in_gaps: float) -> np.ndarray:
    """The music volume for every sample, based on when the voice is actually heard."""
    window = int(SAMPLE_RATE * WINDOW_SECONDS)
    count = int(np.ceil(len(voice) / window))
    speaking = np.array([np.abs(voice[i * window : (i + 1) * window]).mean() > SPEECH_LEVEL for i in range(count)])

    hold = int(HOLD_SECONDS / WINDOW_SECONDS)
    held = np.array([speaking[max(0, i - hold) : i + hold + 1].any() for i in range(count)])
    gain = np.where(held, under_voice, in_gaps)

    ramp = max(1, int(RAMP_SECONDS / WINDOW_SECONDS))
    padded = np.pad(gain, (ramp // 2, ramp - 1 - ramp // 2), mode="edge")
    gain = np.convolve(padded, np.ones(ramp) / ramp, mode="valid")

    return np.repeat(gain, window)[: len(voice)]


def mix(
    duration: float,
    voice_file: Path | None,
    music_file: Path | None,
    under_voice: float,
    in_gaps: float,
) -> np.ndarray | None:
    """The final stereo soundtrack, or None if there is neither voice nor music."""
    if voice_file is None and music_file is None:
        return None

    length = round(duration * SAMPLE_RATE)
    voice = fit_length(load_audio(voice_file), length) if voice_file else np.zeros((length, 2))
    if music_file is None:
        return voice

    music = load_audio(music_file)
    if not len(music):
        return voice
    music = np.tile(music, (int(np.ceil(length / len(music))), 1))[:length].copy()  # loop if short

    fade = min(length, int(MUSIC_FADE_OUT_SECONDS * SAMPLE_RATE))
    music[-fade:] *= np.linspace(1, 0, fade)[:, None]

    gain = music_gain(voice, under_voice, in_gaps)
    mixed = voice + music * gain[:, None]
    peak = np.abs(mixed).max()
    return mixed * min(1.0, 0.98 / peak) if peak else mixed  # too loud in places: turned down a little, never clipped
