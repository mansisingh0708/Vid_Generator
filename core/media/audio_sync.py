"""Small helpers for WAV files: measure, speed up, and build the voice track.

All voice lines come from the same TTS model, so they share one format
(mono, 16-bit, same sample rate). That lets us handle them with Python's
built-in ``wave`` module. FFmpeg is only needed to speed a line up.
"""

import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

SAMPLE_WIDTH = 2  # bytes per sample (16-bit audio)
CHANNELS = 1      # mono


class AudioError(Exception):
    """Something went wrong while processing audio."""


@dataclass
class PlacedLine:
    """A voice line file and where it goes on the final track."""

    file: Path
    start: float  # seconds
    end: float    # seconds; anything longer is cut off here


def write_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    """Save raw 16-bit mono PCM audio as a WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(CHANNELS)
        file.setsampwidth(SAMPLE_WIDTH)
        file.setframerate(sample_rate)
        file.writeframes(pcm)


def read_wav(path: Path) -> tuple[bytes, int]:
    """Return (pcm_bytes, sample_rate) of a 16-bit mono WAV file."""
    with wave.open(str(path), "rb") as file:
        if file.getnchannels() != CHANNELS or file.getsampwidth() != SAMPLE_WIDTH:
            raise AudioError(f"{path.name} must be 16-bit mono audio")
        return file.readframes(file.getnframes()), file.getframerate()


def wav_duration(path: Path) -> float:
    """Length of a WAV file in seconds."""
    with wave.open(str(path), "rb") as file:
        return file.getnframes() / file.getframerate()


def speed_up(source: Path, target: Path, factor: float) -> None:
    """Make ``source`` play ``factor`` times faster (e.g. 1.1) without changing the pitch."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise AudioError("FFmpeg is not installed. Install it (Windows: winget install ffmpeg) and restart the terminal.")

    _, sample_rate = read_wav(source)
    command = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", str(source),
        "-filter:a", f"atempo={factor:.4f}",
        "-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le",  # keep the same format
        str(target),
    ]
    # stdin=DEVNULL: otherwise FFmpeg reads the keyboard and can swallow what the user types.
    result = subprocess.run(command, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        raise AudioError(f"FFmpeg could not speed up {source.name}: {result.stderr.strip()}")


# The "radio advert" sound: less boom, more presence and air, squeezed even, then made loud.
RADIO_FILTERS = ("highpass=f=80,equalizer=f=250:t=q:w=1:g=-2,equalizer=f=3500:t=q:w=1.2:g=4,"
                 "equalizer=f=9000:t=q:w=1:g=2,acompressor=threshold=-22dB:ratio=4:attack=3:release=80:makeup=4,"
                 "loudnorm=I=-16:TP=-1.5:LRA=7,alimiter=limit=0.95")


def radio_sound(pcm: bytes, sample_rate: int) -> bytes:
    """An advert line with the punchy "radio" sound (16-bit mono PCM in and out, same rate).
    Without FFmpeg (or if it fails) the line is kept as it was: it is only polish."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not pcm:
        return pcm
    raw = ["-f", "s16le", "-ar", str(sample_rate), "-ac", "1"]
    command = [ffmpeg, "-loglevel", "error", *raw, "-i", "pipe:0", "-af", RADIO_FILTERS, *raw, "pipe:1"]
    result = subprocess.run(command, input=pcm, capture_output=True)
    if result.returncode != 0 or not result.stdout:
        return pcm
    return result.stdout[: len(result.stdout) // 2 * 2]


def build_voice_track(lines: list[PlacedLine], total_seconds: float, target: Path) -> None:
    """Place every line at its start time on a silent track of ``total_seconds``.

    Each line is cut off at its ``end`` so it can never overlap the next one.
    """
    if not lines:
        raise AudioError("There are no voice lines to place")

    sample_rate = read_wav(lines[0].file)[1]
    track = bytearray(round(total_seconds * sample_rate) * SAMPLE_WIDTH)  # all zeros = silence

    for line in lines:
        pcm, rate = read_wav(line.file)
        if rate != sample_rate:
            raise AudioError(f"{line.file.name} is {rate} Hz but the other lines are {sample_rate} Hz")

        start = round(line.start * sample_rate) * SAMPLE_WIDTH
        end = min(round(line.end * sample_rate) * SAMPLE_WIDTH, len(track))
        if start >= end:
            continue  # the line starts after the track ends; nothing to place
        pcm = pcm[: end - start]
        track[start : start + len(pcm)] = pcm

    write_wav(target, bytes(track), sample_rate)
