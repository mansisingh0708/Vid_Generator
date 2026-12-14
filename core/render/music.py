"""Background music made in code, for videos when assets/bgMusic.mp3 is missing.

    write_music(path, seconds=15, seed=7, upbeat=True)

Adverts get one of five styles (ADVERT_STYLES), so ads don't all sound alike:
* pop       120 beats a minute: chord stabs on the off-beats and a bouncing bass that "pump"
            with the kick drum, like modern pop and advert music.
* house     124: open hi-hats, a bass on every off-beat and syncopated piano chords.
* hip_hop    90: a laid-back swung beat, warm electric-piano chords and a deep bass.
* tropical  104: marimba and bass in the "3-3-2" rhythm of tropical pop, with a shaker.
* uplifting 116: a piano running up the chord, a bass on every beat, claps. Bright, "corporate".
Stories get "calm": soft held chords, a slow bass and a gentle broken chord, no drums.

Each video gets its style, key and chord order from ``seed``, so they don't all sound alike,
and the same video always gets the same music. It is original, so no licence is needed.
It is simple, though: a real track saved as assets/bgMusic.mp3 sounds better, and is used instead.

How a note is made: a sine wave at the note's pitch plus a few quieter ones at 2x, 3x, 4x...
that pitch (that is what makes it sound like an instrument), shaped by an "envelope" that
makes it start and fade like a plucked or held note.
"""

import wave
from pathlib import Path

import numpy as np

RATE = 44100
# Chord orders, as semitones above the key note: 0 = I, 5 = IV, 7 = V, 9 = vi (the pop favourites).
PROGRESSIONS = ([0, 7, 9, 5], [9, 5, 0, 7], [0, 9, 5, 7], [0, 5, 9, 7])
MAJOR, MINOR = [0, 4, 7], [0, 3, 7]  # the notes of a chord, in semitones above its root
TEMPO = {"pop": 120, "house": 124, "hip_hop": 90, "tropical": 104, "uplifting": 116, "calm": 84}  # beats a minute
ADVERT_STYLES = ("pop", "house", "hip_hop", "tropical", "uplifting")
PUMPING = ("pop", "house")  # styles whose chords and bass duck after every kick


def pick_style(seed: int, upbeat: bool = True) -> str:
    """The style a video gets: one of the advert styles, or "calm" for a story."""
    return ADVERT_STYLES[seed % len(ADVERT_STYLES)] if upbeat else "calm"


def write_music(path: Path, seconds: float, seed: int, upbeat: bool = True, style: str | None = None) -> Path:
    """Write ``seconds`` of music to ``path`` as a stereo WAV file."""
    samples = np.round(make_music(seconds, seed, upbeat, style) * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(samples.tobytes())
    return path


def make_music(seconds: float, seed: int, upbeat: bool = True, style: str | None = None) -> np.ndarray:
    """Stereo samples (n, 2) between -1 and 1. ``style``: one of TEMPO's names; None picks one from ``seed``."""
    style = style or pick_style(seed, upbeat)
    play_bar = BARS[style]
    rng = np.random.default_rng(seed)
    key = 40 + int(rng.integers(0, 8))  # the bass note of the key: E2 to B2 (MIDI note numbers)
    progression = PROGRESSIONS[int(rng.integers(len(PROGRESSIONS)))]
    beat = 60 / TEMPO[style]
    bar = 4 * beat
    length = int(seconds * RATE)
    music = Track(length)  # chords and bass
    drums = Track(length)

    for number in range(int(np.ceil(seconds / bar))):
        start = number * bar
        step = progression[number % len(progression)]
        root = key + step
        chord = [root + 12 + n for n in (MINOR if step == 9 else MAJOR)] + [root + 24]
        play_bar(music, drums, start, beat, root, chord, rng)

    if style in PUMPING:  # the chords and bass duck after every kick: the "pumping" sound of dance and advert music
        music.left *= _pump(length, beat)
        music.right *= _pump(length, beat)
    left, right = music.left + drums.left, music.right + drums.right
    track = np.stack([left, right], axis=1)
    track[: int(0.3 * RATE)] *= np.linspace(0, 1, int(0.3 * RATE))[:, None]  # no click at the start
    # Every style about as loud as the others (same average level), but never clipping.
    track *= 0.2 / max(1e-9, np.sqrt((track**2).mean()))
    return track * min(1.0, 0.8 / max(1e-9, np.abs(track).max()))


class Track:
    """Two channels of silence that sounds are added into."""

    def __init__(self, length: int):
        self.left = np.zeros(length)
        self.right = np.zeros(length)

    def add(self, sound: np.ndarray, start: float, gain: float = 1.0, pan: float = 0.0) -> None:
        """Add ``sound`` at ``start`` seconds. ``pan``: -1 left, 0 middle, 1 right."""
        first = int(start * RATE)
        if first >= len(self.left):
            return
        sound = sound[: len(self.left) - first] * gain
        self.left[first : first + len(sound)] += sound * min(1.0, 1 - pan)
        self.right[first : first + len(sound)] += sound * min(1.0, 1 + pan)


# Each style plays one bar (4 beats) at a time. ``start`` is in seconds, ``root`` the chord's bass
# note and ``chord`` its notes (three plus the root two octaves up), as MIDI note numbers.


def _pop_bar(music: Track, drums: Track, start: float, beat: float, root: int, chord: list[int], rng) -> None:
    for n in range(4):
        on_beat, off_beat = start + n * beat, start + (n + 0.5) * beat
        drums.add(_kick(), on_beat, gain=0.9)
        if n in (1, 3):
            drums.add(_clap(rng), on_beat, gain=0.35)
        drums.add(_hat(rng), off_beat, gain=0.12, pan=0.3)
        for note_number, note in enumerate(chord):  # a chord stab on every off-beat
            music.add(_note(note, 0.35, harmonics=5, decay=0.16), off_beat, gain=0.11, pan=(note_number - 1.5) / 4)
        for eighth, octave in ((0, 0), (0.5, 12)):  # a bouncing bass: low, then an octave up
            music.add(_note(root + octave, beat / 2, harmonics=3, decay=0.1), start + (n + eighth) * beat, gain=0.32)
    for note in chord[:3]:  # a soft held chord underneath
        music.add(_note(note, 4 * beat, harmonics=2, attack=0.08, decay=None), start, gain=0.05)


def _house_bar(music: Track, drums: Track, start: float, beat: float, root: int, chord: list[int], rng) -> None:
    for n in range(4):
        on_beat, off_beat = start + n * beat, start + (n + 0.5) * beat
        drums.add(_kick(), on_beat, gain=0.9)
        if n in (1, 3):
            drums.add(_clap(rng), on_beat, gain=0.3)
        drums.add(_hat(rng, decay=0.05), off_beat, gain=0.13, pan=0.25)  # an open hi-hat: "tss" on every off-beat
        music.add(_note(root, beat * 0.45, harmonics=4, decay=0.15), off_beat, gain=0.38)  # bass on the off-beat
    for at in (0, 0.75, 1.5, 2.5, 3):  # syncopated piano chords: the classic house rhythm
        for note_number, note in enumerate(chord[:3]):
            music.add(_note(note + 12, 0.4, harmonics=6, decay=0.22), start + at * beat, gain=0.08,
                      pan=(note_number - 1) / 3)


def _hip_hop_bar(music: Track, drums: Track, start: float, beat: float, root: int, chord: list[int], rng) -> None:
    for at in (0, 1.75, 2.5):
        drums.add(_kick(), start + at * beat, gain=0.95)
    for at in (1, 3):
        drums.add(_snare(rng), start + at * beat, gain=0.45)
    for n in range(4):  # hi-hats with "swing": the second one of each beat comes a little late
        drums.add(_hat(rng), start + n * beat, gain=0.13, pan=0.25)
        drums.add(_hat(rng), start + (n + 0.6) * beat, gain=0.08, pan=0.25)
    seventh = chord[0] + (10 if chord[1] - chord[0] == 3 else 11)  # a 7th makes the chords warm and jazzy
    for at in (0, 2):  # an electric piano, twice a bar
        for note_number, note in enumerate(chord[:3] + [seventh]):
            music.add(_note(note, 2 * beat, harmonics=2, attack=0.01, decay=0.9), start + at * beat, gain=0.07,
                      pan=(note_number - 1.5) / 4)
    for at, beats in ((0, 1.5), (1.75, 0.6), (2.5, 1.4)):  # a deep bass that follows the kick drum
        music.add(_note(root, beats * beat, harmonics=2, attack=0.01, decay=None), start + at * beat, gain=0.4)


def _tropical_bar(music: Track, drums: Track, start: float, beat: float, root: int, chord: list[int], rng) -> None:
    for n in range(4):
        drums.add(_kick(), start + n * beat, gain=0.65)
        if n in (1, 3):
            drums.add(_clap(rng), start + n * beat, gain=0.25)
        for sixteenth in range(4):  # a shaker
            drums.add(_hat(rng, decay=0.03), start + (n + sixteenth / 4) * beat, gain=0.07 if sixteenth else 0.1,
                      pan=-0.3)
    for at in (0, 1.5, 3):  # "3-3-2": the bass and the loudest marimba notes land on these
        music.add(_note(root, 1.2 * beat, harmonics=3, decay=0.25), start + at * beat, gain=0.35)
    for eighth, chord_note in enumerate((0, 1, 2, 3, 2, 1, 2, 3)):
        loud = eighth in (0, 3, 6)
        music.add(_marimba(chord[chord_note] + 12), start + eighth * beat / 2, gain=0.13 if loud else 0.08,
                  pan=(chord_note - 1.5) / 4)


def _uplifting_bar(music: Track, drums: Track, start: float, beat: float, root: int, chord: list[int], rng) -> None:
    for n in range(4):
        on_beat = start + n * beat
        drums.add(_kick(), on_beat, gain=0.8)
        if n in (1, 3):
            drums.add(_clap(rng), on_beat, gain=0.35)
        drums.add(_hat(rng), on_beat + beat / 2, gain=0.1, pan=0.3)
        music.add(_note(root, beat * 0.9, harmonics=3, decay=0.4), on_beat, gain=0.3)  # bass on every beat
    for eighth, chord_note in enumerate((0, 1, 2, 3, 0, 1, 2, 3)):  # a piano running up the chord
        music.add(_note(chord[chord_note] + 12, 0.6, harmonics=6, decay=0.3), start + eighth * beat / 2, gain=0.08,
                  pan=(chord_note - 1.5) / 4)
    for note in chord[:3]:  # a soft held chord underneath
        music.add(_note(note, 4 * beat, harmonics=2, attack=0.15, decay=None), start, gain=0.06)


def _calm_bar(music: Track, drums: Track, start: float, beat: float, root: int, chord: list[int], rng) -> None:
    bar = 4 * beat  # no drums
    for note in chord[:3]:  # held chord, slightly longer than the bar so bars melt into each other
        music.add(_note(note, bar + 0.6, harmonics=3, attack=0.4, decay=None), start, gain=0.09)
    music.add(_note(root, bar, harmonics=2, attack=0.05, decay=1.2), start, gain=0.35)
    for n, note in enumerate(chord):  # a gentle broken chord, one note a beat
        music.add(_note(note + 12, 1.2, harmonics=3, decay=0.5), start + n * beat, gain=0.06, pan=(n - 1.5) / 3)


BARS = {"pop": _pop_bar, "house": _house_bar, "hip_hop": _hip_hop_bar, "tropical": _tropical_bar,
        "uplifting": _uplifting_bar, "calm": _calm_bar}


def _frequency(midi_note: int) -> float:
    return 440.0 * 2 ** ((midi_note - 69) / 12)  # note 69 is the A at 440 Hz


def _note(midi_note: int, seconds: float, harmonics: int, attack: float = 0.005, decay: float | None = 0.3):
    """One note. ``decay``: seconds to fade (a plucked note); None: held, fading only at its end."""
    t = np.arange(int(seconds * RATE)) / RATE
    pitch = _frequency(midi_note)
    sound = sum(np.sin(2 * np.pi * pitch * k * t) / k for k in range(1, harmonics + 1) if pitch * k < 12000)
    envelope = np.minimum(1.0, t / attack)
    if decay is not None:
        envelope *= np.exp(-t / decay)
    else:
        envelope *= np.minimum(1.0, (seconds - t) / 0.3)  # fade out over the last 0.3 s
    return sound * envelope


def _marimba(midi_note: int) -> np.ndarray:
    """A wooden "bonk": the note plus a quick, quiet ring two octaves up."""
    return _note(midi_note, 0.4, harmonics=1, decay=0.12) + 0.3 * _note(midi_note + 24, 0.4, harmonics=1, decay=0.03)


def _kick() -> np.ndarray:
    """A deep thump: a low tone that drops quickly in pitch."""
    t = np.arange(int(0.35 * RATE)) / RATE
    pitch = 45 + 90 * np.exp(-t / 0.03)
    return np.sin(2 * np.pi * np.cumsum(pitch) / RATE) * np.exp(-t / 0.12)


def _clap(rng) -> np.ndarray:
    """A short burst of noise with the hiss and the boom taken out."""
    t = np.arange(int(0.2 * RATE)) / RATE
    noise = rng.normal(0, 1, len(t))
    middle = _smooth(noise, 3) - _smooth(noise, 30)
    return middle * np.exp(-t / 0.06) * 2


def _snare(rng) -> np.ndarray:
    """A clap with a longer tail and a short low "body": a hip-hop snare."""
    t = np.arange(int(0.3 * RATE)) / RATE
    noise = rng.normal(0, 1, len(t))
    rattle = (_smooth(noise, 2) - _smooth(noise, 20)) * np.exp(-t / 0.09) * 2
    return rattle + np.sin(2 * np.pi * 185 * t) * np.exp(-t / 0.04)


def _hat(rng, decay: float = 0.015) -> np.ndarray:
    """A tiny "tss": only the high part of a burst of noise. A longer ``decay`` is an open hi-hat or a shaker."""
    t = np.arange(int(max(0.06, 4 * decay) * RATE)) / RATE
    noise = rng.normal(0, 1, len(t))
    return (noise - _smooth(noise, 6)) * np.exp(-t / decay)


def _smooth(signal: np.ndarray, width: int) -> np.ndarray:
    return np.convolve(signal, np.ones(width) / width, mode="same")


def _pump(length: int, beat: float) -> np.ndarray:
    """Volume that dips right after each beat and swells back, for the whole track."""
    t = (np.arange(length) / RATE) % beat
    return 1 - 0.55 * np.exp(-t / 0.09)
