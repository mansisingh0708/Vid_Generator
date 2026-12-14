"""Free narration: the Kokoro voice model, run on this computer (no account, no key, no daily limit).

    tts = KokoroTTS(models_dir)                   # data/models/kokoro
    pcm, rate = tts.speak("Meet SolaGlow.", "marin")

Kokoro (82M parameters, Apache 2.0 licence) runs through the kokoro-onnx package
(MIT) on the CPU (~1.5 s of work per second of speech on a busy laptop). Its two files are downloaded
once from the kokoro-onnx GitHub release (~190 MB) the first time it speaks, and
kept in data/models/kokoro/, so Docker keeps them too (./data is a volume).

It returns the same 24 kHz, 16-bit mono PCM as the other voices, so the rest of the
voice pipeline does not change. The job's voice ("marin") is an OpenAI voice;
Kokoro has its own, so it always speaks with ``voice`` from KOKORO_VOICE.
Kokoro has no "instructions" field, so it cannot be told "sound excited". An advert (any
line with a ``style``) gets its punch in other ways instead, the user's pick from free
samples (2026-12-08, sample "E" at 1.1):
* it speaks at ADVERT_SPEED, a little quicker, because the stress below takes time;
* the words the script marked to stress ("*Zero* transfer") are held a little longer
  (their stressed vowel is lengthened in Kokoro's phonemes) and made louder;
* the line gets a "radio advert" sound (audio_sync.radio_sound): clearer, punchier, louder.
"""

import re
import threading
from pathlib import Path

import httpx
import numpy as np

from core.media.audio_sync import AudioError, radio_sound
from core.media.voice_synthesizer import trim_trailing_silence

SAMPLE_RATE = 24000  # what the other voices return
RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
MODEL_FILE = "kokoro-v1.0.fp16.onnx"  # 164 MB; sounds like the full 326 MB model (int8 is smaller but worse)
VOICES_FILE = "voices-v1.0.bin"       # 28 MB, all 54 voices
# Kokoro's own pace: ~3.2 words a second with af_heart (measured 2026-12-08). The scripts get more
# words to match (config.VOICE_PACE), because slowing it to 0.75 sounded sleepy.
NATURAL_SPEED = 1.0
ADVERT_SPEED = 1.1     # adverts: the held, stressed words slow a line down, so it is said a little quicker
STRESS_GAIN_DB = 5.0   # how much louder a stressed word is
VOWELS = "aeiouæɑɒɔəɛɜɪʊʌɐ"  # Kokoro's vowel symbols (enough to find a word's stressed vowel)


class KokoroTTS:
    same_every_time = True  # the same words always give the same audio: no point re-voicing a line
    can_stress = True       # understands "*word*" marks (voice_synthesizer.mark_stress)

    def __init__(self, models_dir: Path, voice: str = "af_heart", speed: float = NATURAL_SPEED, *, model=None):
        self.models_dir = models_dir
        self.voice = voice
        self.speed = speed
        self._model = model  # tests pass a fake; otherwise loaded on first use
        self._lock = threading.Lock()  # one line at a time: the model is not made for parallel calls
        self.characters = 0

    def label(self, voice: str) -> str:
        """Who says the lines (saved next to each line), so lines an older job got from another
        voice are never mixed with Kokoro's: they are voiced again."""
        return f"kokoro:{self.voice}"

    def speak(self, text: str, voice: str, style: str | None = None) -> tuple[bytes, int]:
        # ``voice`` is the job's OpenAI voice, which Kokoro does not have: self.voice is used.
        # ``style`` is only given to adverts (config.ADVERT_VOICE_STYLE): Kokoro cannot read it, so it
        # means "say it like an advert" (see the top of this file).
        advert = style is not None
        plain, marks = read_marks(text)
        lang = _language(self.voice)
        with self._lock:
            model = self._load()
            if advert and any(marks):
                phonemes = hold_stressed_vowels(model.tokenizer.phonemize(plain, lang), marks)
                samples, rate, timings = model.create_timed(phonemes, voice=self.voice, speed=ADVERT_SPEED,
                                                            is_phonemes=True)
            else:
                samples, rate = model.create(plain, voice=self.voice, speed=ADVERT_SPEED if advert else self.speed,
                                             lang=lang)
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not len(samples):
            raise AudioError("Kokoro returned no audio")
        if advert and any(marks):
            samples = louder_words(samples, rate, word_times(timings), marks)
        if rate != SAMPLE_RATE:
            samples = _resample(samples, rate, SAMPLE_RATE)
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        if advert:
            pcm = radio_sound(pcm, SAMPLE_RATE)
        self.characters += len(plain)
        return trim_trailing_silence(pcm, SAMPLE_RATE), SAMPLE_RATE

    def _load(self):
        if self._model is None:
            try:
                from kokoro_onnx import Kokoro
            except ImportError:
                raise AudioError("The free voice needs the kokoro-onnx package: run  uv add kokoro-onnx") from None
            import onnxruntime
            onnxruntime.set_default_logger_severity(3)  # errors only: the fp16 model prints hundreds of harmless notes
            model, voices = download_model(self.models_dir)
            self._model = Kokoro(str(model), str(voices))
        return self._model


def download_model(models_dir: Path) -> tuple[Path, Path]:
    """The model and voice files, downloaded once (free) if they are not there yet."""
    models_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for name in (MODEL_FILE, VOICES_FILE):
        target = models_dir / name
        if not target.is_file():
            partial = target.with_name(f"{name}.partial")
            print(f"Downloading the free voice model {name} (once)...")
            with httpx.stream("GET", f"{RELEASE}/{name}", follow_redirects=True, timeout=300) as response:
                if response.status_code != 200:
                    raise AudioError(f"Could not download {name} ({response.status_code})")
                with partial.open("wb") as file:
                    for chunk in response.iter_bytes():
                        file.write(chunk)
            partial.replace(target)  # a broken download never looks finished
        files.append(target)
    return files[0], files[1]


# ── Stress, for adverts ─────────────────────────────────────────────────────


def read_marks(text: str) -> tuple[str, list[bool]]:
    """read_marks("Get it *now!*") == ("Get it now!", [False, False, True]): the words, and which to stress."""
    words = text.split()
    return " ".join(word.replace("*", "") for word in words), ["*" in word for word in words]


def hold_stressed_vowels(phonemes: str, marks: list[bool]) -> str:
    """Lengthen the stressed vowel of each marked word ("nˈaʊ" -> "nˈaːʊ"), so Kokoro holds it a moment.
    Kokoro's phonemes keep the words in order, split by spaces, like the text."""
    words = phonemes.split(" ")
    if len(words) != len(marks):
        return phonemes  # numbers or symbols turned into more words: no stretching rather than the wrong word
    held = []
    for word, marked in zip(words, marks):
        if marked:
            word = re.sub(f"(ˈ[{VOWELS}]ː?)", lambda found: found.group(1) + "ː", word, count=1)
        held.append(word)
    return " ".join(held)


def word_times(timings) -> list[tuple[float, float]]:
    """(start, end) in seconds of every word, from Kokoro's timing of each sound (words end at a space)."""
    spans, start, end = [], None, None
    for sound in timings:
        if sound.phoneme == " ":
            if start is not None:
                spans.append((start, end))
            start = None
        elif sound.phoneme not in ".,!?;:—…\"":
            start = sound.start if start is None else start
            end = sound.end
    if start is not None:
        spans.append((start, end))
    return spans


def louder_words(samples: np.ndarray, rate: int, spans: list[tuple[float, float]], marks: list[bool]) -> np.ndarray:
    """Raise the marked words by STRESS_GAIN_DB, with 30 ms ramps so there are no clicks."""
    if len(spans) != len(marks):
        return samples  # the timings did not line up with the words: leave the line as it is
    gain = np.ones(len(samples), dtype=np.float32)
    boost = 10 ** (STRESS_GAIN_DB / 20)
    for (start, end), marked in zip(spans, marks):
        first, last = int(start * rate), min(len(samples), int(end * rate))
        if not marked or last <= first:
            continue
        shape = np.full(last - first, boost, dtype=np.float32)
        ramp = min(int(0.03 * rate), (last - first) // 2)
        if ramp:
            shape[:ramp] = np.linspace(1, boost, ramp)
            shape[-ramp:] = np.linspace(boost, 1, ramp)
        gain[first:last] = np.maximum(gain[first:last], shape)
    louder = samples * gain
    return louder / max(1.0, float(np.abs(louder).max()))  # never clip


def _language(voice: str) -> str:
    """Kokoro voices start with their accent: "af_heart" is American, "bf_emma" British."""
    return "en-gb" if voice.startswith("b") else "en-us"


def _resample(samples: np.ndarray, rate: int, new_rate: int) -> np.ndarray:
    """Plain linear resampling: enough for speech going to a 24 kHz track."""
    length = round(len(samples) * new_rate / rate)
    return np.interp(np.linspace(0, len(samples) - 1, length), np.arange(len(samples)), samples).astype(np.float32)
