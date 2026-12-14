"""Voice the script one line at a time, fit each line into its time slot,
and join them into one voice track.

    result = synthesize_voice(script, "Kore", tts, llm, paths)

For each line (see "Voice Generation" in architecture.txt):

1. Voice it. If it is more than 10% too long, voice it again (up to 2 more times).
2. Still too long? Ask the AI for a shorter line and voice that.
3. Shorter than its slot  -> keep it; the rest of the slot stays silent.
   Up to 10% too long     -> speed it up with FFmpeg so it fits exactly.

Pace: a line's ``speed`` (the user's slider, e.g. 1.2) times ``speed`` here (1.1 when the
video is fast-paced) makes FFmpeg play it faster or slower. A slower line is slowed only
as far as it still fits its slot. Changing the pace re-uses the voiced lines: no new TTS calls.
"""

import io
import math
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from google import genai
from google.genai import types

from core.llm import LLM, SERVICE_ERRORS, call_with_retries
from core.media.audio_sync import AudioError, PlacedLine, build_voice_track, speed_up, wav_duration, write_wav
from core.planning.script_writer import cut_to_words, shorten_line
from shared.config import MAX_TEMPO_SPEEDUP, MAX_VOICE_RETRIES, TTS_SECONDS_BETWEEN_CALLS, get_settings
from shared.events import EventLog
from shared.paths import JobPaths
from shared.schemas import Script, ScriptLine

DEFAULT_SAMPLE_RATE = 24000  # what Gemini TTS returns
SILENCE_LEVEL = 500          # quieter than this (out of 32767) counts as silence
KEEP_AFTER_SPEECH = 0.05     # seconds of trailing silence to keep, so words don't end abruptly


MAX_CUTS = 3  # after the AI's shorter line: at most this many more cuts by code


class VoiceTooLong(Exception):
    """A line could not be made to fit its scene. No longer raised by synthesize_voice (a long line is
    cut by code until it fits); kept so older callers still import it."""


class TTS(Protocol):
    def speak(self, text: str, voice: str, style: str | None = None) -> tuple[bytes, int]:
        """Return (16-bit mono PCM audio, sample rate). ``style``: how to sound, e.g. energetic."""
        ...


class GeminiTTS:
    def __init__(self, api_key: str, model: str, min_interval: float = TTS_SECONDS_BETWEEN_CALLS):
        # Voice settings exist only in the v1beta API; the SDK's default (v1) rejects them.
        self.client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        self.model = model
        self.min_interval = min_interval
        self._last_call: float | None = None

    def speak(self, text: str, voice: str, style: str | None = None) -> tuple[bytes, int]:
        # ``style`` is not used: Gemini has no separate field for it, and would read it aloud.
        config = types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(voice=voice)),
        )
        if self._last_call is not None:  # stay under the per-minute limit
            time.sleep(max(0.0, self.min_interval - (time.monotonic() - self._last_call)))
        try:
            # Send only the words: current TTS models read any instruction text aloud.
            response = call_with_retries(
                lambda: self.client.models.generate_content(model=self.model, contents=text, config=config)
            )
        finally:
            self._last_call = time.monotonic()
        try:
            audio = response.candidates[0].content.parts[0].inline_data
        except (IndexError, TypeError, AttributeError):
            audio = None
        if audio is None or not audio.data:
            raise AudioError("Gemini TTS returned no audio")
        if audio.data[:4] == b"RIFF":  # current models send a whole WAV file
            pcm, rate = pcm_from_wav(audio.data)
        else:  # older models sent raw PCM
            pcm, rate = audio.data, sample_rate_from(audio.mime_type)
        return trim_trailing_silence(pcm, rate), rate


def trim_trailing_silence(pcm: bytes, sample_rate: int) -> bytes:
    """Drop the quiet tail, so only the spoken part counts towards the line's length."""
    samples = np.frombuffer(pcm, dtype="<i2")
    loud = np.nonzero(np.abs(samples.astype(np.int32)) > SILENCE_LEVEL)[0]
    if not len(loud):
        return pcm
    end = min(len(samples), loud[-1] + 1 + round(KEEP_AFTER_SPEECH * sample_rate))
    return samples[:end].tobytes()


def pcm_from_wav(data: bytes) -> tuple[bytes, int]:
    """(16-bit mono PCM, sample rate) from the bytes of a WAV file."""
    with wave.open(io.BytesIO(data), "rb") as file:
        if file.getnchannels() != 1 or file.getsampwidth() != 2:
            raise AudioError("Gemini TTS returned audio that is not 16-bit mono")
        return file.readframes(file.getnframes()), file.getframerate()


def sample_rate_from(mime_type: str | None) -> int:
    """Read the rate from a type like "audio/L16;codec=pcm;rate=24000"."""
    for part in (mime_type or "").split(";"):
        key, _, value = part.strip().partition("=")
        if key == "rate" and value.isdigit():
            return int(value)
    return DEFAULT_SAMPLE_RATE


FALLBACK_MINUTES = 30  # after the main voice fails, the backup voices everything for this long


class FallbackTTS:
    """The main voice, and a backup used when it fails (an outage, no quota, a model shut down).

    So that one video never mixes two different voices, ``label`` names who is speaking now:
    when it changes in the middle of a script, synthesize_voice voices every line again."""

    def __init__(self, main: TTS, backup: TTS, backup_name: str, clock: Callable[[], float] = time.monotonic):
        self.main, self.backup, self.backup_name = main, backup, backup_name
        self._clock = clock
        self._failed_at: float | None = None
        self.last_error = ""

    def using_backup(self) -> bool:
        return self._failed_at is not None and self._clock() - self._failed_at < FALLBACK_MINUTES * 60

    def label(self, voice: str) -> str:
        return f"{self.backup_name}" if self.using_backup() else voice

    def speak(self, text: str, voice: str, style: str | None = None) -> tuple[bytes, int]:
        if not self.using_backup():
            try:
                return self.main.speak(text, voice, style=style)
            except (*SERVICE_ERRORS, AudioError) as error:
                self._failed_at = self._clock()
                self.last_error = str(error)
        return self.backup.speak(text, voice, style=style)


def voice_label(tts: TTS, voice: str) -> str:
    """Who says the lines: the job's voice, or the backup's when the main voice failed."""
    return tts.label(voice) if hasattr(tts, "label") else voice


def default_tts() -> TTS:
    """The voice chosen by TTS_PROVIDER in .env (see shared/config.py): the free Kokoro voice
    unless another is chosen. ElevenLabs on Kie.ai is its backup (TTS_FALLBACK=kie, the default,
    when a Kie.ai key is set; paid, and only used when the main voice fails)."""
    settings = get_settings()
    if settings.tts_provider == "kie":
        return _kie_tts(settings)
    if settings.tts_provider == "kokoro":
        return _kokoro_tts(settings)  # no paid backup behind the free voice: it runs here, nothing to go down
    if settings.tts_provider == "openai":
        from core.media.openai_tts import OpenAITTS  # imported here: it imports this module
        main = OpenAITTS(settings.require_openai_key(), settings.openai_tts_model, settings.openai_tts_speed,
                         default_voice=settings.openai_voice)
    else:
        main = GeminiTTS(api_key=settings.require_gemini_key(), model=settings.tts_model)
    if settings.tts_fallback == "kie" and settings.kie_api_key:
        return FallbackTTS(main, _kie_tts(settings), f"kie:{settings.kie_tts_voice}")
    return main


def _kokoro_tts(settings) -> TTS:
    """The free voice. Said at start-up if its package is missing, so the paid backup is never used instead."""
    import importlib.util

    from core.media.kokoro_tts import KokoroTTS  # imported here: it imports this module
    from shared.config import ConfigError
    if importlib.util.find_spec("kokoro_onnx") is None:
        raise ConfigError("TTS_PROVIDER is kokoro (the free voice), but its package is not installed. "
                          "Run: uv add kokoro-onnx  (or set TTS_PROVIDER=openai in .env)")
    return KokoroTTS(settings.data_dir / "models" / "kokoro", settings.kokoro_voice)


def _kie_tts(settings) -> TTS:
    from core.media.kie_tts import KieTTS  # imported here: it imports this module
    from core.media.kie_video import default_videos
    return KieTTS(default_videos(), settings.kie_tts_voice, settings.kie_tts_model, settings.openai_tts_speed)


@dataclass
class VoiceResult:
    script: Script    # the same script, unless a line had to be shortened
    voice_file: Path  # the finished track, exactly as long as the video
    tts_calls: int    # how many lines were voiced, for cost tracking


def synthesize_voice(
    script: Script,
    voice: str,
    tts: TTS,
    llm: LLM,
    paths: JobPaths,
    log: EventLog | None = None,
    style: str | None = None,  # how the narrator sounds, e.g. config.ADVERT_VOICE_STYLE
    speed: float = 1.0,        # every line this much faster, e.g. config.FAST_PACED_VOICE_SPEED
) -> VoiceResult:
    tts_calls = 0
    for _ in range(2):  # a second pass only if the main voice failed half-way (see FallbackTTS)
        speaker = voice_label(tts, voice)
        placed_lines, final_lines = [], []
        for number, line in enumerate(script.lines, start=1):
            file, text, calls = _voice_line(number, line, voice, tts, llm, paths, log, style, speed)
            placed_lines.append(PlacedLine(file=file, start=line.start, end=line.end))
            spoken = round(min(wav_duration(file), line.duration), 3)
            final_lines.append(line.model_copy(update={"text": text, "spoken": spoken}))
            tts_calls += calls
        if voice_label(tts, voice) == speaker:
            break
        if log:  # the lines before the switch were said by the other voice: say them again
            log.log("voice_switched", to=voice_label(tts, voice), reason=getattr(tts, "last_error", ""))

    build_voice_track(placed_lines, total_seconds=script.lines[-1].end, target=paths.voice_file)
    return VoiceResult(script=Script(lines=final_lines), voice_file=paths.voice_file, tts_calls=tts_calls)


def _voice_line(
    number: int, line: ScriptLine, voice: str, tts: TTS, llm: LLM, paths: JobPaths, log: EventLog | None,
    style: str | None = None,
    speed: float = 1.0,
) -> tuple[Path, str, int]:
    """Voice one line until it fits. Returns (file to use, final text, TTS calls made)."""
    raw_file = paths.voice_line_file(number)
    text = line.text
    pace = line.speed * speed
    # A line that will be played faster may be voiced longer than its slot: it is sped up anyway.
    # The user's pace slider never makes a line "too long": slowing it down (e.g. 0.95x) only goes
    # as far as it still fits (step 3), so moving the slider never re-voices or shortens a line.
    room = line.duration * max(pace, speed, 1.0)

    # 1. Voice it (or reuse it from an earlier run), and re-voice
    #    if it's far too long (TTS speed varies a little each time).
    ratio = _reuse(raw_file, text, voice_label(tts, voice), room)
    calls = 0
    if ratio is None:
        ratio = _speak(tts, text, voice, raw_file, room, style, line.stress)
        calls = 1
    # Some voices (Kokoro) say a line exactly the same way every time: asking again cannot help.
    retries = 0 if getattr(tts, "same_every_time", False) else MAX_VOICE_RETRIES
    while ratio > MAX_TEMPO_SPEEDUP and calls <= retries:
        ratio = _speak(tts, text, voice, raw_file, room, style, line.stress)
        calls += 1

    # 2. Still too long: use fewer words. The AI shortens it; if its line is still too long (or the AI
    #    is not answering), code cuts words until it fits. A long line never stops the video.
    shortened = False
    if ratio > MAX_TEMPO_SPEEDUP:
        max_words = _words_that_fit(text, ratio)
        try:
            text = shorten_line(text, max_words, llm)
        except Exception:  # the AI kept giving too many words, or did not answer: cut the line instead
            text = cut_to_words(text, max_words)
        ratio = _speak(tts, text, voice, raw_file, room, style, line.stress)
        calls += 1
        shortened = True
        for _ in range(MAX_CUTS):
            if ratio <= MAX_TEMPO_SPEEDUP or len(text.split()) <= 1:
                break
            text = cut_to_words(text, _words_that_fit(text, ratio))
            ratio = _speak(tts, text, voice, raw_file, room, style, line.stress)
            calls += 1
        # Still a little long after all that (rare): step 3 speeds it up as much as it must.

    # 3. Fit it into the slot, at the pace asked for. Faster than that only if it must, to fit.
    tempo = max(pace, ratio * room / line.duration)  # the second one: how much faster it must go to fit
    if abs(tempo - 1) < 0.005:
        file, action = raw_file, "padded"
    else:
        file, action = raw_file.with_name(f"line_{number}_timed.wav"), "sped_up" if tempo > 1 else "slowed"
        speed_up(raw_file, file, factor=tempo)

    if log:
        log.log("voice_line", line=number, slot=line.duration, ratio=round(ratio, 3), tempo=round(tempo, 3),
                action=action, tts_calls=calls, shortened=shortened)
    return file, text, calls


def mark_stress(text: str, stress: list[str]) -> str:
    """mark_stress("Zero transfer, all morning.", ["zero"]) == "*Zero* transfer, all morning."
    Words are matched without case or punctuation; a stressed word no longer in the line is skipped."""
    wanted = {_bare(word) for word in stress}
    marked = []
    for word in text.split():
        bare = _bare(word)
        if bare and bare in wanted:
            start = len(word) - len(word.lstrip("\"'(¿¡"))
            end = len(word.rstrip(".,!?;:\"')…—-"))
            word = f"{word[:start]}*{word[start:end]}*{word[end:]}"
        marked.append(word)
    return " ".join(marked)


def _bare(word: str) -> str:
    return "".join(ch for ch in word.lower() if ch.isalnum() or ch == "'")


def _words_that_fit(text: str, ratio: float) -> int:
    """How many words of ``text`` should fit, when it is now ``ratio`` times its slot. Always fewer than now."""
    words = len(text.split())
    return max(1, min(words - 1, math.floor(words / ratio * 0.9)))


def _speak(tts: TTS, text: str, voice: str, file: Path, slot: float, style: str | None = None,
           stress: list[str] | None = None) -> float:
    """Voice ``text`` into ``file`` and return how long it is compared to ``slot`` seconds.
    A voice that can punch words (``can_stress``, e.g. Kokoro) gets them marked: "get it *now*"."""
    said = mark_stress(text, stress) if stress and getattr(tts, "can_stress", False) else text
    pcm, sample_rate = tts.speak(said, voice, style=style)
    write_wav(file, pcm, sample_rate)
    # Who said it is read after speaking: the backup may have taken over during this call.
    _said_file(file).write_text(f"{voice_label(tts, voice)}\n{text}", encoding="utf-8")
    return wav_duration(file) / slot


def _reuse(file: Path, text: str, voice: str, slot: float) -> float | None:
    """The ratio of an existing recording of exactly this text and voice, or None."""
    said = _said_file(file)
    if file.is_file() and said.is_file() and said.read_text(encoding="utf-8") == f"{voice}\n{text}":
        return wav_duration(file) / slot
    return None


def _said_file(file: Path) -> Path:
    """Notes what a voice line file says, so it can be reused safely."""
    return file.with_suffix(".txt")
