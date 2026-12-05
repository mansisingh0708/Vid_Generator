"""Voice the script one line at a time, fit each line into its time slot,
and join them into one voice track.

    result = synthesize_voice(script, "Kore", tts, llm, paths)

For each line (see "Voice Generation" in architecture.txt):

1. Voice it. If it is more than 10% too long, voice it again (up to 2 more times).
2. Still too long? Ask the AI for a shorter line and voice that.
3. Shorter than its slot  -> keep it; the rest of the slot stays silent.
   Up to 10% too long     -> speed it up with FFmpeg so it fits exactly.
"""

import io
import math
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from google import genai
from google.genai import types

from core.llm import LLM, LLMBadOutput, call_with_retries
from core.media.audio_sync import AudioError, PlacedLine, build_voice_track, speed_up, wav_duration, write_wav
from core.planning.script_writer import shorten_line
from shared.config import MAX_TEMPO_SPEEDUP, MAX_VOICE_RETRIES, TTS_SECONDS_BETWEEN_CALLS, get_settings
from shared.events import EventLog
from shared.paths import JobPaths
from shared.schemas import Script, ScriptLine

DEFAULT_SAMPLE_RATE = 24000  # what Gemini TTS returns
SILENCE_LEVEL = 500          # quieter than this (out of 32767) counts as silence
KEEP_AFTER_SPEECH = 0.05     # seconds of trailing silence to keep, so words don't end abruptly


class VoiceTooLong(Exception):
    """A line could not be made to fit its scene, even after shortening."""


class TTS(Protocol):
    def speak(self, text: str, voice: str) -> tuple[bytes, int]:
        """Return (16-bit mono PCM audio, sample rate)."""
        ...


class GeminiTTS:
    def __init__(self, api_key: str, model: str, min_interval: float = TTS_SECONDS_BETWEEN_CALLS):
        # Voice settings exist only in the v1beta API; the SDK's default (v1) rejects them.
        self.client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        self.model = model
        self.min_interval = min_interval
        self._last_call: float | None = None

    def speak(self, text: str, voice: str) -> tuple[bytes, int]:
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


def default_tts() -> TTS:
    """The voice chosen by TTS_PROVIDER in .env (see shared/config.py)."""
    settings = get_settings()
    if settings.tts_provider == "openai":
        from core.media.openai_tts import OpenAITTS  # imported here: it imports this module
        return OpenAITTS(settings.require_openai_key(), settings.openai_tts_model, settings.openai_tts_speed,
                         default_voice=settings.openai_voice)
    return GeminiTTS(api_key=settings.require_gemini_key(), model=settings.tts_model)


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
) -> VoiceResult:
    placed_lines = []
    final_lines = []
    tts_calls = 0

    for number, line in enumerate(script.lines, start=1):
        file, text, calls = _voice_line(number, line, voice, tts, llm, paths, log)
        placed_lines.append(PlacedLine(file=file, start=line.start, end=line.end))
        final_lines.append(line.model_copy(update={"text": text}))
        tts_calls += calls

    build_voice_track(placed_lines, total_seconds=script.lines[-1].end, target=paths.voice_file)
    return VoiceResult(script=Script(lines=final_lines), voice_file=paths.voice_file, tts_calls=tts_calls)


def _voice_line(
    number: int, line: ScriptLine, voice: str, tts: TTS, llm: LLM, paths: JobPaths, log: EventLog | None
) -> tuple[Path, str, int]:
    """Voice one line until it fits. Returns (file to use, final text, TTS calls made)."""
    raw_file = paths.voice_line_file(number)
    text = line.text

    # 1. Voice it (or reuse it from an earlier, interrupted run), and re-voice
    #    if it's far too long (TTS speed varies a little each time).
    ratio = _reuse(raw_file, text, voice, line.duration)
    calls = 0
    if ratio is None:
        ratio = _speak(tts, text, voice, raw_file, line.duration)
        calls = 1
    while ratio > MAX_TEMPO_SPEEDUP and calls <= MAX_VOICE_RETRIES:
        ratio = _speak(tts, text, voice, raw_file, line.duration)
        calls += 1

    # 2. Still too long: use fewer words.
    shortened = False
    if ratio > MAX_TEMPO_SPEEDUP:
        max_words = max(1, math.floor(len(text.split()) / ratio * 0.9))
        try:
            text = shorten_line(text, max_words, llm)
        except LLMBadOutput as error:
            raise VoiceTooLong(f"Line {number} is too long and could not be shortened: {error}") from error
        ratio = _speak(tts, text, voice, raw_file, line.duration)
        calls += 1
        shortened = True
        if ratio > MAX_TEMPO_SPEEDUP:
            raise VoiceTooLong(f"Line {number} is still {ratio:.0%} of its {line.duration:g} s slot after shortening")

    # 3. Fit it into the slot.
    if ratio <= 1:
        file, action = raw_file, "padded"
    else:
        file, action = raw_file.with_name(f"line_{number}_fast.wav"), "sped_up"
        speed_up(raw_file, file, factor=ratio)

    if log:
        log.log("voice_line", line=number, slot=line.duration, ratio=round(ratio, 3),
                action=action, tts_calls=calls, shortened=shortened)
    return file, text, calls


def _speak(tts: TTS, text: str, voice: str, file: Path, slot: float) -> float:
    """Voice ``text`` into ``file`` and return how long it is compared to its slot."""
    pcm, sample_rate = tts.speak(text, voice)
    write_wav(file, pcm, sample_rate)
    _said_file(file).write_text(f"{voice}\n{text}", encoding="utf-8")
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
