"""Narration from OpenAI's speech endpoint (/v1/audio/speech).

    tts = OpenAITTS(api_key, "gpt-4o-mini-tts")
    pcm, rate = tts.speak("Beyond our world, stars wait for us", "marin")

Raw PCM is requested (24 kHz, 16-bit, mono), the same shape Gemini returns,
so the rest of the voice pipeline does not change. No pause between calls is
needed. OpenAI shuts every /audio/speech model down on 2027-01-06.
"""

import time
from collections.abc import Callable

import httpx

from core.media.audio_sync import AudioError
from core.media.voice_synthesizer import trim_trailing_silence
from core.openai_api import OpenAIAPI

SAMPLE_RATE = 24000
VOICES = frozenset({
    "alloy", "ash", "ballad", "coral", "echo", "fable", "onyx", "nova",
    "sage", "shimmer", "verse", "marin", "cedar",
})


class OpenAITTS:
    def __init__(
        self,
        api_key: str,
        model: str,
        speed: float = 1.0,  # OpenAI's own speed-up: sounds more natural than stretching afterwards
        *,
        default_voice: str | None = None,  # used when a job names a voice OpenAI doesn't have
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model = model
        self.speed = speed
        self.default_voice = default_voice
        self.api = OpenAIAPI(api_key, client=client, sleep=sleep)
        self.characters = 0  # for an idea of the cost

    def speak(self, text: str, voice: str, style: str | None = None) -> tuple[bytes, int]:
        if voice not in VOICES and self.default_voice:
            voice = self.default_voice  # e.g. a job saved with Gemini's voice "Kore"
        if voice not in VOICES:
            raise ValueError(f"{voice!r} is not an OpenAI voice; choose one of {', '.join(sorted(VOICES))}")
        request = {
            "model": self.model,
            "input": text,  # only the words go here, so nothing extra is read aloud
            "voice": voice,
            "response_format": "pcm",
            "speed": self.speed,
        }
        if style:
            request["instructions"] = style  # how to sound, e.g. an energetic advert; a separate field, never spoken
        pcm = self.api.post("/audio/speech", request).content
        if len(pcm) < 2:
            raise AudioError("OpenAI returned no audio")
        self.characters += len(text)
        return trim_trailing_silence(pcm[: len(pcm) // 2 * 2], SAMPLE_RATE), SAMPLE_RATE

    def check_access(self) -> None:
        self.api.check_model(self.model)
