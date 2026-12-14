"""Narration from ElevenLabs on Kie.ai, paid from the same Kie.ai credits as the clips.

    tts = KieTTS(default_videos(), voice="Jessica")
    pcm, rate = tts.speak("Meet SolaGlow. Shine all day!", "marin")   # paid: about 1 credit a line

It is the backup voice: OpenAI shuts its /audio/speech models down on 2027-01-06
(the replacement is a Realtime model, a different kind of API), and any day OpenAI
may be down or out of quota. TTS_PROVIDER=kie makes it the main voice instead.

Kie.ai makes the speech as a task, like a clip: create it, wait a few seconds,
download the MP3. FFmpeg turns that into the same 24 kHz, 16-bit mono PCM the
other voices return, so the rest of the voice pipeline does not change.

The job's voice ("marin") is an OpenAI voice; ElevenLabs has its own, so this
always speaks with ``voice`` from KIE_TTS_VOICE (a name below, or a voice ID).
Every key in .env (KIE_API_KEY, KIE_API_KEY_2...) can pay, in order, as for clips.
"""

import shutil
import subprocess

from core.media.audio_sync import AudioError
from core.media.kie_video import KieVideos, first_result_url
from core.media.providers import ProviderError
from core.media.voice_synthesizer import trim_trailing_silence

SAMPLE_RATE = 24000  # the same as OpenAI's voice, so lines from either fit one track
MODEL = "elevenlabs/text-to-speech-turbo-2-5"  # the cheaper ElevenLabs model; it has a speed setting
WAIT_SECONDS = 3 * 60
POLL_SECONDS = 2
# Kie.ai's ElevenLabs voices (preview: https://static.aiquickdraw.com/elevenlabs/voice/<id>.mp3)
VOICES = {
    "Adam": "pNInz6obpgDQGcFmaJgB", "Alice": "Xb7hH8MSUJpSbSDYk0k2", "Bill": "pqHfZKP75CvOlQylNhV4",
    "Brian": "nPczCjzI2devNBz1zQrb", "Callum": "N2lVS1w4EtoT3dr4eOWO", "Charlie": "IKne3meq5aSn9XLyUdCD",
    "Chris": "iP95p4xoKVk53GoZ742B", "Daniel": "onwK4e9ZLuTAKqWW03F9", "Eric": "cjVigY5qzO86Huf0OWal",
    "George": "JBFqnCBsd6RMkjVDRZzb", "Harry": "SOYHLrjzK2X1ezoPC6cr", "Jessica": "cgSgspJ2msm6clMCkdW9",
    "Laura": "FGY2WhTYpPnrIDTdsKH5", "Liam": "TX3LPaxmHKxFdv7VOQHJ", "Lily": "pFZP5JQG7iQjIQuC4Bku",
    "Matilda": "XrExE9yKIg1WjnnlVkGX", "River": "SAz9YHcvj6GT2YYXdXww", "Roger": "CwhRBWXzGAHq8TQ4Fs17",
    "Sarah": "EXAVITQu4vr4xnSDxMaL", "Will": "bIHbv24MWmeRgasZH58o",
}


class KieTTS:
    def __init__(self, kie: KieVideos, voice: str = "Jessica", model: str = MODEL, speed: float = 1.0):
        self.kie = kie  # the Kie.ai keys, and how to create and wait for a task
        self.voice_id = VOICES.get(voice, voice)  # a name, or an ElevenLabs voice ID as it is
        self.voice_name = voice
        self.model = model
        self.speed = min(1.2, max(0.7, speed))  # what ElevenLabs accepts
        self.characters = 0  # for an idea of the cost

    def label(self, voice: str) -> str:
        """Who says the lines, so they are never mixed with lines from another voice."""
        return f"kie:{self.voice_name}"

    def speak(self, text: str, voice: str, style: str | None = None) -> tuple[bytes, int]:
        # ``voice`` is the job's OpenAI voice, which ElevenLabs does not have: self.voice_id is used.
        settings = {"text": text, "voice": self.voice_id, "speed": self.speed}
        if style:  # an advert: livelier. ElevenLabs has no "instructions" field, so these settings do it
            settings.update(stability=0.35, style=0.4)
        task_id = self.kie.create_task(lambda key_name: {"model": self.model, "input": settings})
        info = self.kie.wait_for(task_id, timeout=WAIT_SECONDS, poll_every=POLL_SECONDS)
        mp3 = self.kie.client.get(first_result_url(info), timeout=60, follow_redirects=True)
        if mp3.status_code != 200 or not mp3.content:
            raise ProviderError(f"Could not download the voice line from Kie.ai ({mp3.status_code})")
        self.characters += len(text)
        return trim_trailing_silence(mp3_to_pcm(mp3.content), SAMPLE_RATE), SAMPLE_RATE


def mp3_to_pcm(mp3: bytes) -> bytes:
    """MP3 bytes -> 24 kHz, 16-bit mono PCM, with FFmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise AudioError("FFmpeg is not installed. Install it (Windows: winget install ffmpeg) and restart the terminal.")
    result = subprocess.run(
        [ffmpeg, "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"],
        input=mp3, capture_output=True,
    )
    if result.returncode != 0 or len(result.stdout) < 2:
        raise AudioError(f"FFmpeg could not read the voice line: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout[: len(result.stdout) // 2 * 2]
