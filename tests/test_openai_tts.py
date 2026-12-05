"""OpenAI voice against fake OpenAI replies: no network, no cost."""

import json

import httpx
import numpy as np
import pytest

from core.media.audio_sync import AudioError
from core.media.openai_tts import SAMPLE_RATE, OpenAITTS
from core.media.voice_synthesizer import KEEP_AFTER_SPEECH, synthesize_voice
from shared.paths import JobPaths
from shared.schemas import Script, ScriptLine
from tests.fakes import FakeLLM


def speech(seconds: float, silence: float = 0.5) -> bytes:
    loud = np.full(round(seconds * SAMPLE_RATE), 8000, dtype="<i2")
    quiet = np.zeros(round(silence * SAMPLE_RATE), dtype="<i2")
    return np.concatenate([loud, quiet]).tobytes()


def tts(*bodies) -> tuple[OpenAITTS, list[httpx.Request]]:
    sent, queue = [], list(bodies)

    def server(request):
        sent.append(request)
        return httpx.Response(200, content=queue.pop(0))

    client = httpx.Client(transport=httpx.MockTransport(server))
    return OpenAITTS("sk-test", "gpt-4o-mini-tts", client=client), sent


def test_asks_for_raw_pcm_and_trims_the_silent_tail():
    voice, sent = tts(speech(1.0))
    pcm, rate = voice.speak("Hello there", "marin")

    assert rate == 24000
    assert len(pcm) // 2 == SAMPLE_RATE + round(KEEP_AFTER_SPEECH * SAMPLE_RATE)
    assert json.loads(sent[0].content) == {
        "model": "gpt-4o-mini-tts", "input": "Hello there", "voice": "marin", "response_format": "pcm", "speed": 1.0,
    }
    assert sent[0].url == "https://api.openai.com/v1/audio/speech"
    assert voice.characters == len("Hello there")


def test_unknown_voice_is_refused_before_calling():
    voice, sent = tts()
    with pytest.raises(ValueError, match="Kore"):
        voice.speak("Hello", "Kore")
    assert sent == []


def test_a_gemini_voice_name_uses_the_chosen_openai_voice():
    sent, queue = [], [speech(1.0)]
    client = httpx.Client(transport=httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(200, content=queue.pop())))
    voice = OpenAITTS("sk-test", "gpt-4o-mini-tts", default_voice="marin", client=client)
    voice.speak("Hello", "Kore")
    assert json.loads(sent[0].content)["voice"] == "marin"


def test_empty_audio_is_an_error():
    voice, _ = tts(b"")
    with pytest.raises(AudioError):
        voice.speak("Hello", "marin")


def test_works_inside_the_voice_pipeline(tmp_path, monkeypatch):
    import core.media.voice_synthesizer as voice_module

    monkeypatch.setattr(voice_module, "speed_up", lambda *a, **k: pytest.fail("no speed-up needed"))
    script = Script(lines=[ScriptLine(scene_index=1, start=0, end=3, text="Dawn breaks over the forest")])
    voice, _ = tts(speech(2.0))
    result = synthesize_voice(script, "marin", voice, FakeLLM(), JobPaths.for_job(tmp_path, "abc123abc123"))
    assert result.tts_calls == 1 and result.voice_file.is_file()
