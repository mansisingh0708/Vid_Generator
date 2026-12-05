"""Real Gemini calls. Skipped by default; run with:  uv run pytest -m live"""

import pytest

from core.llm import default_llm
from core.planning.guardrails import InputRejected, check_plan, check_script
from core.planning.prompt_planner import plan_storyboard
from core.planning.script_writer import write_script
from shared.config import get_settings
from shared.schemas import JobOptions

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not get_settings().gemini_api_key, reason="GEMINI_API_KEY is not set"),
]


def test_real_plan_and_script():
    llm, options = default_llm(), JobOptions(duration_seconds=15)
    plan = plan_storyboard("A 15-second space adventure with an astronaut", options, llm)
    assert check_plan(plan, options).ok
    assert plan.style_bible.look

    script = write_script(plan, "A 15-second space adventure with an astronaut", llm)
    assert check_script(script, plan).ok
    print("\n" + plan.model_dump_json(indent=2) + "\n" + script.model_dump_json(indent=2))


def test_real_tts_returns_audio(tmp_path):
    from core.media.audio_sync import wav_duration, write_wav
    from core.media.voice_synthesizer import default_tts

    pcm, rate = default_tts().speak("Beyond our world, the stars are waiting.", "Kore")
    write_wav(tmp_path / "line.wav", pcm, rate)
    assert 1 < wav_duration(tmp_path / "line.wav") < 8
    print(f"\nTTS: {rate} Hz, {wav_duration(tmp_path / 'line.wav'):.2f} s")


def test_real_input_check_rejects_a_non_video_request():
    with pytest.raises(InputRejected):
        plan_storyboard("What's the weather like today?", JobOptions(), default_llm())
