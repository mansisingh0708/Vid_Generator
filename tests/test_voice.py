import pytest

import core.media.voice_synthesizer as voice_module
from core.media.audio_sync import read_wav, wav_duration, write_wav
from core.media.voice_synthesizer import sample_rate_from, synthesize_voice
from core.planning.script_writer import ShortLine
from shared.events import EventLog
from shared.paths import JobPaths
from shared.schemas import Script, ScriptLine
from tests.fakes import FakeLLM, FakeTTS

# Two lines: 0–3 s and 3–8 s (a 5 s slot), 8 s of video in total.
SCRIPT = Script(
    lines=[
        ScriptLine(scene_index=1, start=0, end=3, text="Beyond our world, stars wait for us"),
        ScriptLine(scene_index=2, start=3, end=8, text="One astronaut dares to dream of the distant blue planet"),
    ]
)


@pytest.fixture
def paths(tmp_path) -> JobPaths:
    return JobPaths.for_job(tmp_path, "abc123abc123")


@pytest.fixture
def speed_ups(monkeypatch) -> list[float]:
    """Replace FFmpeg with a fake that just trims the audio, and record each factor used."""
    factors = []

    def fake_speed_up(source, target, factor):
        factors.append(round(factor, 3))
        pcm, rate = read_wav(source)
        keep = int(len(pcm) / factor) // 2 * 2
        write_wav(target, pcm[:keep], rate)

    monkeypatch.setattr(voice_module, "speed_up", fake_speed_up)
    return factors


def test_wav_from_current_tts_models_is_unwrapped(tmp_path):
    from core.media.audio_sync import write_wav
    from core.media.voice_synthesizer import pcm_from_wav

    pcm = bytes(range(200)) * 24
    write_wav(tmp_path / "a.wav", pcm, 24000)
    assert pcm_from_wav((tmp_path / "a.wav").read_bytes()) == (pcm, 24000)


def test_a_rerun_reuses_lines_already_voiced(paths, speed_ups):
    synthesize_voice(SCRIPT, "Kore", FakeTTS([2.5, 4.0]), FakeLLM(), paths)

    again = FakeTTS([])  # would fail if asked to speak
    result = synthesize_voice(SCRIPT, "Kore", again, FakeLLM(), paths)
    assert again.spoken == [] and result.tts_calls == 0

    changed = SCRIPT.model_copy(update={"lines": [SCRIPT.lines[0].model_copy(update={"text": "New words"}), SCRIPT.lines[1]]})
    tts = FakeTTS([1.0])
    synthesize_voice(changed, "Kore", tts, FakeLLM(), paths)
    assert tts.spoken == ["New words"]  # only the changed line is voiced again


def test_trailing_silence_is_trimmed_but_speech_is_kept():
    import numpy as np

    from core.media.voice_synthesizer import KEEP_AFTER_SPEECH, trim_trailing_silence

    rate = 24000
    samples = np.zeros(rate * 2, dtype="<i2")
    samples[: rate] = 8000  # 1 s of "speech", then 1 s of silence
    trimmed = np.frombuffer(trim_trailing_silence(samples.tobytes(), rate), dtype="<i2")
    assert len(trimmed) == rate + round(KEEP_AFTER_SPEECH * rate)
    assert trim_trailing_silence(bytes(100), rate) == bytes(100)  # all silent: unchanged


def test_sample_rate_from_mime_type():
    assert sample_rate_from("audio/L16;codec=pcm;rate=24000") == 24000
    assert sample_rate_from("audio/L16;rate=16000") == 16000
    assert sample_rate_from(None) == 24000


def test_short_lines_are_padded_and_track_matches_the_video(paths, speed_ups):
    result = synthesize_voice(SCRIPT, "Kore", FakeTTS([2.5, 4.0]), FakeLLM(), paths)
    assert wav_duration(result.voice_file) == 8
    assert result.tts_calls == 2
    assert [line.text for line in result.script.lines] == [line.text for line in SCRIPT.lines]  # nothing shortened
    assert [line.spoken for line in result.script.lines] == [2.5, 4.0]  # how long each line really talks
    assert speed_ups == []          # nothing needed speeding up


def test_slightly_long_line_is_sped_up(paths, speed_ups):
    synthesize_voice(SCRIPT, "Kore", FakeTTS([2.5, 5.5]), FakeLLM(), paths)  # line 2 is 10% too long
    assert speed_ups == [1.1]


def test_much_too_long_line_is_voiced_again(paths, speed_ups):
    tts = FakeTTS([2.5, 7.0, 4.5])  # line 2: 140% at first, then fine
    result = synthesize_voice(SCRIPT, "Kore", tts, FakeLLM(), paths)
    assert result.tts_calls == 3
    assert tts.spoken[1] == tts.spoken[2]  # same words, voiced again


def test_line_is_shortened_when_re_voicing_is_not_enough(paths, speed_ups, tmp_path):
    tts = FakeTTS([2.5, 7.0, 7.0, 7.0, 4.0])  # line 2: three tries too long, then the short version fits
    llm = FakeLLM([ShortLine(text="One astronaut dreams of Earth")])
    log = EventLog(tmp_path / "events.jsonl")

    result = synthesize_voice(SCRIPT, "Kore", tts, llm, paths, log=log)

    assert result.script.lines[1].text == "One astronaut dreams of Earth"  # subtitles will match the voice
    assert result.script.lines[1].start == 3 and result.script.lines[1].end == 8
    assert tts.spoken[-1] == "One astronaut dreams of Earth"
    assert result.tts_calls == 5
    assert "at most" in llm.calls_for(ShortLine)[0].user
    line_2 = [e for e in log.read() if e["kind"] == "voice_line"][1]
    assert line_2["shortened"] is True and line_2["action"] == "padded"


def test_still_too_long_after_shortening_is_cut_by_code_and_never_stops_the_video(paths, speed_ups):
    tts = FakeTTS([2.5, 7.0, 7.0, 7.0, 7.0, 7.0, 5.0])  # the AI's line is too long, then one cut by code fits
    llm = FakeLLM([ShortLine(text="One astronaut dreams of the blue Earth")])
    result = synthesize_voice(SCRIPT, "Kore", tts, llm, paths)
    said = result.script.lines[1].text
    assert said.startswith("One") and len(said.split()) < len(SCRIPT.lines[1].text.split())  # cut; subtitles match


def test_a_line_that_never_fits_is_sped_up_instead_of_stopping(paths, speed_ups):
    tts = FakeTTS([2.5, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0])  # always 7 s for a 5 s scene
    llm = FakeLLM([ShortLine(text="One astronaut dreams")])
    result = synthesize_voice(SCRIPT, "Kore", tts, llm, paths)  # no error: the video carries on
    assert result.voice_file.is_file()


def test_a_line_the_ai_cannot_shorten_is_cut_by_code(paths, speed_ups):
    tts = FakeTTS([2.5, 7.0, 7.0, 7.0, 4.0])
    longer = ShortLine(text=" ".join(["word"] * 30))
    llm = FakeLLM([longer, longer])  # two tries, both longer, not shorter
    result = synthesize_voice(SCRIPT, "Kore", tts, llm, paths)  # the video carries on
    original = SCRIPT.lines[1].text.split()
    assert result.script.lines[1].text.split()[0] == original[0]
    assert len(result.script.lines[1].text.split()) < len(original)


def test_a_shortening_that_misses_the_limit_gets_a_second_try(paths, speed_ups):
    tts = FakeTTS([2.5, 7.0, 7.0, 7.0, 4.0])
    llm = FakeLLM([ShortLine(text=" ".join(["word"] * 30)), ShortLine(text="One astronaut dreams of Earth")])
    result = synthesize_voice(SCRIPT, "Kore", tts, llm, paths)
    assert result.script.lines[1].text == "One astronaut dreams of Earth"
    assert "has 30 words" in llm.calls_for(ShortLine)[1].user
