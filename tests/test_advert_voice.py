"""The advert voice (the user's pick "E", 2026-12-08): Kokoro at 1.1, the words the script marks are held
longer and said louder, and every line gets the "radio advert" sound. Free: a fake Kokoro model."""

import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from core.media.audio_sync import radio_sound
from core.media.kokoro_tts import (ADVERT_SPEED, NATURAL_SPEED, KokoroTTS, hold_stressed_vowels, louder_words,
                                   read_marks, word_times)
from core.media.voice_synthesizer import mark_stress
from core.planning import guardrails
from core.planning.script_writer import LineDraft, ScriptDraft, _to_script
from shared.schemas import Plan, SceneType, Segment, StyleBible

RATE = 24000


class FakeKokoro:
    """Like kokoro_onnx.Kokoro: create(), and create_timed() with a timing for every sound."""

    def __init__(self):
        self.calls = []
        self.tokenizer = SimpleNamespace(phonemize=lambda text, lang: "ɡˈɛt ˈɪt nˈaʊ")  # "Get it now"

    def create(self, text, voice, speed, lang):
        self.calls.append(("create", text, speed))
        return np.full(RATE, 0.1, dtype=np.float32), RATE

    def create_timed(self, phonemes, voice, speed, is_phonemes):
        self.calls.append(("timed", phonemes, speed))
        sound = lambda p, a, b: SimpleNamespace(phoneme=p, start=a, end=b)  # noqa: E731
        timings = [sound("ɡ", 0.0, 0.3), sound(" ", 0.3, 0.35), sound("ɪ", 0.35, 0.6), sound(" ", 0.6, 0.65),
                   sound("n", 0.65, 0.8), sound("aʊ", 0.8, 1.0)]
        return np.full(RATE, 0.1, dtype=np.float32), RATE, timings


def test_the_script_marks_words_to_stress_and_the_voice_gets_them():
    plan = Plan(style_bible=StyleBible(look="x"), advert=True,
                segments=[Segment(index=1, type=SceneType.IMAGE, duration=3, prompt="a jar")])
    script = _to_script(ScriptDraft(lines=[LineDraft(scene_index=1, text="Get it now!", stress=["now", " "])]), plan)
    assert script.lines[0].stress == ["now"] and script.lines[0].text == "Get it now!"  # subtitles: no marks
    assert mark_stress("Get it now! Zero transfer.", ["NOW", "zero"]) == "Get it *now*! *Zero* transfer."
    assert mark_stress("Get it today.", ["now"]) == "Get it today."  # a stressed word that is gone: skipped


def test_an_advert_line_is_said_quicker_with_its_marked_word_held_and_louder():
    model = FakeKokoro()
    tts = KokoroTTS(None, model=model)
    pcm, rate = tts.speak("Get it *now!*", "marin", style="advert")
    kind, phonemes, speed = model.calls[0]
    assert kind == "timed" and speed == ADVERT_SPEED == 1.1
    assert phonemes == "ɡˈɛt ˈɪt nˈaːʊ"  # only the marked word's stressed vowel is held
    assert rate == RATE and len(pcm) > 0


def test_a_story_line_is_said_plainly_at_the_natural_pace():
    model = FakeKokoro()
    pcm, _ = KokoroTTS(None, model=model).speak("Get it *now*", "marin")  # marks are never read aloud
    assert model.calls == [("create", "Get it now", NATURAL_SPEED)]
    assert int.from_bytes(pcm[:2], "little", signed=True) == int(0.1 * 32767)  # no radio sound


def test_only_the_marked_words_get_louder():
    samples = np.full(RATE, 0.1, dtype=np.float32)
    spans = word_times(FakeKokoro().create_timed("", "", 1, True)[2])
    assert spans == [(0.0, 0.3), (0.35, 0.6), (0.65, 1.0)]
    louder = louder_words(samples, RATE, spans, [False, False, True])
    assert louder[int(0.1 * RATE)] == pytest.approx(0.1)                       # "get": as it was
    assert louder[int(0.85 * RATE)] == pytest.approx(0.1 * 10 ** (5 / 20), rel=0.01)  # "now": 5 dB louder
    assert louder_words(samples, RATE, spans, [True, False]) is samples         # timings don't line up: untouched
    assert read_marks("*Bold.* Lasting.") == ("Bold. Lasting.", [True, False])
    assert hold_stressed_vowels("a b", [True]) == "a b"                          # words don't line up: untouched


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_the_radio_sound_keeps_the_length_and_makes_a_quiet_line_louder():
    t = np.arange(RATE) / RATE
    quiet = (np.sin(2 * np.pi * 200 * t) * 2000).astype("<i2").tobytes()
    loud = radio_sound(quiet, RATE)
    assert abs(len(loud) - len(quiet)) <= 2 * 200  # the same length, give or take a few samples
    assert np.abs(np.frombuffer(loud, "<i2")).mean() > np.abs(np.frombuffer(quiet, "<i2")).mean()


def test_kokoro_adverts_get_fewer_words_because_stress_takes_time(monkeypatch):
    monkeypatch.setattr(guardrails, "voice_pace", guardrails.__dict__["voice_pace"].__wrapped__
                        if hasattr(guardrails.voice_pace, "__wrapped__") else _real_voice_pace)
    monkeypatch.setattr(guardrails.config, "get_settings", lambda: SimpleNamespace(tts_provider="kokoro"))
    assert guardrails.voice_pace(advert=False) == 1.1 and guardrails.voice_pace(advert=True) == 0.95
    assert guardrails.word_range(4, advert=True) == (8, 9)  # 1.8 to 2.4 words a second


def _real_voice_pace(advert=False):
    provider = guardrails.config.get_settings().tts_provider
    if advert and provider in guardrails.config.ADVERT_VOICE_PACE:
        return guardrails.config.ADVERT_VOICE_PACE[provider]
    return guardrails.config.VOICE_PACE.get(provider, 1.0)
