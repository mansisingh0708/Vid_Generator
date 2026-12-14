"""Advert mode: faster pictures and narration, advert prompts, an energetic voice, and subtitle fonts.
All free: fake AI, no network."""

import json

import httpx
import numpy as np

from core.media.fake_providers import FakePlanner
from core.media.openai_tts import OpenAITTS
from core.media.voice_synthesizer import synthesize_voice
from core.planning.adjuster import AdjustDraft, read_adjust_request
from core.planning.guardrails import check_plan, check_script, word_range
from core.planning.prompt_planner import PlanDraft, SceneDraft, StyleBibleDraft, plan_storyboard
from core.planning.script_writer import LineDraft, ScriptDraft, write_script
from core.render.renderer import FONT_FILES, fade_at_ends
from shared.config import ADVERT_VOICE_STYLE, get_settings
from shared.paths import JobPaths
from shared.schemas import FONTS, JobOptions, Plan, RenderSettings, SceneType, Script, ScriptLine, Segment, StyleBible
from tests.fakes import FakeLLM, FakeTTS

IMAGE, VIDEO = SceneType.IMAGE, SceneType.VIDEO
ADVERT = JobOptions(duration_seconds=15, max_video_scenes=1, video_type="advert")
STORY = JobOptions(duration_seconds=15, max_video_scenes=1, video_type="story")


def draft(*scenes: tuple[SceneType, float]) -> PlanDraft:
    return PlanDraft(
        style_bible=StyleBibleDraft(look="glossy commercial", characters="", world="GLOW: a pink glass jar"),
        scenes=[SceneDraft(type=t, duration=d, prompt=f"Scene with {t.value}") for t, d in scenes],
    )


def plan(*scenes: tuple[SceneType, float], advert: bool) -> Plan:
    return Plan(
        style_bible=StyleBible(look="glossy commercial"),
        segments=[Segment(index=i, type=t, duration=d, prompt="A clear scene") for i, (t, d) in enumerate(scenes, 1)],
        advert=advert,
    )


# ── Pacing ─────────────────────────────────────────────────────────────────


def test_an_advert_talks_faster():
    assert word_range(3) == (5, 6)
    assert word_range(3, advert=True) == (6, 7)
    assert word_range(5, advert=True) == (10, 12)


def test_an_advert_has_pictures_of_three_to_four_seconds():
    """Not 2 s: the energetic voice needed 2.5 s for "Try SolaGlow. Shine!" (the SolaGlow advert)."""
    two_second_picture = plan((IMAGE, 2), (VIDEO, 5), (IMAGE, 4), (IMAGE, 4), advert=True)
    assert check_plan(two_second_picture, STORY).ok
    assert check_plan(two_second_picture, ADVERT).problems == [
        "Scene 1 is an IMAGE of 2 s; IMAGE scenes must be 3–4 s."]
    five_second_picture = plan((IMAGE, 5), (VIDEO, 5), (IMAGE, 5), advert=True)
    assert len(check_plan(five_second_picture, ADVERT).problems) == 2


# ── Planning and script ────────────────────────────────────────────────────


def test_an_advert_is_planned_with_the_advert_instructions():
    llm = FakeLLM([draft((IMAGE, 4), (VIDEO, 5), (IMAGE, 3), (IMAGE, 3))])
    result = plan_storyboard("an advert for Glow face cream", ADVERT, llm)
    call = llm.calls_for(PlanDraft)[0]
    assert result.advert
    assert "fast-paced video ADVERTS" in call.system
    assert "Every IMAGE scene lasts 3–4 seconds" in call.user
    assert "For example: 1 VIDEO scene(s) (5 s) + IMAGE scenes of 4 + 3 + 3 s = 15 s." in call.user


def test_an_advert_example_never_shows_a_picture_shorter_than_three_seconds():
    llm = FakeLLM([draft((IMAGE, 3), (VIDEO, 5), (IMAGE, 3), (VIDEO, 5))])
    plan_storyboard("an advert for Glow", JobOptions(duration_seconds=15, max_video_scenes=2, video_type="advert"), llm)
    assert "For example: 2 VIDEO scene(s) (10 s) + IMAGE scenes of 3 + 3 s = 16 s." in llm.calls_for(PlanDraft)[0].user


def test_a_story_keeps_the_story_instructions():
    llm = FakeLLM([draft((VIDEO, 5), (IMAGE, 4), (IMAGE, 3), (IMAGE, 3))])
    assert not plan_storyboard("a fox in a forest", STORY, llm).advert
    assert "clear, simple story" in llm.calls_for(PlanDraft)[0].system


def test_too_short_advert_pictures_are_lengthened_without_asking_again():
    llm = FakeLLM([draft((IMAGE, 2), (VIDEO, 5), (IMAGE, 4), (IMAGE, 4))])  # 15 s, but a 2 s picture
    result = plan_storyboard("an advert for Glow", ADVERT, llm)
    assert [s.duration for s in result.segments] == [4, 5, 3, 3]
    assert len(llm.calls_for(PlanDraft)) == 1  # code fixed it: no second (paid) try


def test_an_advert_script_sells_the_product_at_the_faster_pace():
    advert = plan((IMAGE, 3), (VIDEO, 5), advert=True)
    llm = FakeLLM([ScriptDraft(lines=[LineDraft(scene_index=1, text="Tired, dull skin? Not any more!"),
                                     LineDraft(scene_index=2, text="Glow makes you shine all day long. Try it today!")])])
    script = write_script(advert, "an advert for Glow face cream", llm)
    call = llm.calls_for(ScriptDraft)[0]
    assert "Sell it, loudly" in call.system
    assert "write 6–7 words" in call.user and "write 10–12 words" in call.user
    assert check_script(script, advert).ok


def test_the_free_planner_makes_a_valid_advert():
    """Free mode: the placeholder plan and script must pass the advert rules too."""
    for seconds, clips in [(15, 1), (15, 2), (20, 2), (30, 3)]:
        options = JobOptions(duration_seconds=seconds, max_video_scenes=clips, video_type="advert")
        fake = FakePlanner(seconds, clips, advert=True)
        result = plan_storyboard("an advert", options, fake)
        assert check_plan(result, options).ok, (seconds, clips)
        assert check_script(write_script(result, "an advert", fake), result).ok


# ── Voice ──────────────────────────────────────────────────────────────────


def test_openai_gets_the_voice_style_as_separate_instructions():
    sent = []

    def server(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, content=np.full(2400, 8000, dtype="<i2").tobytes())

    voice = OpenAITTS("sk-test", "gpt-4o-mini-tts", client=httpx.Client(transport=httpx.MockTransport(server)))
    voice.speak("Try Glow today!", "marin", style=ADVERT_VOICE_STYLE)
    voice.speak("A quiet forest.", "marin")
    assert sent[0]["instructions"] == ADVERT_VOICE_STYLE and sent[0]["input"] == "Try Glow today!"
    assert "instructions" not in sent[1]  # a story: only the words


def test_every_line_is_voiced_in_the_advert_style(tmp_path):
    script = Script(lines=[ScriptLine(scene_index=1, start=0, end=3, text="Tired skin?"),
                           ScriptLine(scene_index=2, start=3, end=8, text="Glow changes everything!")])
    tts = FakeTTS([2.0, 4.0])
    synthesize_voice(script, "marin", tts, FakeLLM(), JobPaths.for_job(tmp_path, "abc123abc123"),
                     style=ADVERT_VOICE_STYLE)
    assert tts.styles == [ADVERT_VOICE_STYLE, ADVERT_VOICE_STYLE]


# ── Fonts and fades ────────────────────────────────────────────────────────


def test_every_font_choice_has_a_file():
    assert set(FONT_FILES) == set(FONTS)
    assets = get_settings().assets_dir
    for name, file in FONT_FILES.items():
        if name != "Classic":  # Classic is your own font1.ttf, if you add one
            assert (assets / file).is_file(), f"{name}: {file} is missing from assets/"


def test_the_font_can_be_changed_in_plain_words():
    llm = FakeLLM([AdjustDraft(font_size=None, font="Anton", subtitle_position=None, transition=None,
                               transition_duration=None, motion=None, fast_paced=None, music=None,
                               music_volume=None, film_look=None)])
    settings = read_adjust_request("use the Anton font", RenderSettings(), llm)
    assert settings.font == "Anton" and settings.font_size == RenderSettings().font_size


def test_the_film_fades_in_and_out():
    frame = np.full((4, 4, 3), 200, dtype=np.uint8)
    assert fade_at_ends(frame, 0.0, 10.0).max() == 0          # starts black
    assert 95 <= fade_at_ends(frame, 0.15, 10.0).max() <= 100  # about halfway through the fade in
    assert fade_at_ends(frame, 5.0, 10.0) is frame            # untouched in the middle
    assert fade_at_ends(frame, 10.0, 10.0).max() == 0         # ends black
