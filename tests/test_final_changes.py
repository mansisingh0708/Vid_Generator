"""Straight to the finished video (no plan or scene review), and every change made from there:
the boxes under each scene, the pace of each line, clip <-> picture, and the whole video's look
(fast-paced, zoom, flash cuts). All free: placeholder media, no network."""

import shutil

import numpy as np
import pytest
from PIL import Image

import core.media.voice_synthesizer as voice_module
from agent import reviews
from agent.director import run_round
from agent.tools import VideoTools
from core.media.fake_providers import FakeImages, FakePlanner, FakeVideos, FakeVoice
from core.media.providers import DailyLimitReached
from core.media.voice_synthesizer import synthesize_voice
from core.pipeline import Services, load_job, save_job
from core.planning.adjuster import read_adjust_request
from core.render.compositor import Timeline
from core.render.effects import StillScene
from core.render.subtitles import build_subtitles
from shared.config import FAST_PACED_VOICE_SPEED
from shared.paths import JobPaths
from shared.schemas import Job, JobOptions, JobStatus, RenderSettings, SceneStatus, SceneType, Script, ScriptLine
from tests.fakes import FakeLLM, FakeTTS

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")

PICTURE, CLIP = 1, 2  # in FakePlanner's 15 s plan: scene 1 is a still picture, scene 2 a moving clip


class CountingVoice(FakeVoice):
    def __init__(self):
        self.calls = 0

    def speak(self, text, voice, style=None):
        self.calls += 1
        return super().speak(text, voice, style)


@pytest.fixture
def setup(tmp_path):
    """The tools and a new "auto" job (no plan or scene review) that can afford one clip."""
    services = Services(llm=FakePlanner(15, 1), tts=CountingVoice(), images=FakeImages(), videos=FakeVideos())
    tools = VideoTools(services, tmp_path, preview_size=(160, 90))
    job = Job(prompt="an advert for Glow face cream",
              options=JobOptions(max_video_scenes=1, budget_credits=16, auto=True))
    save_job(job, tmp_path)
    return tools, job.id, tmp_path


def run(setup) -> Job:
    """One director round, then the job."""
    tools, job_id, jobs_dir = setup
    run_round(tools, job_id)
    tools.wait_for_background_work(job_id)
    return load_job(jobs_dir, job_id)


# ── No human in the loop until the end ────────────────────────────────────


@needs_ffmpeg
def test_one_round_goes_from_the_prompt_to_the_finished_video(setup):
    _, job_id, jobs_dir = setup
    job = run(setup)
    assert job.status == JobStatus.AWAITING_FINAL_REVIEW, job.last_error
    assert job.final_videos == ["output/final_v1.mp4"]
    assert all(scene.status == SceneStatus.APPROVED for scene in job.scenes)
    events = (jobs_dir / job_id / "events.jsonl").read_text(encoding="utf-8")
    assert events.count('"auto_approved"') == 1  # the scenes approved themselves; there is no plan review


# ── Changes from the final video ───────────────────────────────────────────


@needs_ffmpeg
def test_a_picture_can_become_a_clip_and_a_clip_a_picture(setup):
    tools, job_id, jobs_dir = setup
    clip_start = run(setup).scene(CLIP).keyframe

    reviews.change_scenes(jobs_dir, job_id, tools.services.llm, clips=[PICTURE], stills=[CLIP])
    job = run(setup)

    assert job.status == JobStatus.AWAITING_FINAL_REVIEW and len(job.final_videos) == 2
    assert job.plan.segment(PICTURE).type == SceneType.VIDEO
    assert job.scene(PICTURE).current_file.endswith(".mp4")
    assert job.scene(CLIP).current_file == clip_start and job.scene(CLIP).is_fallback  # its own first frame: free
    assert job.credits_spent == 32 and job.options.budget_credits == 32  # the user agreed to buy the new clip


@needs_ffmpeg
def test_a_clip_turned_into_a_changed_picture_buys_nothing(setup):
    tools, job_id, jobs_dir = setup
    run(setup)
    reviews.change_scenes(jobs_dir, job_id, tools.services.llm, changes={CLIP: "a red jar"}, stills=[CLIP])
    job = run(setup)
    assert job.status == JobStatus.AWAITING_FINAL_REVIEW
    assert job.scene(CLIP).current_file.endswith(".png") and job.scene(CLIP).is_fallback
    assert len(tools.services.videos.submitted) == 1 and job.credits_spent == 16  # only the first clip


@needs_ffmpeg
def test_the_pace_of_a_line_changes_without_voicing_it_again(setup):
    tools, job_id, jobs_dir = setup
    before = run(setup).script.lines[2]
    calls = tools.services.tts.calls

    reviews.change_scenes(jobs_dir, job_id, tools.services.llm, speeds={3: 1.25})
    job = run(setup)

    assert job.status == JobStatus.AWAITING_FINAL_REVIEW and len(job.final_videos) == 2
    assert tools.services.tts.calls == calls  # the voice already made is played faster
    after = job.script.lines[2]
    assert after.speed == 1.25 and after.spoken == pytest.approx(before.spoken / 1.25, abs=0.03)


@needs_ffmpeg
def test_fast_paced_quickens_the_voice_but_other_settings_only_render_again(setup):
    tools, job_id, jobs_dir = setup
    job = run(setup)
    reviews.change_scenes(jobs_dir, job_id, tools.services.llm, settings=RenderSettings(motion="zoom_in"))
    assert load_job(jobs_dir, job_id).voice_file == job.voice_file  # the voice stays as it is
    job = run(setup)
    before = [line.spoken for line in job.script.lines]

    reviews.adjust_video(jobs_dir, job_id, job.render_settings.model_copy(update={"fast_paced": True}))
    assert load_job(jobs_dir, job_id).voice_file is None  # timed again, 10% quicker
    job = run(setup)

    assert job.status == JobStatus.AWAITING_FINAL_REVIEW and len(job.final_videos) == 3
    for old, new in zip(before, [line.spoken for line in job.script.lines]):
        assert new == pytest.approx(old / FAST_PACED_VOICE_SPEED, abs=0.03)


class UsedUpToday(FakeImages):
    """Like Cloudflare once the day's free pictures are gone."""

    def generate(self, prompt, aspect_ratio, target):
        self.calls += 1
        raise DailyLimitReached("Cloudflare's free daily allowance for pictures is used up; it starts again at 00:00 UTC.")


@needs_ffmpeg
def test_when_todays_free_pictures_are_used_up_a_changed_scene_keeps_its_picture(setup):
    tools, job_id, jobs_dir = setup
    old_picture = run(setup).scene(PICTURE).current_file
    tools.services.images = UsedUpToday()

    reviews.change_scenes(jobs_dir, job_id, tools.services.llm, changes={PICTURE: "make her smile"}, speeds={3: 1.2})
    job = run(setup)

    assert job.status == JobStatus.AWAITING_FINAL_REVIEW, job.last_error
    assert len(job.final_videos) == 2 and job.script.lines[2].speed == 1.2  # the other change was still made
    assert job.scene(PICTURE).current_file == old_picture
    assert tools.services.images.calls == 1  # not tried again: it could not help today
    assert f"Scene {PICTURE} was not changed" in job.notice and "00:00 UTC" in job.notice

    reviews.change_scenes(jobs_dir, job_id, tools.services.llm, speeds={3: 1.0})
    assert load_job(jobs_dir, job_id).notice is None  # the next round of changes starts clean


@needs_ffmpeg
def test_a_wrong_pace_or_no_change_at_all_is_refused(setup):
    tools, job_id, jobs_dir = setup
    job = run(setup)
    llm = tools.services.llm
    with pytest.raises(ValueError, match="pace"):
        reviews.change_scenes(jobs_dir, job_id, llm, speeds={1: 2.0})
    with pytest.raises(ValueError, match="Nothing changed"):
        reviews.change_scenes(jobs_dir, job_id, llm, speeds={1: 1.0}, settings=job.render_settings)
    with pytest.raises(ValueError, match="already a moving clip"):
        reviews.change_scenes(jobs_dir, job_id, llm, clips=[CLIP])
    with pytest.raises(ValueError, match="already a still picture"):
        reviews.change_scenes(jobs_dir, job_id, llm, stills=[PICTURE])
    assert load_job(jobs_dir, job_id).status == JobStatus.AWAITING_FINAL_REVIEW


def test_fast_paced_can_be_asked_for_in_words():
    settings = read_adjust_request("make it fast paced", RenderSettings(), FakePlanner(15))
    assert settings.fast_paced and settings.font_size == RenderSettings().font_size


# ── The voice's pace ───────────────────────────────────────────────────────


@pytest.fixture
def tempos(monkeypatch) -> list[float]:
    """Record each FFmpeg tempo asked for, instead of running FFmpeg."""
    factors = []

    def fake_speed_up(source, target, factor):
        factors.append(round(factor, 3))
        shutil.copy(source, target)

    monkeypatch.setattr(voice_module, "speed_up", fake_speed_up)
    return factors


def test_each_line_is_spoken_at_its_own_pace_and_a_slow_one_still_fits(tmp_path, tempos):
    script = Script(lines=[
        ScriptLine(scene_index=1, start=0, end=4, text="Glow makes skin shine", speed=0.8),
        ScriptLine(scene_index=2, start=4, end=8, text="Try Glow today", speed=0.8),
        ScriptLine(scene_index=3, start=8, end=12, text="Only from Glow", speed=1.2),
    ])
    synthesize_voice(script, "marin", FakeTTS([2.0, 3.6, 2.0]), FakeLLM(), JobPaths.for_job(tmp_path, "abc123abc123"))
    # 0.8: slowed as asked. 0.8 again, but 3.6 s slowed that much would not fit 4 s: slowed only to 0.9.
    assert tempos == [0.8, 0.9, 1.2]


def test_a_fast_paced_video_speeds_every_line_up(tmp_path, tempos):
    script = Script(lines=[ScriptLine(scene_index=1, start=0, end=4, text="Glow makes skin shine")])
    synthesize_voice(script, "marin", FakeTTS([2.0]), FakeLLM(), JobPaths.for_job(tmp_path, "abc123abc123"),
                     speed=FAST_PACED_VOICE_SPEED)
    assert tempos == [FAST_PACED_VOICE_SPEED]


# ── The look: captions, zoom and cuts ──────────────────────────────────────


def test_fast_paced_captions_show_a_few_words_at_a_time_and_keep_up_with_the_voice():
    script = Script(lines=[ScriptLine(scene_index=1, start=0, end=4, text="Glow makes your skin shine all day",
                                      spoken=2.8)])
    calm = build_subtitles(script, (640, 360), 48, None)
    fast = build_subtitles(script, (640, 360), 48, None, fast=True)
    assert [(s.start, s.end) for s in calm] == [(0, 4)]
    # 3 + 3 + 1 words, sharing the 2.8 s the voice talks; the last one stays to the end of the line.
    assert [(round(s.start, 2), round(s.end, 2)) for s in fast] == [(0, 1.2), (1.2, 2.4), (2.4, 4)]
    assert fast[0].pop_from < calm[0].pop_from  # pops in bigger


def width(box) -> float:
    return box[2] - box[0]


@pytest.fixture
def picture(tmp_path):
    file = tmp_path / "a.png"
    Image.new("RGB", (320, 180), "red").save(file)
    return file


def test_pictures_can_zoom_in_zoom_out_pan_or_stay_still(picture):
    still = StillScene(picture, (160, 90), 3.0, seed=1, motion="none")
    assert still.window(0) == still.window(3)
    zoom_in = StillScene(picture, (160, 90), 3.0, seed=1, motion="zoom_in")
    assert width(zoom_in.window(3)) < width(zoom_in.window(0))
    zoom_out = StillScene(picture, (160, 90), 3.0, seed=1, motion="zoom_out")
    assert width(zoom_out.window(3)) > width(zoom_out.window(0))
    assert StillScene(picture, (160, 90), 3.0, seed=1, motion="pan").motion.startswith("pan_")


def test_a_fast_paced_zoom_is_bigger_and_quicker(picture):
    calm = StillScene(picture, (160, 90), 3.0, seed=1, motion="zoom_in")
    punchy = StillScene(picture, (160, 90), 3.0, seed=1, motion="zoom_in", punchy=True)
    assert punchy.zoom > calm.zoom

    def share_done_after_one_second(scene):
        return (width(scene.window(0)) - width(scene.window(1))) / (width(scene.window(0)) - width(scene.window(3)))

    assert share_done_after_one_second(punchy) > 0.6 > share_done_after_one_second(calm)


def test_a_flash_cut_starts_the_next_scene_white():
    class Flat:
        def __init__(self, level):
            self.level = level

        def frame(self, t):
            return np.full((2, 2, 3), self.level, dtype=np.uint8)

    timeline = Timeline([Flat(0), Flat(100)], [2.0, 2.0], fade=0.2, flash=True)
    assert timeline.frame(1.9).max() == 0            # the scene before is untouched
    assert timeline.frame(2.0).max() == 255          # white at the cut...
    assert 100 < timeline.frame(2.1).max() < 255     # ...clearing...
    assert timeline.frame(2.3).max() == 100          # ...to the new scene
